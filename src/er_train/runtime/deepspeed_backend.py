"""DeepSpeed PipelineModule and PipelineEngine adapter for FP32 and ZeRO stage 0.

Uses native 1F1B scheduling, DP reduction, tied gradients and native checkpoints.
"""

import copy
import re

import torch
import torch.distributed as dist
from torch import nn
from transformers.masking_utils import create_causal_mask

from .framework_policy import NativePolicy
from .golore_variants import GoLoreOptimizer
from .optimizer import LogicalGoLore


class TokenEmbedding(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())

    def forward(self, ids):
        return torch.nn.functional.embedding(ids, self.weight)


def tied_output(module, hidden):
    return torch.nn.functional.linear(hidden, module.weight)


class OutputHead(TokenEmbedding):
    def forward(self, hidden):
        return torch.nn.functional.linear(hidden, self.weight)


class DecoderBlock(nn.Module):
    def __init__(self, layer, rotary, config):
        super().__init__()
        self.layer = layer
        self.rotary = copy.deepcopy(rotary)
        self.config = config

    def forward(self, hidden):
        positions = torch.arange(hidden.shape[1], device=hidden.device).unsqueeze(0)
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden,
            attention_mask=None,
            past_key_values=None,
            position_ids=positions,
        )
        rotary = self.rotary(hidden, position_ids=positions)
        return self.layer(
            hidden,
            attention_mask=mask,
            position_ids=positions,
            position_embeddings=rotary,
            use_cache=False,
        )


class DeepSpeedBackend:
    def __init__(self, full, config, pp, emit=None):
        import deepspeed
        from deepspeed.pipe import LayerSpec, PipelineModule, TiedLayerSpec

        if deepspeed.__version__ != "0.19.8":
            raise RuntimeError("DeepSpeed adapter is pinned to 0.19.8")
        if config["precision"] != "fp32":
            raise ValueError("DeepSpeed GoLore requires FP32")
        if (
            full.config.model_type != "llama"
            or full.config.attention_dropout != 0
            or getattr(full.config, "attention_bias", False)
        ):
            raise ValueError("native DeepSpeed profile requires bias-free Llama and dropout=0")
        world = dist.get_world_size()
        dp = world // pp
        if world % pp or config["logical_roles"] % dp:
            raise ValueError("native DP/PP batch grid must divide logical roles")
        self.config = config
        self.pp = pp
        self.dp = dp
        self.layers = full.config.num_hidden_layers
        self.tied = full.config.tie_word_embeddings
        embedding = full.model.embed_tokens.weight
        specs = (
            [TiedLayerSpec("token_embedding", TokenEmbedding, embedding)]
            if self.tied
            else [LayerSpec(TokenEmbedding, embedding)]
        )
        specs.extend(
            DecoderBlock(layer, full.model.rotary_emb, full.config) for layer in full.model.layers
        )
        specs.append(full.model.norm)
        specs.append(
            TiedLayerSpec("token_embedding", TokenEmbedding, embedding, forward_fn=tied_output)
            if self.tied
            else LayerSpec(OutputHead, full.lm_head.weight)
        )

        def loss_fn(logits, labels):
            return torch.nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
            )

        # Native tied initialization broadcasts parameters, which is state setup
        # rather than part of the differentiable training graph.
        with torch.no_grad():
            pipe = PipelineModule(
                layers=specs,
                num_stages=pp,
                loss_fn=loss_fn,
                partition_method="uniform",
                activation_checkpoint_interval=0,
            )
        pairs = [(self.canonical(name), parameter) for name, parameter in pipe.named_parameters()]
        if len({name for name, _ in pairs}) != len(pairs):
            raise RuntimeError("duplicate native logical parameter")
        if config["optimizer"] == "golore" and "golore_implementation" in config:
            optimizer = GoLoreOptimizer(pipe, self.canonical, full.config, config)
            pairs = [(self.canonical(name), param) for name, param in pipe.named_parameters()]
        elif config["optimizer"] == "golore":
            optimizer = LogicalGoLore(
                pairs,
                lr=config["lr"],
                rank=config["rank"],
                refresh=config["refresh"],
                beta=config["beta"],
                seed=config["seed"],
            )
        elif config["optimizer"] == "momentum":
            optimizer = torch.optim.SGD(
                [p for _, p in pairs],
                lr=config["lr"] * (1 - config["beta"]),
                momentum=config["beta"],
            )
        else:
            raise ValueError("unsupported native optimizer")
        self.gas = config["logical_roles"] * config["accumulation"] // dp
        dsconfig = dict(
            train_micro_batch_size_per_gpu=config["micro_batch"],
            gradient_accumulation_steps=self.gas,
            train_batch_size=config["logical_roles"]
            * config["accumulation"]
            * config["micro_batch"],
            zero_optimization={"stage": 0},
            fp16={"enabled": False},
            bf16={"enabled": False},
            gradient_clipping=0.0,
            steps_per_print=100000,
            wall_clock_breakdown=False,
            optimizer_legacy_fusion=False,
        )
        shapes = [tuple(p.shape) for _, p in pairs]
        with torch.no_grad():
            self.engine, _, _, _ = deepspeed.initialize(
                model=pipe, optimizer=optimizer, config=dsconfig
            )
        if self.engine.optimizer is not optimizer or shapes != [
            tuple(p.shape) for group in optimizer.param_groups for p in group["params"]
        ]:
            raise RuntimeError("DeepSpeed changed the logical matrix optimizer contract")
        self.model = pipe
        self.optimizer = optimizer
        self.stage = self.engine.grid.get_stage_id()
        self.replica = self.engine.grid.get_data_parallel_id()
        self.data_group = self.engine.grid.get_data_parallel_group()
        source = min(dist.get_process_group_ranks(self.data_group))
        bindings = []
        for local_name, module in pipe.named_modules():
            if isinstance(module, DecoderBlock):
                index = int(local_name) - 1
                layer = module.layer
                linears = [
                    (name, getattr(layer.mlp, name))
                    for name in ["up_proj", "gate_proj", "down_proj"]
                ]
                bindings.append(
                    (f"model.layers.{index}", layer, layer.self_attn, layer.mlp, linears, False)
                )
        self.policy = NativePolicy(
            bindings,
            config["activation_rank"],
            config["activation_refresh"],
            self.data_group,
            source,
        )
        self.last_gradients = None
        self.capture_gradients = False
        original_step = optimizer.step

        def step(*args, **kwargs):
            if self.capture_gradients:
                self.last_gradients = {
                    name: p.grad.detach().cpu().clone()
                    for name, p in self.named_parameters()
                    if p.grad is not None
                }
            if emit:
                emit("before_optimizer")
            return original_step(*args, **kwargs)

        optimizer.step = step

    def canonical(self, name):
        if name == "tied_modules.token_embedding.weight":
            return "model.embed_tokens.weight"
        match = re.match(r"(\d+)\.(.*)", name)
        if match is None:
            raise ValueError("unmapped native DeepSpeed parameter " + name)
        index = int(match[1])
        tail = match[2]
        if index == 0:
            return "model.embed_tokens." + tail
        if 1 <= index <= self.layers:
            if not tail.startswith("layer."):
                raise ValueError("unexpected decoder state " + name)
            return f"model.layers.{index - 1}." + tail[6:]
        if index == self.layers + 1:
            return "model.norm." + tail
        if index == self.layers + 2:
            return "lm_head." + tail
        raise ValueError("unknown native pipeline layer index")

    def named_parameters(self):
        return [(self.canonical(name), p) for name, p in self.model.named_parameters()]

    def train_step(self, batches, modes, approximate_roles):
        self.policy.begin(modes, self.config["logical_roles"], approximate_roles)
        result = self.engine.train_batch(iter([(b["input_ids"], b["labels"]) for b in batches]))
        self.policy.assert_consumed()
        return result

    def validate(self, batches):
        self.policy.begin([False] * len(batches), self.config["logical_roles"], [])
        result = self.engine.eval_batch(
            iter([(b["input_ids"], b["labels"]) for b in batches]), num_micro_batches=len(batches)
        )
        self.policy.assert_consumed()
        return result

    def save(self, directory, tag, client):
        return self.engine.save_checkpoint(
            str(directory),
            tag=tag,
            client_state=dict(client, native_policy=self.policy.state_dict()),
            save_latest=False,
        )

    def load(self, directory, tag):
        with torch.no_grad():
            path, client = self.engine.load_checkpoint(
                str(directory), tag=tag, load_optimizer_states=True, load_lr_scheduler_states=False
            )
        if path is None:
            raise RuntimeError("native DeepSpeed checkpoint was not found")
        self.policy.load_state_dict(client["native_policy"])
        return client
