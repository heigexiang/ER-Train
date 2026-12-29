"""Megatron Core GPTModel + native 1F1B and distributed model checkpoints.

The adapter uses Core 0.19.2 with TP=1, fixed pipeline depth and FP32.
Native execution requires CUDA and Triton.
"""

import io
import re
from pathlib import Path

import torch
import torch.distributed as dist

from .framework_policy import NativePolicy
from .golore_variants import GoLoreOptimizer
from .optimizer import LogicalGoLore
from .storage import atomic_bytes


def grouped_qkv(q, k, v, heads, groups):
    """HF separate projections -> Core's [q(group),k(group),v(group)] rows."""
    if heads % groups or q.shape[0] % heads:
        raise ValueError("invalid grouped-query projection")
    dim = q.shape[0] // heads
    hidden = q.shape[1]
    queries = heads // groups
    if k.shape != (groups * dim, hidden) or v.shape != k.shape:
        raise ValueError("invalid key/value projection shape")
    return torch.cat(
        [
            q.reshape(groups, queries * dim, hidden),
            k.reshape(groups, dim, hidden),
            v.reshape(groups, dim, hidden),
        ],
        dim=1,
    ).reshape(-1, hidden)


def hf_layer_weights(layer, heads, groups, getter=lambda parameter: parameter):
    a = layer.self_attn
    m = layer.mlp
    return {
        "input_layernorm.weight": getter(layer.input_layernorm.weight),
        "pre_mlp_layernorm.weight": getter(layer.post_attention_layernorm.weight),
        "self_attention.linear_qkv.weight": grouped_qkv(
            getter(a.q_proj.weight), getter(a.k_proj.weight), getter(a.v_proj.weight), heads, groups
        ),
        "self_attention.linear_proj.weight": getter(a.o_proj.weight),
        # Core SwiGLU splits fc1 as activation(gate) * value(up).
        "mlp.linear_fc1.weight": torch.cat(
            [getter(m.gate_proj.weight), getter(m.up_proj.weight)], dim=0
        ),
        "mlp.linear_fc2.weight": getter(m.down_proj.weight),
    }


def rotary_base(config):
    parameters = getattr(config, "rope_parameters", None)
    if parameters is None:
        return getattr(config, "rope_theta", 10000.0)
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("scaled RoPE needs an explicitly verified Core conversion")
    return parameters["rope_theta"]


def causal_loss_with_record(logits, labels):
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1)
    )
    # Core scales the returned loss in-place by microbatch count. The reported
    # unscaled loss must own separate storage, including in forward-only runs.
    return loss, {"lm loss": loss.detach().clone()}


class MegatronBackend:
    def __init__(self, full, config, pp, emit=None):
        if not torch.cuda.is_available() or config["device"] != "cuda":
            raise RuntimeError("Megatron Core pipeline parallelism requires CUDA")
        import megatron.core as core
        from megatron.core import parallel_state, tensor_parallel
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.models.gpt.gpt_model import GPTModel
        from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
        from megatron.core.transformer.enums import AttnBackend
        from megatron.core.transformer.transformer_config import TransformerConfig

        if core.__version__ != "0.19.2":
            raise RuntimeError("Megatron adapter requires Core 0.19.2")
        hf = full.config
        if (
            config["precision"] != "fp32"
            or hf.model_type != "llama"
            or hf.attention_dropout != 0
            or getattr(hf, "attention_bias", False)
            or getattr(hf, "mlp_bias", False)
            or hf.hidden_act != "silu"
        ):
            raise ValueError("Core adapter requires FP32 bias-free Llama and dropout=0")
        if (
            getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
            != hf.hidden_size // hf.num_attention_heads
        ):
            raise ValueError(
                "nonstandard attention head dimensions need a separate verified Core mapping"
            )
        if config["activation_basis"] != "weight_svd":
            raise ValueError("Core policy requires weight SVD")
        world = dist.get_world_size()
        dp = world // pp
        if world % pp or config["logical_roles"] % dp or hf.num_hidden_layers % pp:
            raise ValueError("fixed Core PP and logical batch must divide the model/grid")
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=pp,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            order="tp-pp-dp",
            create_gloo_process_groups=False,
        )
        tensor_parallel.model_parallel_cuda_manual_seed(config["seed"])
        self.stage = parallel_state.get_pipeline_model_parallel_rank()
        self.replica = parallel_state.get_data_parallel_rank()
        self.pp, self.dp, self.config = pp, dp, config
        self.data_group = parallel_state.get_data_parallel_group()
        self.embedding_group = parallel_state.get_embedding_group(check_initialized=False)
        self.tied = bool(hf.tie_word_embeddings)
        native = TransformerConfig(
            num_layers=hf.num_hidden_layers,
            hidden_size=hf.hidden_size,
            num_attention_heads=hf.num_attention_heads,
            num_query_groups=hf.num_key_value_heads,
            ffn_hidden_size=hf.intermediate_size,
            kv_channels=hf.hidden_size // hf.num_attention_heads,
            pipeline_model_parallel_size=pp,
            tensor_model_parallel_size=1,
            params_dtype=torch.float32,
            pipeline_dtype=torch.float32,
            use_cpu_initialization=True,
            sequence_parallel=False,
            normalization="RMSNorm",
            layernorm_epsilon=hf.rms_norm_eps,
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_backend=AttnBackend.local,
            attention_softmax_in_fp32=True,
            apply_query_key_layer_scaling=False,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            masked_softmax_fusion=False,
            persist_layer_norm=False,
            gradient_accumulation_fusion=False,
            recompute_granularity=None,
            deallocate_pipeline_outputs=False,
            overlap_p2p_comm=False,
            batch_p2p_comm=True,
        )
        self.model = GPTModel(
            config=native,
            transformer_layer_spec=get_gpt_layer_local_spec(normalization="RMSNorm"),
            vocab_size=hf.vocab_size,
            max_sequence_length=hf.max_position_embeddings,
            pre_process=self.stage == 0,
            post_process=self.stage == pp - 1,
            parallel_output=False,
            share_embeddings_and_output_weights=self.tied,
            position_embedding_type="rope",
            rotary_percent=1.0,
            rotary_base=rotary_base(hf),
        ).cuda()
        self.indices = {
            i: int(layer.layer_number) - 1 for i, layer in enumerate(self.model.decoder.layers)
        }
        expected = {}
        if self.model.pre_process:
            expected["embedding.word_embeddings.weight"] = full.model.embed_tokens.weight
        if self.model.post_process:
            expected["decoder.final_layernorm.weight"] = full.model.norm.weight
            if not (self.tied and self.model.pre_process):
                expected["output_layer.weight"] = full.lm_head.weight
        for local_index, global_index in self.indices.items():
            for suffix, value in hf_layer_weights(
                full.model.layers[global_index], hf.num_attention_heads, hf.num_key_value_heads
            ).items():
                expected[f"decoder.layers.{local_index}.{suffix}"] = value
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name not in expected:
                    raise RuntimeError("unmapped native Core parameter " + name)
                if param.shape != expected[name].shape:
                    raise RuntimeError("Core/HF shape mismatch " + name)
                param.copy_(expected.pop(name))
        if expected:
            raise RuntimeError("unused HF to Core weight mapping: " + str(list(expected)))
        pairs = self.named_parameters()
        if config["optimizer"] == "golore" and "golore_implementation" in config:
            self.optimizer = GoLoreOptimizer(self.model, self.canonical, hf, config)
        elif config["optimizer"] == "golore":
            self.optimizer = LogicalGoLore(
                pairs,
                lr=config["lr"],
                rank=config["rank"],
                refresh=config["refresh"],
                beta=config["beta"],
                seed=config["seed"],
            )
        elif config["optimizer"] == "momentum":
            self.optimizer = torch.optim.SGD(
                [p for _, p in pairs],
                lr=config["lr"] * (1 - config["beta"]),
                momentum=config["beta"],
            )
        else:
            raise ValueError("unsupported Core optimizer")
        bindings = []
        for i, layer in enumerate(self.model.decoder.layers):
            bindings.append(
                (
                    f"decoder.layers.{self.indices[i]}",
                    layer,
                    layer.self_attention,
                    layer.mlp,
                    [("linear_fc1", layer.mlp.linear_fc1), ("linear_fc2", layer.mlp.linear_fc2)],
                    True,
                )
            )
        source = min(dist.get_process_group_ranks(self.data_group))
        self.policy = NativePolicy(
            bindings,
            config["activation_rank"],
            config["activation_refresh"],
            self.data_group,
            source,
        )
        self.gas = config["logical_roles"] * config["accumulation"] // dp
        self.schedule = get_forward_backward_func(pp_size=pp, vp_size=None)
        self.emit = emit
        self.capture_gradients = False
        self.last_gradients = None

    def canonical(self, name):
        match = re.match(r"decoder.layers.(\d+)\.(.*)", name)
        if match:
            name = f"decoder.layers.{self.indices[int(match[1])]}.{match[2]}"
        if self.tied and name == "output_layer.weight":
            name = "embedding.word_embeddings.weight"
        return name

    def named_parameters(self):
        return [(self.canonical(n), p) for n, p in self.model.named_parameters()]

    def _run_schedule(self, batches, forward_only):
        def forward_step(iterator, model):
            item = next(iterator)
            ids = item["input_ids"]
            from er_train.mecefo.precision import position_ids

            positions = position_ids(ids.shape[1], ids.device).expand_as(ids)
            use_flash = getattr(getattr(self, "cfg", None), "precision", None) == "fp16_flash"
            mask = (
                None
                if use_flash
                else torch.ones((ids.shape[1], ids.shape[1]), device=ids.device, dtype=torch.bool)
                .triu(1)
                .view(1, 1, ids.shape[1], ids.shape[1])
            )
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_flash):
                logits = model(ids, positions, mask, labels=None)
            if use_flash and self.stage < self.pp - 1:
                logits = logits.float() if getattr(self, "fp32_residual", False) else logits.half()

            def loss_fn(value):
                loss, record = causal_loss_with_record(value, item["labels"])
                if use_flash and loss.requires_grad:
                    loss.register_hook(lambda grad: grad * self.loss_scale)
                return loss, record

            return logits, loss_fn

        rows = self.schedule(
            forward_step_func=forward_step,
            data_iterator=iter(batches),
            model=self.model,
            num_microbatches=len(batches),
            seq_length=self.config["sequence_length"],
            micro_batch_size=self.config["micro_batch"],
            forward_only=forward_only,
        )
        result = torch.zeros((), device="cuda", dtype=torch.float64)
        if self.stage == self.pp - 1:
            result = sum(row["lm loss"].double() for row in rows) / len(rows)
        # Only final stages contribute. Average over the DP replicas.
        dist.all_reduce(result)
        return result / self.dp

    def train_step(self, batches, modes, approximate_roles):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        self.policy.begin(modes, self.config["logical_roles"], approximate_roles)
        loss = self._run_schedule(batches, False)
        self.policy.assert_consumed()
        for _, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, group=self.data_group)
            p.grad.div_(self.dp)
        if self.tied and self.pp > 1 and self.stage in [0, self.pp - 1]:
            dist.all_reduce(
                self.model.shared_embedding_or_output_weight().grad, group=self.embedding_group
            )
        if not all(
            torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None
        ):
            raise ValueError("nonfinite Core gradient")
        if self.capture_gradients:
            self.last_gradients = {
                n: p.grad.detach().cpu().clone()
                for n, p in self.named_parameters()
                if p.grad is not None
            }
        if self.emit:
            self.emit("before_optimizer")
        self.optimizer.step()
        return loss

    def validate(self, batches):
        self.model.eval()
        self.policy.begin([False] * len(batches), self.config["logical_roles"], [])
        with torch.no_grad():
            result = self._run_schedule(batches, True)
        self.policy.assert_consumed()
        return result

    def save(self, directory, tag, client):
        from megatron.core import dist_checkpointing

        path = Path(directory) / tag
        model_path = path / "model"
        model_path.mkdir(parents=True, exist_ok=True)
        dist_checkpointing.save(
            {"model": self.model.sharded_state_dict()},
            str(model_path),
            async_sharded_save=False,
            async_strategy="mcore",
            verify_integrity=True,
        )
        if self.replica == 0:
            stream = io.BytesIO()
            torch.save(
                dict(
                    optimizer=self.optimizer.state_dict(),
                    native_policy=self.policy.state_dict(),
                    client=client,
                ),
                stream,
            )
            atomic_bytes(path / f"optimizer-policy-pp{self.stage}.pt", stream.getvalue())
        dist.barrier()

    def load(self, directory, tag):
        from megatron.core import dist_checkpointing

        path = Path(directory) / tag
        state = dist_checkpointing.load(
            {"model": self.model.sharded_state_dict()}, str(path / "model"), verify_integrity=True
        )
        self.model.load_state_dict(state["model"])
        sidecar = torch.load(
            path / f"optimizer-policy-pp{self.stage}.pt", map_location="cpu", weights_only=False
        )
        self.optimizer.load_state_dict(sidecar["optimizer"])
        self.policy.load_state_dict(sidecar["native_policy"])
        return sidecar["client"]
