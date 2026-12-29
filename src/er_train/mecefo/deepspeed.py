"""Bind the derived layer boundaries to DeepSpeed's PipelineModule and TrainSchedule."""

import os
from itertools import accumulate

import torch
from torch import nn

from er_train.runtime.deepspeed_backend import DecoderBlock, DeepSpeedBackend
from er_train.runtime.framework_policy import NativePolicy

from .training import StageTraining


class Engine(StageTraining, DeepSpeedBackend):
    supports_residual_retry = True
    shadow = None

    def __init__(self, plan, slot, lost, store, *, model_provider=None, retained_dp=None):
        if plan.takeover == "bamboo_eager" and model_provider is not None:
            raise ValueError("bamboo_eager requires the built-in dense Llama layer specifications")
        self.setup_mesh(plan, slot, lost, store)
        # Each supervised child sees its assigned device at local ordinal zero.
        os.environ.update(
            LOCAL_RANK="0",
            RANK=str(self.stage),
            WORLD_SIZE=str(self.pp),
            LOCAL_SIZE=str(self.pp),
        )
        import deepspeed
        from deepspeed.pipe import LayerSpec, PipelineModule
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import (
            LlamaDecoderLayer,
            LlamaRMSNorm,
            LlamaRotaryEmbedding,
        )

        if deepspeed.__version__ != "0.19.8":
            raise RuntimeError("DeepSpeed adapter requires 0.19.8")
        if plan.device == "cpu":
            # Each replica is a separate world. Use Gloo's group-scoped collectives
            # rather than the optional node-wide shared-memory extension.
            deepspeed.ops.__compatible_ops__["deepspeed_shm_comm"] = False
        deepspeed.init_distributed(auto_mpi_discovery=False)
        c = self.cfg
        self.layers, self.tied = c.layers, False
        hf = LlamaConfig(
            vocab_size=c.vocab,
            hidden_size=c.hidden,
            num_hidden_layers=c.layers,
            num_attention_heads=c.heads,
            num_key_value_heads=c.heads,
            intermediate_size=c.ffn,
            max_position_embeddings=c.length,
            tie_word_embeddings=False,
        )
        use_flash = c.precision == "fp16_flash"
        owner = self
        hf._attn_implementation = "sdpa" if use_flash else "eager"
        from .precision import SDPBackend, position_ids, sdpa_kernel

        class Embedding(nn.Embedding):
            def forward(self, ids):
                output = super().forward(ids)
                return output.half() if use_flash and not owner.fp32_residual else output

        class Output(nn.Linear):
            def forward(self, x):
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_flash):
                    return super().forward(x)

        class Block(DecoderBlock):
            def __init__(self, idx):
                super().__init__(LlamaDecoderLayer(hf, idx), LlamaRotaryEmbedding(hf), hf)

            def forward(self, hidden):
                if not use_flash:
                    return super().forward(hidden)
                if owner.fp32_residual:
                    hidden = hidden.float()
                positions = position_ids(hidden.shape[1], hidden.device)
                key = (hidden.device, hidden.dtype, hidden.shape[1])
                if getattr(self, "_rope_key", None) != key:
                    self._rope = self.rotary(hidden, position_ids=positions)
                    if owner.fp32_residual:
                        self._rope = tuple(v.half() for v in self._rope)
                    self._rope_key = key
                with (
                    torch.autocast("cuda", dtype=torch.float16),
                    sdpa_kernel(SDPBackend.FLASH_ATTENTION),
                ):
                    output = self.layer(
                        hidden,
                        attention_mask=None,
                        position_ids=positions,
                        position_embeddings=self._rope,
                        use_cache=False,
                    )
                self.flash_calls = getattr(self, "flash_calls", 0) + 1
                return output.float() if owner.fp32_residual else output.half()

        specs = [LayerSpec(Embedding, c.vocab, c.hidden)]
        specs.extend(LayerSpec(Block, i) for i in range(c.layers))
        specs.extend(
            (
                LayerSpec(LlamaRMSNorm, c.hidden, eps=hf.rms_norm_eps),
                LayerSpec(Output, c.hidden, c.vocab, bias=False),
            )
        )
        if model_provider is not None:
            specs = list(model_provider(c))
            if len(specs) != c.layers + 3:
                raise ValueError(
                    "Expected embedding, one DecoderBlock per layer, norm and output head"
                )
        parts = (
            [0]
            + [1 + n for n in list(accumulate(plan.partitions(self.placements)))[:-1]]
            + [len(specs)]
        )

        class PlannedPipeline(PipelineModule):
            def _partition_layers(self, method="uniform"):
                self.parts = parts
                i = self._topo.get_coord(self.global_rank).pipe
                self._set_bounds(start=parts[i], stop=parts[i + 1])

        def loss_fn(logits, labels):
            loss = nn.functional.cross_entropy(
                logits[:, :-1].float().reshape(-1, c.vocab), labels[:, 1:].reshape(-1)
            )

            if use_flash and loss.requires_grad:
                loss.register_hook(lambda grad: grad * self.loss_scale)
            return loss

        from contextlib import nullcontext

        from transformers.initialization import no_init_weights

        with torch.no_grad(), no_init_weights() if lost is not None else nullcontext():
            self.model = PlannedPipeline(
                layers=specs,
                num_stages=self.pp,
                loss_fn=loss_fn,
                activation_checkpoint_interval=0,
            )
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=c.lr, fused=use_flash)
        options = dict(
            train_micro_batch_size_per_gpu=c.micro_batch,
            gradient_accumulation_steps=c.microbatches,
            train_batch_size=c.micro_batch * c.microbatches,
            zero_optimization={"stage": 0},
            fp16={"enabled": False},
            bf16={"enabled": False},
            gradient_clipping=0.0,
            steps_per_print=100000,
            wall_clock_breakdown=False,
            optimizer_legacy_fusion=False,
        )
        with torch.no_grad():
            self.engine, _, _, _ = deepspeed.initialize(
                model=self.model, optimizer=self.optimizer, config=options
            )
        if (
            self.engine.optimizer is not self.optimizer
            or self.engine.grid.get_stage_id() != self.stage
        ):
            raise RuntimeError("DeepSpeed engine did not retain planned stage and optimizer")
        if plan.device == "cpu" and self.pp > 1:
            # Raw Gloo P2P waits otherwise have no explicit deadline on the macOS UV transport.
            from datetime import timedelta

            import torch.distributed as dist
            from deepspeed.runtime.pipe import p2p

            # The process group contains one pipeline and TP=1, so rank equals
            # stage. These functions may run during the next engine's warmup.
            # Do not capture the grid of the previous (shorter) pipeline.

            def send(tensor, dest_stage, async_op=False):
                assert not async_op
                dist.isend(tensor, dest_stage).wait(timedelta(seconds=6))

            def recv(tensor, src_stage, async_op=False):
                assert not async_op
                dist.irecv(tensor, src_stage).wait(timedelta(seconds=6))

            p2p.send, p2p.recv = send, recv
        self.setup_reduction(store, retained_dp)
        bindings = {j: [] for j in self.stages}
        for name, block in self.model.named_modules():
            if isinstance(block, DecoderBlock):
                idx = int(name) - 1
                layer = block.layer
                linears = [
                    (k, getattr(layer.mlp, k)) for k in ("up_proj", "gate_proj", "down_proj")
                ]
                bindings[plan.layer_stage(idx)].append(
                    (
                        f"model.layers.{idx}",
                        layer,
                        layer.self_attn,
                        layer.mlp,
                        linears,
                        False,
                    )
                )
        if any(
            len(items) != plan.boundaries[j + 1] - plan.boundaries[j]
            for j, items in bindings.items()
        ):
            raise ValueError(
                "DeepSpeed model provider must expose every planned Llama DecoderBlock"
            )
        self.policies = {
            j: NativePolicy(
                items,
                c.projection_rank,
                c.refresh,
                local_only=True,
                truncated=True,
                accumulate_low_rank=True,
                fp16_basis=use_flash,
                preserve_rng_state=model_provider is not None,
                recompute_takeover_ffn=c.recompute_takeover_ffn,
            )
            for j, items in bindings.items()
        }
        self.optimizer.register_step_pre_hook(lambda *_: self.reduce_gradients())

    def logical_stage(self, name):
        if name.startswith("model.layers."):
            return self.plan.layer_stage(int(name.split(".")[2]))
        if name.startswith("model.embed_tokens."):
            return 0
        if name.startswith(("model.norm.", "lm_head.")):
            return self.plan.pp - 1
        raise ValueError(f"Unknown DeepSpeed state {name}")

    def _configure_fp32_residual(self):
        # The next send includes new metadata and the receivers rebuild their buffers.
        self.engine.reset_activation_shape()

    def _reset_overflow_attempt(self):
        from deepspeed.runtime.pipe.engine import TRAIN_BATCH_TIMER

        super()._reset_overflow_attempt()
        # The 0.19.8 PipelineEngine exits _exec_optimizer_step before touching
        # Adam or advancing global_steps. Its schedule timer and flag are still open.
        self.engine._force_grad_boundary = False
        self.engine.timers(TRAIN_BATCH_TIMER).stop()

    def _train_once(self, step, batches):
        if self.shadow is not None:
            self.shadow.begin(batches)
        self.prepare_step(step)
        loss = self.engine.train_batch(iter((b["input_ids"], b["labels"]) for b in batches))
        return loss, sum(p.approximate_forwards for p in self.policies.values())
