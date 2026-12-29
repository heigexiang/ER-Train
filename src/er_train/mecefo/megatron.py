"""Execute the inferred physical layout with Megatron Core's native 1F1B scheduler."""

import torch

from er_train.runtime.framework_policy import NativePolicy
from er_train.runtime.megatron_backend import MegatronBackend

from .training import StageTraining


class Engine(StageTraining, MegatronBackend):
    supports_residual_retry = True

    def __init__(self, plan, slot, lost, store, *, model_provider=None, retained_dp=None):
        import megatron.core as core
        from megatron.core import parallel_state as ps
        from megatron.core import tensor_parallel
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
        from megatron.core.models.gpt.gpt_model import GPTModel
        from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
        from megatron.core.transformer.enums import AttnBackend
        from megatron.core.transformer.transformer_config import TransformerConfig

        if core.__version__ != "0.19.2":
            raise RuntimeError(f"Expected pinned Megatron Core 0.19.2, found {core.__version__}")
        self.setup_mesh(plan, slot, lost, store)
        cfg = self.cfg
        self.config = dict(sequence_length=cfg.length, micro_batch=cfg.micro_batch)
        self.tied = False
        ps.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=self.pp,
            distributed_timeout_minutes=(
                plan.comm_timeout_seconds / 60 if plan.comm_timeout_seconds else 30
            ),
            order="tp-pp-dp",
            create_gloo_process_groups=False,
        )
        tensor_parallel.model_parallel_cuda_manual_seed(cfg.seed + self.stage)
        native = TransformerConfig(
            num_layers=cfg.layers,
            hidden_size=cfg.hidden,
            num_attention_heads=cfg.heads,
            num_query_groups=cfg.heads,
            ffn_hidden_size=cfg.ffn,
            pipeline_model_parallel_size=self.pp,
            pipeline_model_parallel_layout="E"
            + "|".join("t" * n for n in plan.partitions(self.placements))
            + "L",
            params_dtype=torch.float32,
            pipeline_dtype=torch.float16 if cfg.precision == "fp16_flash" else torch.float32,
            use_cpu_initialization=True,
            perform_initialization=lost is None,
            normalization="RMSNorm",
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
            deallocate_pipeline_outputs=False,
            overlap_p2p_comm=False,
            # In the bounded-wait mode, wait on the individual native work handles.
            # A device-wide synchronize after batched P2P has no host-side deadline.
            batch_p2p_comm=plan.comm_timeout_seconds is None,
        )
        provider = model_provider or GPTModel
        spec = get_gpt_layer_local_spec(normalization="RMSNorm")
        if cfg.precision == "fp16_flash":
            from .precision import CoreFlashAttention

            spec.submodules.self_attention.submodules.core_attention = CoreFlashAttention
        self.model = provider(
            config=native,
            transformer_layer_spec=spec,
            vocab_size=cfg.vocab,
            max_sequence_length=cfg.length,
            pre_process=self.stage == 0,
            post_process=self.stage == self.pp - 1,
            parallel_output=False,
            share_embeddings_and_output_weights=False,
            position_embedding_type="rope",
            rotary_percent=1.0,
            rotary_base=10000.0,
        ).cuda()
        if cfg.precision == "fp16_flash" and self.stage == 0:
            self.model.embedding.register_forward_hook(
                lambda mod, args, output: output.float() if self.fp32_residual else output.half()
            )
        self.schedule = get_forward_backward_func(pp_size=self.pp, vp_size=None)
        self.indices = {
            i: int(layer.layer_number) - 1 for i, layer in enumerate(self.model.decoder.layers)
        }
        b = plan.boundaries
        wanted = [i for j in self.stages for i in range(b[j], b[j + 1])]
        if list(self.indices.values()) != wanted:
            raise RuntimeError(
                f"Core layer partition differs from the plan: {self.indices} vs {wanted}"
            )
        self.policies = {}
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, fused=cfg.precision == "fp16_flash"
        )
        self.setup_reduction(store, retained_dp)
        for j in self.stages:
            bindings = []
            for i, layer in enumerate(self.model.decoder.layers):
                if plan.layer_stage(self.indices[i]) == j:
                    bindings.append(
                        (
                            f"decoder.layers.{self.indices[i]}",
                            layer,
                            layer.self_attention,
                            layer.mlp,
                            [
                                ("linear_fc1", layer.mlp.linear_fc1),
                                ("linear_fc2", layer.mlp.linear_fc2),
                            ],
                            True,
                        )
                    )
            self.policies[j] = NativePolicy(
                bindings,
                cfg.projection_rank,
                cfg.refresh,
                local_only=True,
                truncated=True,
                accumulate_low_rank=True,
                fp16_basis=cfg.precision == "fp16_flash",
                preserve_rng_state=model_provider is not None,
                recompute_takeover_ffn=cfg.recompute_takeover_ffn,
            )

    def logical_stage(self, name):
        if name.startswith("decoder.layers."):
            return self.plan.layer_stage(int(name.split(".")[2]))
        if name.startswith("embedding."):
            return 0
        if name.startswith(("output_layer.", "decoder.final_layernorm.")):
            return self.plan.pp - 1
        raise ValueError(f"Unmapped model state {name}")

    def _configure_fp32_residual(self):
        self.model.config.fp32_residual_connection = True
        self.model.config.pipeline_dtype = torch.float32

    def _train_once(self, step, batches):
        self.optimizer.zero_grad(set_to_none=True)
        self.prepare_step(step)
        loss = self._run_schedule(batches, False)
        self.reduce_gradients()
        self.optimizer.step()
        return loss, sum(p.approximate_forwards for p in self.policies.values())
