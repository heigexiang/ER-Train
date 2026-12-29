"""Dense causal attention kernels for the FP16 FlashAttention profile (TP=1, zero dropout)."""

from functools import lru_cache

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel


@lru_cache(maxsize=16)
def position_ids(length, device):
    return torch.arange(length, device=device).unsqueeze(0)


class CoreFlashAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_number,
        attn_mask_type,
        attention_type,
        attention_dropout=None,
        softmax_scale=None,
        **kwargs,
    ):
        super().__init__()
        if config.attention_dropout or config.num_query_groups != config.num_attention_heads:
            raise ValueError("FP16 profile requires dense self-attention without dropout")
        self.softmax_scale = softmax_scale
        self.calls = 0

    def forward(
        self,
        query,
        key,
        value,
        attention_mask=None,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
    ):
        if any(x is not None for x in (attention_mask, attention_bias, packed_seq_params)):
            raise ValueError("FP16 FlashAttention requires unpadded causal sequences")
        if query.device.type != "cuda":
            raise ValueError("CUDA flash kernel required")
        q, k, v = (t.permute(1, 2, 0, 3).to(torch.float16) for t in (query, key, value))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            output = nn.functional.scaled_dot_product_attention(
                q, k, v, dropout_p=0.0, is_causal=True, scale=self.softmax_scale
            )
        self.calls += 1
        return output.permute(2, 0, 1, 3).flatten(2).contiguous()
