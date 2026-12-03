"""FlexAttention for Inkling’s relative-position table and per-query attention sink."""

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from ...masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS


INKLING_FLEX = "inkling_flex"


class InklingScore:
    """score_mod: the sink logit on the virtual key 0, scores plus relative bias on the
    real keys (real key j sits at index j + 1)."""

    def __init__(self, table: torch.Tensor, sink: torch.Tensor):
        self.table = table
        self.sink = sink

    def __call__(self, score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx + 1
        inside = (distance >= 0) & (distance < self.table.shape[-1])
        index = distance.clamp(0, self.table.shape[-1] - 1)
        bias = torch.where(inside, self.table[b, h, q_idx, index], 0.0)
        return torch.where(kv_idx == 0, self.sink[b, h, q_idx], score + bias)


def causal_mask(b, h, q_idx, kv_idx):
    return (kv_idx == 0) | (kv_idx <= q_idx + 1)


class SlidingMask:
    def __init__(self, window):
        self.window = window

    def __call__(self, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx + 1
        return (kv_idx == 0) | ((distance >= 0) & (distance < self.window))


class MaskedInklingScore(InklingScore):
    def __init__(self, table, sink, mask):
        super().__init__(table, sink)
        self.mask = mask

    def __call__(self, score, b, h, q_idx, kv_idx):
        real_key = (kv_idx - 1).clamp_min(0)
        if self.mask.ndim == 2:
            allowed = self.mask[b, real_key] != 0
        elif self.mask.dtype == torch.bool:
            allowed = self.mask[b, 0, q_idx, real_key]
        else:
            allowed = self.mask[b, 0, q_idx, real_key] == 0
        score = super().__call__(score, b, h, q_idx, kv_idx)
        return torch.where((kv_idx == 0) | allowed, score, -float("inf"))


compiled_flex = torch.compile(flex_attention, dynamic=True)
block_masks = {}


def block_mask(length: int, window: int | None, device: torch.device):
    """BlockMask for `length` queries over the sink key plus `length` real keys."""
    key = (length, window, device)
    if key not in block_masks:
        mask_mod = causal_mask if window is None else SlidingMask(window)
        block_masks[key] = create_block_mask(mask_mod, None, None, length, length + 1, device=device)
    return block_masks[key]


def inkling_flex_attention(
    module,
    q,
    k,
    v,
    attention_mask,
    scaling,
    dropout=0.0,
    sliding_window=None,
    position_bias=None,
    sinks=None,
    **kwargs,
):
    if dropout:
        raise ValueError("Inkling FlexAttention requires zero attention dropout")
    sink = sinks.squeeze(-1)
    score = (
        InklingScore(position_bias, sink)
        if attention_mask is None
        else MaskedInklingScore(position_bias, sink, attention_mask)
    )
    batch, kv_heads, length, head_dim = k.shape
    zeros = k.new_zeros(batch, kv_heads, 1, head_dim)
    output = compiled_flex(
        q,
        torch.cat([zeros, k], dim=2),
        torch.cat([zeros, v], dim=2),
        score_mod=score,
        block_mask=block_mask(length, sliding_window, q.device),
        scale=scaling,
        enable_gqa=True,
        kernel_options={"BACKEND": "TRITON"},
    )
    return output.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register(INKLING_FLEX, inkling_flex_attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING_FLEX, eager_mask)
