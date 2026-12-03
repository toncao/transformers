"""FlexAttention for Inkling’s relative-position table and per-query attention sink."""

from functools import cache

import torch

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


def residual_attention_implementation(implementation):
    return "eager" if implementation == INKLING_FLEX else implementation


@cache
def compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, dynamic=True, fullgraph=True)


block_masks = {}


def block_mask(length: int, window: int | None, device: torch.device):
    """BlockMask for `length` queries over the sink key plus `length` real keys."""
    from torch.nn.attention.flex_attention import create_block_mask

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
    batch, kv_heads, length, head_dim = k.shape
    zeros = k.new_zeros(batch, kv_heads, 1, head_dim)
    output = compiled_flex()(
        q,
        torch.cat([zeros, k], dim=2),
        torch.cat([zeros, v], dim=2),
        score_mod=InklingScore(position_bias, sink),
        block_mask=block_mask(length, sliding_window, q.device),
        scale=scaling,
        enable_gqa=True,
        kernel_options={"BACKEND": "TRITON"},
    )
    return output.transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register(INKLING_FLEX, inkling_flex_attention)
