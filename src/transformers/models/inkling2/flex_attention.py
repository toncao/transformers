"""FlexAttention for Inkling’s relative-position table and per-query attention sink."""

import torch

from ...integrations.sdpa_attention import sdpa_attention_forward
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


class InklingMask:
    """mask_mod: the sink key 0 plus the causal real keys, within `window` if given."""

    def __init__(self, window: int | None):
        self.window = window

    def __call__(self, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx + 1
        visible = distance >= 0 if self.window is None else (distance >= 0) & (distance < self.window)
        return (kv_idx == 0) | visible


compiled_flex = None
block_masks = {}


def block_mask(length: int, window: int | None, device: torch.device):
    """BlockMask for `length` queries over the sink key plus `length` real keys."""
    from torch.nn.attention.flex_attention import create_block_mask

    key = (length, window, device)
    if key not in block_masks:
        block_masks[key] = create_block_mask(InklingMask(window), None, None, length, length + 1, device=device)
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
    global compiled_flex
    if sinks is None:
        # The block and message residuals attend over block states without a sink or relative bias
        return sdpa_attention_forward(module, q, k, v, attention_mask, dropout=dropout, scaling=scaling)
    if dropout:
        raise ValueError("Inkling FlexAttention requires zero attention dropout")
    if compiled_flex is None:
        from torch.nn.attention.flex_attention import flex_attention

        compiled_flex = torch.compile(flex_attention, dynamic=True, fullgraph=True)
    sink = sinks.squeeze(-1)
    batch, kv_heads, length, head_dim = k.shape
    zeros = k.new_zeros(batch, kv_heads, 1, head_dim)
    output = compiled_flex(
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
