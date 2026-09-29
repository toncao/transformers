# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch DeepSeek-V4.1-Flash.

Dense BF16 port of `DeepSeek-V4.1-Flash/inference/{model,engram,vision}.py`. The reference implements
every GEMM through TileLang FP8 / FP4 kernels and every attention through a fused `sparse_attn`
gather; this port re-expresses the same arithmetic with ordinary PyTorch operators and ordinary dense
parameters. Quantisation-only steps (`act_quant`, `fp4_act_quant`, the `.scale` companions) have no
BF16 counterpart and are intentionally absent.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache, DynamicSlidingWindowLayer
from ...generation import GenerationMixin, GenerationMode
from ...masking_utils import create_sliding_window_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.generic import maybe_autocast, merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4GroupedLinear,
    DeepseekV4HyperConnection,
    DeepseekV4MLP,
    DeepseekV4RotaryEmbedding,
    DeepseekV4UnweightedRMSNorm,
    apply_rotary_pos_emb,
)
from .configuration_deepseek_v41 import DeepseekV41Config, DeepseekV41TextConfig, DeepseekV41VisionConfig


logger = logging.get_logger(__name__)


# Token roles inside an image span. Every one of those positions carries `config.image_token_id` in
# `input_ids`; only `token_types` tells them apart
# (`DeepSeek-V4.1-Flash/inference/image_processor.py:22-23`).
TEXT_TOKEN_TYPE = -1
IMAGE_START_TOKEN_TYPE = 0
IMAGE_TOKEN_TYPE = 1
IMAGE_NEW_LINE_TOKEN_TYPE = 2
IMAGE_END_TOKEN_TYPE = 3


class DeepseekV41RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1.0e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Reference order (`model.py:288-293`): normalize in fp32, multiply by the weight in fp32, and
        # only then cast back. V3/V4's shared implementation casts the normalized activation down
        # before the weight multiply, which loses a little precision at `rms_norm_eps = 1e-20`.
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.square().mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class DeepseekV41UnweightedRMSNorm(DeepseekV4UnweightedRMSNorm):
    pass


class DeepseekV41RotaryEmbedding(DeepseekV4RotaryEmbedding):
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type=None):
        # Native V4.1 rotates `x.float()` by FP32 complex frequencies and casts only the rotated
        # activation back (`model.py:369-405`). Returning FP32 coefficients preserves that boundary.
        inv_freq = getattr(self, f"{layer_type}_inv_freq")
        attention_scaling = getattr(self, f"{layer_type}_attention_scaling")
        inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            cos = freqs.cos() * attention_scaling
            sin = freqs.sin() * attention_scaling
        return cos, sin


class DeepseekV41GroupedLinear(DeepseekV4GroupedLinear):
    pass


class DeepseekV41FP32Linear(nn.Linear):
    """Linear projection with BF16 storage and source-specified FP32 arithmetic.

    Keeping the calculation in the weight-owning module is required for device-map and CPU/disk
    offload hooks, which materialize and align that module's parameters immediately before forward.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.float()
        return F.linear(hidden_states.float(), self.weight.float(), bias)


class DeepseekV41LMHeadLinear(nn.Linear):
    """Chunked FP32 vocabulary projection without a second full-size FP32 weight tensor."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.float()
        return torch.cat(
            [F.linear(hidden_states, weight.float()) for weight in self.weight.split(16384, dim=0)], dim=-1
        )


class DeepseekV41MLP(DeepseekV4MLP):
    def __init__(self, config):
        super().__init__(config)
        self.limit = config.swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Native projections stay in the activation/weight dtype. Only SwiGLU and clamping are FP32;
        # the nonlinear result is cast back before the BF16 down projection (`model.py:840-851`).
        dtype = hidden_states.dtype
        gate = self.gate_proj(hidden_states).float()
        up = self.up_proj(hidden_states).float()
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down_proj((self.act_fn(gate) * up).to(dtype))


class DeepseekV41IndexerScorer(nn.Module):
    r"""Lightning-indexer scoring head: `∑_h w_{t,h} · ReLU(q_{t,h} · K^IComp_s)`."""

    def __init__(self, config: DeepseekV41Config):
        super().__init__()
        self.softmax_scale = config.index_head_dim**-0.5
        self.weights_scaling = config.index_n_heads**-0.5
        self.weights_proj = nn.Linear(config.hidden_size, config.index_n_heads, bias=False)

    def forward(self, q: torch.Tensor, compressed_kv: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        # Native V4.1 keeps these products and reductions in the activation dtype. In particular,
        # top-k selection observes the BF16 score boundaries, so this must not inherit V4's FP32
        # promotion (`model.py:554-557`).
        weights = self.weights_proj(hidden_states) * (self.softmax_scale * self.weights_scaling)
        scores = torch.einsum("bshd,btd->bsht", q, compressed_kv)
        return (scores.relu() * weights.unsqueeze(-1)).sum(dim=2)


def deepseek_v41_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    selected_key_value: torch.Tensor | None = None,
    selected_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ordinary-PyTorch equivalent of V4.1 sparse attention with FP32 accumulation.

    Query/key/value storage remains BF16. Score GEMMs, scaling, the sink-augmented softmax denominator,
    and the combined value accumulation are FP32. Unnormalized exponentials are rounded to the value
    dtype before their products, matching the native kernel's `acc_s_cast` boundary (`kernel.py:341-386`).
    """
    window_scores = torch.matmul(query.float(), key.float().transpose(2, 3)) * module.scaling
    if attention_mask is not None:
        window_scores = window_scores + attention_mask.float()

    score_parts = [window_scores]
    if selected_key_value is not None:
        compressed_scores = torch.einsum("bhqd,bqkd->bhqk", query.float(), selected_key_value.float())
        compressed_scores = compressed_scores * module.scaling
        if selected_mask is not None:
            compressed_scores = compressed_scores + selected_mask.float()
        score_parts.append(compressed_scores)
    value_scores = torch.cat(score_parts, dim=-1)
    scores_max = value_scores.max(dim=-1, keepdim=True).values
    # The kernel seeds an all-invalid row with finite -1e30 rather than -inf (`kernel.py:352-355`).
    scores_max = torch.where(torch.isneginf(scores_max), torch.full_like(scores_max, -1.0e30), scores_max)
    value_exp_scores = torch.exp(value_scores - scores_max)
    sinks = module.sinks[None, :, None, None].expand(*query.shape[:-1], 1).float()
    denominator = value_exp_scores.sum(dim=-1, keepdim=True) + torch.exp(sinks - scores_max)
    value_exp_scores = torch.dropout(value_exp_scores, dropout, train=module.training)

    # The native kernel rounds the unnormalized exponentials to BF16 for the value GEMM, accumulates
    # that numerator in FP32, and only then divides by the FP32 denominator.
    window_length = key.shape[-2]
    window_exp_scores = value_exp_scores[..., :window_length].to(value.dtype)
    output = torch.matmul(window_exp_scores.float(), value.float())
    if selected_key_value is not None:
        selected_exp_scores = value_exp_scores[..., window_length:].to(selected_key_value.dtype)
        output = output + torch.einsum("bhqk,bqkd->bhqd", selected_exp_scores.float(), selected_key_value.float())
    output = output / denominator
    attention_weights = value_exp_scores / denominator
    return output.to(query.dtype).transpose(1, 2).contiguous(), attention_weights


def deepseek_v41_lm_head(hidden_states: torch.Tensor, lm_head: DeepseekV41LMHeadLinear) -> torch.Tensor:
    """Invoke the weight-owning chunked head so device/offload hooks run before FP32 projection."""
    return lm_head(hidden_states)


def validate_deepseek_v41_unpadded_inputs(
    input_ids: torch.Tensor | None, attention_mask: torch.Tensor | None, pad_token_id: int | None
) -> None:
    """Reject padding before compressor or Engram state can be mutated."""
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
            raise ValueError("DeepSeek-V4.1 accepts only a 2D, unpadded attention mask.")
        has_padding = not bool(torch.all(attention_mask != 0))
    else:
        has_padding = input_ids is not None and pad_token_id is not None and bool(torch.any(input_ids == pad_token_id))
    if has_padding:
        # Native compression groups physical columns and explicitly assumes padding never reaches
        # forward (`model.py:1246-1249`).
        raise ValueError(
            "DeepSeek-V4.1 does not support padded inputs. Run each prompt separately (or batch only "
            "equal-length prompts) so compression groups use the native per-token coordinates."
        )


def hc_collapse(hidden_streams: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """Collapse the `hc_mult` parallel residual copies into one sublayer input (`model.py:957-960`).

    `hidden_streams`: `[B, S, hc_mult, D]`, `pre_mix`: `[B, S, hc_mult]` (fp32) -> `[B, S, D]`.
    """
    return torch.sum(pre_mix.unsqueeze(-1) * hidden_streams.float(), dim=2).to(hidden_streams.dtype)


def make_identity_pre_mix(hidden_streams: torch.Tensor, hc_mult: int) -> torch.Tensor:
    """One-hot seed mix consumed by layer 0's attention (`model.py:1159-1164`)."""
    pre_mix = hidden_streams.new_zeros(hidden_streams.shape[0], hidden_streams.shape[1], hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


@dataclass
class DeepseekV41ModelOutputWithPast(MoeModelOutputWithPast):
    """Decoder output plus the concatenated pre-block hidden taps consumed by DSpark.

    Args:
        main_hidden (`torch.Tensor`, *optional*):
            Concatenated hidden-state taps from the configured DSpark target layers.
    """

    main_hidden: torch.Tensor | None = None


@dataclass
class DeepseekV41CausalLMOutputWithPast(MoeCausalLMOutputWithPast):
    """Causal-LM output plus the DSpark backbone taps.

    Args:
        main_hidden (`torch.Tensor`, *optional*):
            Concatenated hidden-state taps from the configured DSpark target layers.
    """

    main_hidden: torch.Tensor | None = None


@dataclass
class DeepseekV41SharedAttentionState:
    """Per-forward replacement for the reference's module-global `SharedAttentionRuntime`
    (`model.py:1166-1181`).

    V4.1 does not give every compressed layer its own compressor: `kv_source_layer_ids` produce the
    compressed KV latents and the indexer keys, `index_source_layer_ids` produce the per-query top-k
    selection, and `candidate_source_layer_id` produces the level-one candidate block mask. Every
    later layer reads whatever its most recent source published. Layers run in order inside one
    `forward`, so a single slot per entry is enough; threading this object down the layer loop keeps
    that hand-off explicit instead of relying on process-global state.
    """

    compressed_kv: torch.Tensor | None = None
    indexer_keys: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


class DeepseekV41CompressedLayer(DynamicSlidingWindowLayer):
    r"""Cache layer for a V4.1 layer that owns a compressed branch.

    On top of the sliding-window K=V branch (`window_size = config.sliding_window`) this holds the
    state the reference keeps in `Attention.compress_kv_cache`, `Indexer.k_cache` and
    `Compressor.kv_state` / `score_state`:

      * `compressed_kv` — every compressed KV latent emitted so far, `[B, T, head_dim]`. One latent per
        completed group of `compress_ratio` source tokens.
      * `indexer_keys` — the matching index keys, `[B, T, index_head_dim]`, derived from the *pre-RoPE*
        latent by the indexer's `k_proj` / `k_norm`.
      * `group_kv` / `group_score` — the tail of a group that is not full yet, carried across forward
        calls in fp32. The reference sizes these `[max_batch, compress_ratio, head_dim]` and seeds the
        scores with `-inf`; buffering only the *filled* slots is equivalent (an unfilled slot has
        softmax weight zero) and additionally makes chunked prefill come out right.

    Only `kv_source_layer_ids` ever write here; consumer layers read the published tensors off
    :class:`DeepseekV41SharedAttentionState`.
    """

    _layer_type = "deepseek_v41_compressed_attention"

    def __init__(self, sliding_window: int, config: "DeepseekV41TextConfig | None" = None, **kwargs):
        super().__init__(sliding_window=sliding_window)
        self.compressed_kv: torch.Tensor | None = None
        self.indexer_keys: torch.Tensor | None = None
        self.group_kv: torch.Tensor | None = None
        self.group_score: torch.Tensor | None = None

    @property
    def compressed_length(self) -> int:
        """Number of compressed latents already emitted, i.e. the absolute index of the next group."""
        return 0 if self.compressed_kv is None else self.compressed_kv.shape[1]

    def store_compression_groups(
        self, kv: torch.Tensor, score: torch.Tensor, compress_ratio: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepend the unfinished group, peel off the longest `compress_ratio`-aligned prefix, and keep
        the new remainder buffered for the next call."""
        if self.group_kv is not None and self.group_kv.shape[1]:
            kv = torch.cat([self.group_kv.to(kv.dtype), kv], dim=1)
            score = torch.cat([self.group_score.to(score.dtype), score], dim=1)
        usable = (kv.shape[1] // compress_ratio) * compress_ratio
        self.group_kv, self.group_score = kv[:, usable:], score[:, usable:]
        return kv[:, :usable], score[:, :usable]

    def update_compressed(self, compressed: torch.Tensor | None) -> torch.Tensor | None:
        """Append freshly emitted latents and return every latent cached so far."""
        if compressed is not None and compressed.shape[1] > 0:
            self.compressed_kv = (
                compressed if self.compressed_kv is None else torch.cat([self.compressed_kv, compressed], dim=1)
            )
        return self.compressed_kv

    def update_indexer_keys(self, indexer_keys: torch.Tensor | None) -> torch.Tensor | None:
        """Append freshly derived index keys and return every index key cached so far."""
        if indexer_keys is not None and indexer_keys.shape[1] > 0:
            self.indexer_keys = (
                indexer_keys if self.indexer_keys is None else torch.cat([self.indexer_keys, indexer_keys], dim=1)
            )
        return self.indexer_keys

    def reset(self) -> None:
        super().reset()
        self.compressed_kv = None
        self.indexer_keys = None
        self.group_kv = None
        self.group_score = None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        for name in ("compressed_kv", "indexer_keys", "group_kv", "group_score"):
            state = getattr(self, name)
            if state is not None:
                setattr(self, name, state.index_select(0, beam_idx.to(state.device)))

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        for name in ("compressed_kv", "indexer_keys", "group_kv", "group_score"):
            state = getattr(self, name)
            if state is not None:
                setattr(self, name, state.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        for name in ("compressed_kv", "indexer_keys", "group_kv", "group_score"):
            state = getattr(self, name)
            if state is not None:
                setattr(self, name, state[indices, ...])

    @property
    def is_croppable(self) -> bool:
        # Rolling back a partial compression group requires retaining every source activation and
        # score. This dense cache intentionally does not make that potentially enormous copy.
        return False

    def crop(self, tokens_to_remove: int) -> None:
        raise RuntimeError(
            "DeepSeek-V4.1 compressed caches cannot be rolled back. Assisted, contrastive, and prompt-lookup "
            "generation are unsupported; use greedy, sampling, or beam generation."
        )


class DeepseekV41DynamicCache(DynamicCache):
    """Dynamic cache with cache-owned Engram token history.

    Keeping normalized token ids on the cache makes beam reorder, batch expansion/selection, reset,
    and sequence ownership follow the same object as attention state. The full normalized history is
    small compared with KV state and allows exact bounded look-back after batch operations.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.engram_token_history: torch.Tensor | None = None

    def append_engram_tokens(self, tokens: torch.Tensor) -> None:
        self.engram_token_history = (
            tokens.detach()
            if self.engram_token_history is None
            else torch.cat([self.engram_token_history.to(tokens.device), tokens.detach()], dim=1)
        )

    def reset(self) -> None:
        super().reset()
        self.engram_token_history = None

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        super().reorder_cache(beam_idx)
        if self.engram_token_history is not None:
            self.engram_token_history = self.engram_token_history.index_select(
                0, beam_idx.to(self.engram_token_history.device)
            )

    def batch_repeat_interleave(self, repeats: int) -> None:
        super().batch_repeat_interleave(repeats)
        if self.engram_token_history is not None:
            self.engram_token_history = self.engram_token_history.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        super().batch_select_indices(indices)
        if self.engram_token_history is not None:
            self.engram_token_history = self.engram_token_history[indices.to(self.engram_token_history.device)]

    def crop(self, tokens_to_remove: int) -> None:
        # The compressed cache layers reject rollback before either attention or Engram state changes.
        super().crop(tokens_to_remove)
        if self.engram_token_history is None or tokens_to_remove == 0:
            return
        if tokens_to_remove > 0:
            self.engram_token_history = self.engram_token_history[:, :tokens_to_remove]
        else:
            self.engram_token_history = self.engram_token_history[:, :tokens_to_remove]


class DeepseekV41MTPDynamicCache(Cache):
    """Caller-owned, bounded sliding-window cache for the separate DSpark draft stages."""

    def __init__(self, config: DeepseekV41TextConfig):
        layers = [
            DynamicSlidingWindowLayer(sliding_window=config.sliding_window)
            for _ in range(config.num_nextn_predict_layers)
        ]
        super().__init__(layers=layers)


class DeepseekV41Compressor(nn.Module):
    r"""Pools `compress_ratio` consecutive tokens into one KV latent with a learned softmax gate
    (`model.py:429-486`).

    Two shapes exist in the released checkpoint:

      * `compress_ratio > 1` (layers 2, 8, 14 — ratio 2): `kv_proj` and `gate_proj` are evaluated in
        fp32, the gate is softmaxed over the `compress_ratio` slots of a group, and the gated sum is
        RMSNormed. The reference stores those two projections as fp32 parameters; this port keeps them
        in the checkpoint's dtype and promotes to fp32 at the GEMM, which is numerically identical for
        a BF16 checkpoint.
      * `compress_ratio == 1` (layer 20): one token per group, so there is nothing to pool. No gate
        weight exists in the checkpoint and the projection stays in the model dtype.

    The latent is returned **before** RoPE on purpose: the indexer derives its index keys from the
    unrotated form, and the attention rotates afterwards (`model.py:739-763`).
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.compress_ratio = config.get_compress_ratio(layer_idx)
        self.head_dim = config.head_dim
        projection_cls = DeepseekV41FP32Linear if self.compress_ratio > 1 else nn.Linear
        self.kv_proj = projection_cls(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if self.compress_ratio > 1:
            self.gate_proj = DeepseekV41FP32Linear(config.hidden_size, self.head_dim, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, cache_layer: DeepseekV41CompressedLayer | None
    ) -> torch.Tensor | None:
        ratio = self.compress_ratio
        if ratio == 1:
            return self.kv_norm(self.kv_proj(hidden_states))

        # Invoke the weight-owning modules so device-map/offload hooks materialize their weights and
        # align this activation before the source-specified FP32 projections.
        kv = self.kv_proj(hidden_states)
        score = self.gate_proj(hidden_states)
        if cache_layer is None:
            # Stateless single-shot mode: compress every complete group and drop the remainder.
            usable = (kv.shape[1] // ratio) * ratio
            kv, score = kv[:, :usable], score[:, :usable]
        else:
            kv, score = cache_layer.store_compression_groups(kv, score, ratio)
        if kv.shape[1] == 0:
            return None

        n_groups = kv.shape[1] // ratio
        kv = kv.unflatten(1, (n_groups, ratio))
        score = score.unflatten(1, (n_groups, ratio))
        pooled = (kv * score.softmax(dim=2)).sum(dim=2)
        return self.kv_norm(pooled.to(hidden_states.dtype))


def select_candidate_blocks(
    index_scores: torch.Tensor, compress_threshold: torch.Tensor, topk_blocks: int, block_size: int
) -> torch.Tensor:
    r"""Level one of V4.1's two-level selection (`model.py:583-610`).

    Score each block of `block_size` consecutive compressed positions by its best position, pin the
    block holding the query's newest reachable position (it is only partly filled and would otherwise
    be outscored by an older full block), and keep the `topk_blocks` best. Positions the query cannot
    reach are already `-inf` in `index_scores`, so a `-inf` block score means "not reachable yet" and
    is dropped from the selection.

    Returns a bool mask shaped like `index_scores`, so the consuming layers just mask.
    """
    width = index_scores.shape[-1]
    scores = F.pad(index_scores, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.shape[-1]

    last = (compress_threshold - 1) // block_size
    block_indices = torch.arange(num_blocks, device=index_scores.device)
    scores = scores.masked_fill(block_indices == last.unsqueeze(-1), torch.inf)

    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class DeepseekV41Indexer(nn.Module):
    r"""Lightning Indexer, V4.1 flavour (`model.py:488-580`).

    Differences from the V4 indexer that matter for weight loading and for the maths:

      * The index keys are **not** produced by a second, indexer-owned compressor. They are a
        `head_dim -> index_head_dim` projection (`k_proj` + `k_norm`) of the shared compressor's
        pre-RoPE latent, so only a layer that also owns the compressor (`owns_k`) can produce them;
        every other index-source layer reads the published keys.
      * There is no learned intra-window position bias (`ape`) and no Hadamard rotation.
      * Selection is two-level when `candidate_source_layer_id >= 0`: the source layer publishes a
        block-level candidate mask, later index-source layers score with their own weights but only
        inside those blocks.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.compress_ratio = config.get_compress_ratio(layer_idx)
        self.owns_k = layer_idx in config.kv_source_layer_ids
        self.is_candidate_source = layer_idx == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_idx
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.scorer = DeepseekV41IndexerScorer(config)
        if self.owns_k:
            self.k_proj = nn.Linear(config.head_dim, self.head_dim, bias=False)
            self.k_norm = DeepseekV41RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def build_index_keys(
        self, latent: torch.Tensor | None, group_cos: torch.Tensor | None, group_sin: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Index keys for the freshly emitted latents, rotated at the same group positions the latents
        themselves will be rotated at. `latent` must still be pre-RoPE here."""
        if latent is None:
            return None
        keys = self.k_norm(self.k_proj(latent))
        return apply_rotary_pos_emb(keys.unsqueeze(1), group_cos, group_sin).squeeze(1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        index_keys: torch.Tensor,
        query_cos: torch.Tensor,
        query_sin: torch.Tensor,
        compress_threshold: torch.Tensor,
        shared_state: DeepseekV41SharedAttentionState,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        q = self.q_b_proj(q_residual).view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_pos_emb(q, query_cos, query_sin).transpose(1, 2)

        index_scores = self.scorer(q, index_keys, hidden_states)  # [B, S, T]
        num_entries = index_scores.shape[-1]
        # A compressed group becomes visible once the query has passed the group's last source token,
        # i.e. group `j` is visible to a query at absolute position `p` iff `j < (p + 1) // ratio`.
        entry_indices = torch.arange(num_entries, device=index_scores.device)
        index_scores = index_scores.masked_fill(
            entry_indices.view(1, 1, -1) >= compress_threshold.unsqueeze(-1), -torch.inf
        )

        if self.is_candidate_source:
            shared_state.candidates = select_candidate_blocks(
                index_scores, compress_threshold, self.candidate_topk_blocks, self.candidate_block_size
            )
        elif self.uses_candidates and shared_state.candidates is not None:
            # Candidate masks are produced by an earlier layer and may live on that layer's device.
            candidates = shared_state.candidates.to(index_scores.device)
            index_scores = index_scores.masked_fill(~candidates, -torch.inf)

        top_k = min(self.index_topk, num_entries)
        top_k_indices = index_scores.topk(top_k, dim=-1, sorted=False).indices.sort(dim=-1).values
        # Picks that still land past the causal horizon (early queries with fewer reachable groups than
        # `top_k`) become a `-1` sentinel that the attention turns into a masked-out slot.
        invalid = top_k_indices >= compress_threshold.unsqueeze(-1)
        return torch.where(invalid, torch.full_like(top_k_indices, -1), top_k_indices)


class DeepseekV41Attention(nn.Module):
    r"""V4.1 latent attention over two KV sources concatenated into one softmax: a sliding window of
    raw K=V, plus — when `compress_ratio > 0` — the `index_topk` compressed positions the indexer
    selected (`model.py:613-806`).

    Differences from :class:`~transformers.models.deepseek_v4.DeepseekV4Attention`:

      * No unweighted RMSNorm on the unfolded query. V4 applies one between `q_b_proj` and RoPE
        (`V4 model.py:499`); V4.1 does not (`model.py:769-771`).
      * The compressor and the indexer are *siblings* under `self_attn`, each gated by its own layer-id
        list, and both are absent on layers that merely consume the shared results.
      * The sliding-window branch and the compressed branch are cached separately, and the compressed
        branch is shared across layers.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.compress_ratio = config.get_compress_ratio(layer_idx)
        # Sliding-only layers use the plain "main" rope (θ = `rope_theta`, no YaRN); layers with a
        # compressed branch use the YaRN-scaled "compress" rope for queries, window KV and compressed
        # latents alike (`model.py:680-698`).
        self.rope_layer_type = "main" if self.compress_ratio == 0 else "compress"
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads  # single KV head, broadcast to all
        self.head_dim = config.head_dim
        self.sliding_window = config.sliding_window
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.scaling = self.head_dim**-0.5

        self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=False)
        self.q_a_norm = DeepseekV41RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.kv_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.kv_norm = DeepseekV41RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_a_proj = DeepseekV41GroupedLinear(
            self.num_heads * self.head_dim // config.o_groups, config.o_groups * config.o_lora_rank, config.o_groups
        )
        self.o_b_proj = nn.Linear(config.o_groups * config.o_lora_rank, config.hidden_size, bias=False)
        self.sinks = nn.Parameter(torch.empty(self.num_heads))

        is_backbone = layer_idx < config.num_hidden_layers
        self.is_kv_source = is_backbone and layer_idx in config.kv_source_layer_ids
        self.is_index_source = is_backbone and layer_idx in config.index_source_layer_ids
        self.compressor = DeepseekV41Compressor(config, layer_idx) if self.is_kv_source else None
        self.indexer = DeepseekV41Indexer(config, layer_idx) if self.is_index_source else None
        # Only a KV source needs to rotate anything at *group* positions (`j * compress_ratio`), which
        # the model-level `position_embeddings` cannot supply.
        self.rotary_emb = DeepseekV41RotaryEmbedding(config) if self.is_kv_source else None

    def _compressed_branch(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_ids: torch.Tensor,
        query_cos: torch.Tensor,
        query_sin: torch.Tensor,
        past_key_values: Cache | None,
        shared_state: DeepseekV41SharedAttentionState,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Compressed KV latents visible to this layer plus the per-query additive bias selecting the
        indexer's top-k among them. Returns `(None, None)` while no group has completed yet."""
        ratio = self.compress_ratio
        cache_layer = past_key_values.layers[self.layer_idx] if past_key_values is not None else None
        compress_threshold = (position_ids + 1) // ratio  # [B, S]

        latent = self.compressor(hidden_states, cache_layer) if self.compressor is not None else None
        if latent is not None and latent.shape[1] == 0:
            latent = None

        group_cos = group_sin = None
        if latent is not None:
            # A latent stands for the first token of its group, so group `j` rotates at position
            # `j * ratio` (`model.py:751-756`).
            first_group = cache_layer.compressed_length if cache_layer is not None else 0
            group_positions = torch.arange(latent.shape[1], device=latent.device) + first_group
            group_positions = (group_positions * ratio).unsqueeze(0).expand(latent.shape[0], -1)
            group_cos, group_sin = self.rotary_emb(latent, position_ids=group_positions, layer_type="compress")

        # The indexer consumes the pre-RoPE latent, so it has to run before the latent is rotated.
        if self.indexer is not None:
            if self.indexer.owns_k:
                new_keys = self.indexer.build_index_keys(latent, group_cos, group_sin)
                if cache_layer is not None:
                    shared_state.indexer_keys = cache_layer.update_indexer_keys(new_keys)
                else:
                    shared_state.indexer_keys = new_keys

        if latent is not None:
            latent = apply_rotary_pos_emb(latent.unsqueeze(1), group_cos, group_sin).squeeze(1)
        if cache_layer is not None:
            if self.compressor is not None:
                shared_state.compressed_kv = cache_layer.update_compressed(latent)
        elif self.compressor is not None:
            shared_state.compressed_kv = latent

        compressed_kv = shared_state.compressed_kv
        if compressed_kv is None or compressed_kv.shape[1] == 0:
            return None, None

        if self.indexer is not None:
            if shared_state.indexer_keys is None:
                raise ValueError(
                    f"Layer {self.layer_idx} runs the Lightning Indexer but no layer has published index keys yet. "
                    "Index keys are derived from the shared compressor latent, so every entry of "
                    "`index_source_layer_ids` must be preceded by (or be) an entry of `kv_source_layer_ids`."
                )
            # Index keys are cache/source-owned. Move the smaller key view to this indexer's device;
            # do not move or duplicate the much larger compressed KV cache.
            indexer_keys = shared_state.indexer_keys.to(hidden_states.device)
            shared_state.topk_indices = self.indexer(
                hidden_states,
                q_residual,
                indexer_keys,
                query_cos,
                query_sin,
                compress_threshold,
                shared_state,
            )
        top_k_indices = shared_state.topk_indices
        if top_k_indices is None:
            raise ValueError(
                f"Layer {self.layer_idx} has a compressed attention branch but no `index_source` layer ran "
                "before it. Check `index_source_layer_ids` in the config."
            )

        # Gather only the selected compressed rows. Expanding before `gather` is a view, so this
        # materializes `[B, S, topk, D]`, not `[B, S, all_cached, D]`.
        batch, seq_len, _ = hidden_states.shape
        num_entries = compressed_kv.shape[1]
        # Gather on the cache owner's device, then transfer only `[B, S, topk, D]` selected rows to
        # the current attention layer. Moving `compressed_kv` itself would copy the full linearly
        # growing context state every time a device-map boundary is crossed.
        gather_indices = top_k_indices.to(compressed_kv.device)
        valid = gather_indices >= 0
        safe_indices = gather_indices.clamp_min(0)
        expanded = compressed_kv[:, None].expand(batch, seq_len, num_entries, compressed_kv.shape[-1])
        selected = expanded.gather(
            2, safe_indices.unsqueeze(-1).expand(batch, seq_len, safe_indices.shape[-1], compressed_kv.shape[-1])
        )
        selected = selected.to(hidden_states.device)
        valid = valid.to(hidden_states.device)
        selected_mask = torch.where(
            valid[:, None],
            torch.zeros((), dtype=hidden_states.dtype, device=hidden_states.device),
            torch.full((), float("-inf"), dtype=hidden_states.dtype, device=hidden_states.device),
        )
        return selected, selected_mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        shared_state: DeepseekV41SharedAttentionState | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings[self.rope_layer_type]

        q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
        q = apply_rotary_pos_emb(q, cos, sin)

        kv = self.kv_norm(self.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
        kv = apply_rotary_pos_emb(kv, cos, sin)
        if past_key_values is not None:  # sliding window, K == V
            kv = past_key_values.update(kv, kv, self.layer_idx)[0]

        selected_kv = selected_mask = None
        if self.compress_ratio > 0:
            selected_kv, selected_mask = self._compressed_branch(
                hidden_states, q_residual, position_ids, cos, sin, past_key_values, shared_state
            )

        if selected_kv is not None and not isinstance(attention_mask, torch.Tensor):
            raise ValueError("DeepSeek-V4.1 sparse attention requires a materialized sliding-window mask.")
        attn_output, attn_weights = deepseek_v41_attention_forward(
            self,
            q,
            kv,
            kv,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            selected_key_value=selected_kv,
            selected_mask=selected_mask,
        )

        # K == V, so the value side carried RoPE on its trailing slice. Undo it at the query position
        # (`model.py:784`) so each KV entry's contribution stays a function of the relative distance.
        attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)

        grouped = attn_output.reshape(*input_shape, self.config.o_groups, -1)
        grouped = self.o_a_proj(grouped).flatten(2)
        return self.o_b_proj(grouped), attn_weights


class DeepseekV41HyperConnection(DeepseekV4HyperConnection):
    r"""mHC mapping, V4.1 scheduling.

    Same learned `(fn, base, scale)` parameters and the same Sinkhorn-Knopp projection as V4, but the
    `pre` coefficients are **returned instead of applied**: in V4.1 a sublayer's `pre` collapses the
    residual streams for the *next* sublayer, not its own (`model.py:968-995`). Attention consumes the
    previous block's FFN `pre`, the FFN consumes this block's attention `pre`, layer 0's attention
    consumes a one-hot seed, and the model's terminal collapse consumes the last block's FFN `pre`.
    Folding this back into V4's self-consistent form would silently change the model.
    """

    def forward(self, hidden_streams: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc = self.hc_mult
        flat = self.input_norm(hidden_streams.flatten(start_dim=2).float())
        pre_w, post_w, comb_w = F.linear(flat, self.fn.float()).split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = self.base.split([hc, hc, hc * hc])
        pre_scale, post_scale, comb_scale = self.scale.unbind(0)

        pre = torch.sigmoid(pre_w * pre_scale + pre_b) + self.hc_eps
        post = 2 * torch.sigmoid(post_w * post_scale + post_b)
        comb_logits = comb_w.view(*comb_w.shape[:-1], hc, hc) * comb_scale + comb_b.view(hc, hc)
        comb = torch.softmax(comb_logits, dim=-1) + self.hc_eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        for _ in range(self.hc_sinkhorn_iters - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + self.hc_eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + self.hc_eps)
        return pre, post, comb


class DeepseekV41EngramEmbedding(nn.Module):
    r"""The n-gram hash table of one engram layer, `[engram_num_embeddings[k], engram_head_dim]`.

    Dense construction remains the default. An explicitly supplied structural row provider replaces
    only the table storage: provider mode registers no table parameter or persistent buffer and has no
    full-weight accessor. The provider must expose ``descriptor``, ``lookup`` and ``close``.
    """

    _is_engram_row_provider_leaf = True

    def __init__(self, num_embeddings: int, embedding_dim: int, row_provider=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self._row_provider = None
        self._external_binding_finalized = False
        if row_provider is None:
            self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
            return
        if isinstance(row_provider, nn.Module):
            raise TypeError("an Engram row provider must not be an nn.Module")
        descriptor = getattr(row_provider, "descriptor", None)
        if descriptor is None or not callable(getattr(row_provider, "lookup", None)):
            raise TypeError("an Engram row provider must expose `descriptor` and `lookup`")
        if not callable(getattr(row_provider, "close", None)):
            raise TypeError("an Engram row provider must expose `close`")
        if (
            getattr(descriptor, "version", None) != 1
            or getattr(descriptor, "dtype", None) != "BF16"
            or tuple(getattr(descriptor, "shape", ())) != (num_embeddings, embedding_dim)
            or getattr(descriptor, "row_stride", None) != embedding_dim * 2
        ):
            raise ValueError("Engram provider descriptor does not match the configured BF16 table")
        self._row_provider = row_provider

    @property
    def is_external(self) -> bool:
        return self._row_provider is not None

    def _apply(self, fn, recurse=True):
        if self.is_external:
            probe = fn(torch.empty(0, dtype=torch.bfloat16))
            if probe.dtype != torch.bfloat16:
                raise ValueError("external Engram tables have fixed BF16 dtype and cannot be cast")
            return self
        return super()._apply(fn, recurse=recurse)

    def forward(self, indices: torch.Tensor, output_device=None) -> torch.Tensor:
        if not self.is_external:
            return F.embedding(indices, self.weight)
        if not self._external_binding_finalized:
            raise RuntimeError("external Engram binding was not finalized by `from_pretrained`")
        output_device = indices.device if output_device is None else torch.device(output_device)
        rows = self._row_provider.lookup(indices, output_device=output_device)
        expected_shape = (*indices.shape, self.embedding_dim)
        if (
            not isinstance(rows, torch.Tensor)
            or rows.shape != expected_shape
            or rows.dtype != torch.bfloat16
            or rows.device != output_device
            or rows.requires_grad
        ):
            raise RuntimeError("Engram row provider returned an incompatible tensor")
        return rows


class DeepseekV41Engram(nn.Module):
    r"""Writes an n-gram memory lookup into the hyper-connection residual stream, gated by how well the
    looked-up key matches that stream (`model.py:328-366`).

    The `(engram_max_ngram_size - 1) * engram_n_heads` hash rows of a position are concatenated and
    projected by `kv_proj` into one key per residual copy plus one shared value. The gate is a
    normalized dot product of stream against key, passed through a signed square root and a sigmoid.
    Positions masked out by `token_mask` (image spans) keep a zero gate and pass through untouched.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int, row_provider=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_hash_index = list(config.engram_layer_ids).index(layer_idx)
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.clamp_value = 1.0e-6
        num_hash_columns = (config.engram_max_ngram_size - 1) * config.engram_n_heads
        self.embed = DeepseekV41EngramEmbedding(
            config.engram_num_embeddings[self.layer_hash_index], config.engram_head_dim, row_provider=row_provider
        )
        self.kv_proj = nn.Linear(
            num_hash_columns * config.engram_head_dim, config.hidden_size * (config.hc_mult + 1), bias=False
        )
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))
        self.k_weight = nn.Parameter(torch.ones(config.hc_mult, config.hidden_size))

    def forward(
        self, hidden_streams: torch.Tensor, hash_ids: torch.Tensor, token_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`hidden_streams`: `[B, S, hc_mult, D]`, `hash_ids`: `[B, S, n_hash_columns]`,
        `token_mask`: `[B, S]` — `False` shuts the gate for that position."""
        kv = self.kv_proj(self.embed(hash_ids, output_device=hidden_streams.device).flatten(-2))
        key, value = kv.split([self.hc_mult * self.hidden_size, self.hidden_size], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.hidden_size))
        weight = self.q_weight.float() * self.k_weight.float()  # only ever used as a product
        streams = hidden_streams.float()
        # Normalized per (token, residual copy) over the hidden dim, NOT jointly over the copies.
        rstd = torch.rsqrt(streams.square().mean(-1) + self.eps) * torch.rsqrt(key.square().mean(-1) + self.eps)
        dot = (streams * weight * key).sum(-1) * rstd * self.hidden_size**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (streams + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden_streams.dtype)


def _next_prime(start: int, seen: set[int]) -> int:
    """Smallest prime strictly above `start` that has not been handed out yet.

    The reference uses `sympy.isprime` (`engram.py:9-14`); `sympy` is not a `transformers` dependency,
    so this uses trial division, which is exact and fast enough for the few dozen ~1.6e7 candidates
    the layout needs.
    """
    candidate = start + 1
    while True:
        if candidate not in seen and candidate > 1:
            is_prime = candidate % 2 != 0 or candidate == 2
            if is_prime:
                divisor = 3
                while divisor * divisor <= candidate:
                    if candidate % divisor == 0:
                        is_prime = False
                        break
                    divisor += 2
            if is_prime:
                return candidate
        candidate += 1


def build_engram_hash_layout(config: DeepseekV41TextConfig) -> tuple[list[list[list[int]]], list[list[int]]]:
    """Bucket primes and bucket offsets of the n-gram hash tables (`engram.py:87-125`, `:142-144`).

    For every engram layer, for every n-gram size `2..engram_max_ngram_size`, for every hash head, take
    the next unused prime above `engram_vocab_size - 1`. The draw is one global never-reused sequence
    in `engram_layer_ids` order, which is what makes each `(n-gram size, head)` bucket range disjoint
    and what pins `engram_num_embeddings` (the per-layer sum of that layer's primes).

    Returns `(primes[layer][ngram][head], offsets[layer][column])` with the columns flattened
    n-gram-major / head-minor — the same order the table rows are laid out in.
    """
    primes: list[list[list[int]]] = []
    seen: set[int] = set()
    for _ in config.engram_layer_ids:
        per_layer = []
        for _ in range(config.engram_max_ngram_size - 1):
            per_ngram, current = [], config.engram_vocab_size - 1
            for _ in range(config.engram_n_heads):
                current = _next_prime(current, seen)
                seen.add(current)
                per_ngram.append(current)
            per_layer.append(per_ngram)
        primes.append(per_layer)

    offsets = []
    for per_layer in primes:
        flat = [p for per_ngram in per_layer for p in per_ngram]
        running, layer_offsets = 0, []
        for size in flat:
            layer_offsets.append(running)
            running += size
        offsets.append(layer_offsets)
    return primes, offsets


def build_engram_hash_multiplier_values(config: DeepseekV41TextConfig) -> list[list[int]]:
    """Python-owned multiplier metadata retained across meta-device buffer materialization."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // max(config.engram_compressed_vocab_size, 1)) // 2)
    rows = []
    for layer_id in config.engram_layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound, size=(config.engram_max_ngram_size,), dtype=np.int64)
        rows.append((values * 2 + 1).tolist())
    return rows


def build_engram_hash_multipliers(config: DeepseekV41TextConfig) -> torch.Tensor:
    """One odd multiplier per `(engram layer, lookback)` (`engram.py:64-84`).

    Drawn from `numpy.random.default_rng(10007 * layer_id)`, so the exact numpy stream is part of the
    contract: a different generator rehashes the whole table.
    """
    values = build_engram_hash_multiplier_values(config)
    if values:
        return torch.tensor(values, dtype=torch.int64)
    return torch.zeros(0, config.engram_max_ngram_size, dtype=torch.int64)


def build_engram_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto the normalized ("compressed") id space the n-grams are hashed over
    (`engram.py:17-60`).

    Tokens that normalize alike collapse together, so `" The"`, `"the"` and `"THE"` hash the same way.
    This is derived from the *tokenizer*, not from the checkpoint, which is why it cannot be rebuilt
    from `config.json` alone — see :meth:`DeepseekV41NgramHasher.set_token_map`.

    Returns `(lookup, compressed_vocab_size)`; the size must match
    `config.engram_compressed_vocab_size` or every hash multiplier is wrong.
    """
    from tokenizers import Regex, normalizers

    # A private-use char, so a token that is exactly one space survives `Strip()` instead of collapsing
    # to the empty string and merging with unrelated tokens.
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # A partial UTF-8 byte token: nothing to normalize, so key it by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized or text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


class DeepseekV41NgramHasher(nn.Module):
    r"""Maps each position to the hash ids of the n-grams ending there (`engram.py:128-184`).

    Token ids go through the compressed token map, then each position is hashed together with the
    `engram_max_ngram_size - 1` tokens before it. Look-back stops at the start of the sequence and at
    any *dead* token (an image span position), so an n-gram never spans one.

    Everything except `token_map` is derived from the config. `token_map` is derived from the
    tokenizer, so it is **not** part of the checkpoint and has to be installed once with
    :meth:`set_token_map` (or the caller has to pass `engram_hash_ids` to the model directly).

    Only `engram_max_ngram_size - 1` past ids are ever needed, so the cross-call state is a
    `[batch, engram_max_ngram_size - 1]` rolling tail rather than the reference's full
    `[max_batch, max_seq_len]` buffer.
    """

    DEAD = -1

    def __init__(self, config: DeepseekV41TextConfig):
        super().__init__()
        self.max_ngram_size = config.engram_max_ngram_size
        self.num_layers = len(config.engram_layer_ids)
        self.pad_token_id = config.engram_pad_token_id
        self.compressed_vocab_size = config.engram_compressed_vocab_size

        primes, offsets = build_engram_hash_layout(config)
        multipliers = build_engram_hash_multiplier_values(config)
        # These small Python values survive `from_pretrained`'s meta-device construction. The loader
        # replaces every nonpersistent buffer with `empty_like`, so `_init_weights` reconstructs the
        # exact int64 tensors from this retained metadata after assigning their final devices.
        self._hash_primes = primes
        self._hash_offsets = offsets
        self._hash_multipliers = multipliers
        self.register_buffer("primes", torch.tensor(primes, dtype=torch.int64), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False)
        self.register_buffer("multipliers", torch.tensor(multipliers, dtype=torch.int64), persistent=False)
        # Derived from the tokenizer, so zero-filled here and marked uninitialized.
        self.register_buffer("token_map", torch.zeros(config.vocab_size, dtype=torch.int64), persistent=False)
        self.is_token_map_initialized = False

    def reset_nonpersistent_buffers(self) -> None:
        """Rebuild config-derived metadata after loading replaces nonpersistent buffers."""
        for name, values in (
            ("primes", self._hash_primes),
            ("offsets", self._hash_offsets),
            ("multipliers", self._hash_multipliers),
        ):
            buffer = getattr(self, name)
            init.copy_(buffer, torch.tensor(values, dtype=torch.int64, device=buffer.device))
        init.zeros_(self.token_map)
        self.is_token_map_initialized = False

    def build_and_set_token_map(self, tokenizer) -> tuple[list[int], int]:
        """Build and install the compressed token map from a tokenizer."""
        token_map, compressed_vocab_size = build_engram_token_map(tokenizer)
        self.set_token_map(token_map, compressed_vocab_size)
        return token_map, compressed_vocab_size

    def set_token_map(self, token_map, compressed_vocab_size: int | None = None) -> None:
        """Install the compressed token map, e.g. from :func:`build_engram_token_map`."""
        if not isinstance(token_map, torch.Tensor):
            token_map = torch.tensor(token_map, dtype=torch.int64)
        if token_map.shape != self.token_map.shape:
            raise ValueError(
                f"Expected a token map of shape {tuple(self.token_map.shape)}, got {tuple(token_map.shape)}."
            )
        if compressed_vocab_size is not None and compressed_vocab_size != self.compressed_vocab_size:
            raise ValueError(
                f"The tokenizer yields {compressed_vocab_size} normalized token keys but the config declares "
                f"`engram_compressed_vocab_size={self.compressed_vocab_size}`. Every engram hash multiplier is "
                "derived from that number, so a mismatch would silently rehash the whole table."
            )
        self.token_map.copy_(token_map.to(self.token_map.device))
        self.is_token_map_initialized = True

    def forward(
        self,
        input_ids: torch.Tensor,
        past_seen_tokens: int,
        token_mask: torch.Tensor | None = None,
        cache: DeepseekV41DynamicCache | None = None,
    ) -> torch.Tensor:
        """Returns the hash ids, shaped `[B, S, n_engram_layers, n_hash_columns]`."""
        if not self.is_token_map_initialized:
            raise ValueError(
                "The engram n-gram hasher has no compressed token map. It is derived from the tokenizer, not from "
                "the checkpoint, so install it once with "
                "`model.set_engram_token_map(*build_engram_token_map(tokenizer))` — or pass precomputed "
                "`engram_hash_ids` to the model."
            )
        batch, seq_len = input_ids.shape
        lookback = self.max_ngram_size - 1
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)

        history = None if cache is None else cache.engram_token_history
        if past_seen_tokens == 0:
            recent = compressed.new_full((batch, lookback), self.DEAD)
        elif history is None:
            raise ValueError(
                "Cached Engram decoding requires `DeepseekV41DynamicCache`; a generic cache has no cache-owned "
                "normalized token history and would produce incorrect cross-step n-grams."
            )
        elif history.shape[0] != batch or history.shape[1] != past_seen_tokens:
            raise ValueError(
                "The Engram token history does not match the attention cache batch/sequence shape. Use the cache's "
                "reorder, repeat, select, and reset methods instead of modifying either state independently."
            )
        else:
            recent = F.pad(
                history[:, -lookback:].to(compressed.device), (max(lookback - history.shape[1], 0), 0), value=self.DEAD
            )
        padded = torch.cat([recent, compressed], dim=1)
        if cache is not None:
            cache.append_engram_tokens(compressed)

        positions = torch.arange(past_seen_tokens, past_seen_tokens + seq_len, device=input_ids.device)
        positions = positions.expand(batch, seq_len)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.max_ngram_size):
            source = padded[:, lookback - shift : lookback - shift + seq_len]
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.token_map[self.pad_token_id], source))
        tokens = torch.stack(tokens, dim=-1)  # [B, S, max_ngram_size]

        # XOR the multiplied ids together one lookback at a time, so the running value after step `i`
        # is the hash of the `(i + 1)`-gram; each lands in its own prime-sized bucket range.
        products = tokens.unsqueeze(2) * self.multipliers  # [B, S, n_engram_layers, max_ngram_size]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class DeepseekV41Experts(nn.Module):
    """Routed experts of one MoE block. `layer_idx` selects the backbone or the DSpark expert count
    (`ModelArgs.get_moe_config`, `model.py:142-150`)."""

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.num_experts, _ = config.get_moe_config(layer_idx)
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.limit = config.swiglu_limit
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.hidden_act]

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        # Native expert nonlinear arithmetic is explicitly fp32 (`model.py:840-851`).
        gate, up = gate_up.float().chunk(2, dim=-1)
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.act_fn(gate) * up

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[expert_idx])
            gate_up = F.linear(hidden_states[token_idx], self.gate_up_proj[expert_idx])
            current = self._apply_gate(gate_up)
            current = current * top_k_weights[token_idx, top_k_pos, None].float()
            # Routing is applied before the source's BF16 boundary into w2. The individual BF16
            # expert result is promoted only for the FP32 MoE accumulation (`model.py:891-904`).
            current = F.linear(current.to(hidden_states.dtype), self.down_proj[expert_idx])
            final.index_add_(0, token_idx, current.float())
        return final


class DeepseekV41ExpertMLP(nn.Module):
    """One routed expert of the `split_linear_v1` layout: three bias-free `nn.Linear` projections.

    `gate_proj`/`up_proj` hold the two halves of the fused `gate_up_proj[e]` rows (gate first, exactly
    the `chunk(2, dim=-1)` split the fused gate applies), `down_proj` holds `down_proj[e]`. Holding no
    forward of its own keeps the routed arithmetic in one place, in `DeepseekV41SplitExperts.forward`.
    """

    def __init__(self, hidden_dim: int, intermediate_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)


class DeepseekV41SplitExperts(nn.Module):
    """Routed experts of one MoE block under `config.experts_layout == "split_linear_v1"`.

    Structurally this is `DeepseekV41Experts` with the two fused 3D `nn.Parameter`s replaced by
    `num_experts` `DeepseekV41ExpertMLP` children registered under their integer index, so the runtime
    state-dict names are `...experts.<E>.{gate_proj,up_proj,down_proj}.weight`. Nothing else changes:
    `layer_idx` still selects the backbone or DSpark expert count through `config.get_moe_config`, the
    routing/`index_add_` FP32 accumulation, the FP32 clamp/SwiGLU and the position of the routing
    weights (before the cast back to the activation dtype and before `down_proj`) are the native ones.
    No fused 3D tensor is ever allocated, so this constructor is usable on the `meta` device.

    This is an inference/definition layout only: it carries no calibration auxiliary-token behaviour.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.num_experts, _ = config.get_moe_config(layer_idx)
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.limit = config.swiglu_limit
        self.act_fn = ACT2FN[config.hidden_act]
        for expert_idx in range(self.num_experts):
            self.add_module(str(expert_idx), DeepseekV41ExpertMLP(self.hidden_dim, self.intermediate_dim))

    def __len__(self) -> int:
        return self.num_experts

    def __getitem__(self, index: int) -> DeepseekV41ExpertMLP:
        return getattr(self, str(index))

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        # Literally the fused gate arithmetic; `limit` and `act_fn` are the only state it reads.
        return DeepseekV41Experts._apply_gate(self, gate_up)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[expert_idx])
            expert = self[int(expert_idx)]
            tokens = hidden_states[token_idx]
            # `cat` then `chunk` reproduces the fused halves exactly: gate rows first, then up rows.
            gate_up = torch.cat((expert.gate_proj(tokens), expert.up_proj(tokens)), dim=-1)
            current = self._apply_gate(gate_up)
            current = current * top_k_weights[token_idx, top_k_pos, None].float()
            # Routing is applied before the source's BF16 boundary into w2. The individual BF16
            # expert result is promoted only for the FP32 MoE accumulation (`model.py:891-904`).
            current = expert.down_proj(current.to(hidden_states.dtype))
            final.index_add_(0, token_idx, current.float())
        return final


class DeepseekV41TopKRouter(nn.Module):
    r"""MoE gate (`model.py:792-828`).

    Three things changed versus V4:

      * the logits are divided by `gate_temp` before the scoring function;
      * image-span tokens select experts with a second correction bias `e_score_correction_bias_vl`
        (training's `noaux_tc_for_vl`), chosen per token by `image_mask`;
      * the top-k renormalization is conditional on `norm_topk_prob and top_k > 1`.

    As in V4, the correction bias steers *selection* only — the routing weights are gathered from the
    unbiased scores — and the renormalization denominator uses a literal `1e-20`, not `rms_norm_eps`.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.num_experts, self.top_k = config.get_moe_config(layer_idx)
        self.hidden_dim = config.hidden_size
        self.score_fn = ACT2FN[config.scoring_func]
        self.gate_temp = config.gate_temp
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts))
        self.e_score_correction_bias_vl = nn.Buffer(torch.zeros(self.num_experts)) if config.vision_enabled else None

    def forward(
        self, hidden_states: torch.Tensor, image_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = hidden_states.reshape(-1, self.hidden_dim)
        logits = F.linear(flat.float(), self.weight.float()) / self.gate_temp
        scores = self.score_fn(logits)
        bias = self.e_score_correction_bias
        if image_mask is not None and self.e_score_correction_bias_vl is not None:
            bias = torch.where(image_mask.reshape(-1, 1), self.e_score_correction_bias_vl, bias)
        indices = torch.topk(scores + bias, self.top_k, dim=-1).indices
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, weights * self.routed_scaling_factor, indices


class DeepseekV41SparseMoeBlock(nn.Module):
    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.gate = DeepseekV41TopKRouter(config, layer_idx)
        # `experts_layout` was validated by the config, i.e. before construction and before any
        # allocation. It selects the expert *container class* only; `layer_idx` keeps backbone and
        # DSpark/MTP stages on their own `get_moe_config` counts in both layouts.
        experts_class = (
            DeepseekV41SplitExperts if config.experts_layout == "split_linear_v1" else DeepseekV41Experts
        )
        self.experts = experts_class(config, layer_idx)
        self.shared_experts = DeepseekV41MLP(config)

    def forward(self, hidden_states: torch.Tensor, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seq_len, hidden_dim = hidden_states.shape
        residual = hidden_states
        flat = hidden_states.view(-1, hidden_dim)
        _, weights, indices = self.gate(hidden_states, image_mask)
        routed = self.experts(flat, indices, weights).view(batch, seq_len, hidden_dim)
        shared = self.shared_experts(residual)
        return (routed + shared).to(hidden_states.dtype)


def _engram_row_providers(config, external_tensor_bindings, runtime_prefix: str):
    if external_tensor_bindings is None:
        return {}
    if not isinstance(external_tensor_bindings, Mapping) or not external_tensor_bindings:
        raise ValueError("external Engram bindings must be a non-empty dict")
    expected = {
        f"{runtime_prefix}.{layer_idx}.engram.embed.weight": (layer_idx, rows)
        for layer_idx, rows in zip(config.engram_layer_ids, config.engram_num_embeddings)
    }
    if set(external_tensor_bindings) != set(expected):
        missing = sorted(set(expected) - set(external_tensor_bindings))
        extra = sorted(set(external_tensor_bindings) - set(expected))
        raise ValueError(f"external Engram runtime-key inventory mismatch; missing={missing}, extra={extra}")
    providers = {}
    for runtime_key, (layer_idx, rows) in expected.items():
        provider = external_tensor_bindings[runtime_key]
        descriptor = getattr(provider, "descriptor", None)
        if (
            descriptor is None
            or getattr(descriptor, "runtime_key", None) != runtime_key
            or getattr(descriptor, "source_key", None) != runtime_key
            or getattr(descriptor, "saved_key", None) != runtime_key
            or tuple(getattr(descriptor, "shape", ())) != (rows, config.engram_head_dim)
        ):
            raise ValueError(f"external Engram descriptor does not match `{runtime_key}`")
        providers[layer_idx] = provider
    return providers


class DeepseekV41DecoderLayer(nn.Module):
    r"""DeepSeek-V4.1 decoder block (`model.py:907-995`).

    The residual is a stack of `hc_mult` parallel streams kept in `[B, S, hc_mult, D]` throughout, and
    each sublayer is wrapped by an mHC mapping. Unlike V4, the collapse weights are **pipelined by one
    sublayer**: `attn_hc` produces the mix the *FFN* will collapse with, `ffn_hc` produces the mix the
    *next block's attention* will collapse with, and the attention here collapses with whatever the
    previous sublayer handed in. `forward` therefore returns `(hidden_states, ffn_pre)`.

    An engram layer's memory write happens in the model loop, before this block runs, exactly as in the
    reference (`model.py:1263-1265`).
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int, engram_row_provider=None):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = DeepseekV41Attention(config, layer_idx)
        self.mlp = DeepseekV41SparseMoeBlock(config, layer_idx)
        self.input_layernorm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn_hc = DeepseekV41HyperConnection(config)
        self.ffn_hc = DeepseekV41HyperConnection(config)
        self.engram = (
            DeepseekV41Engram(config, layer_idx, row_provider=engram_row_provider)
            if layer_idx in config.engram_layer_ids
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # `post` / `comb` come out of the mHC mapping in fp32 (the Sinkhorn projection runs in float);
        # `comb` is consumed transposed, i.e. `out[k] = sum_j comb[j, k] * residual[j]`. Sinkhorn yields
        # a doubly-stochastic but non-symmetric matrix, so the direction matters.
        dtype = hidden_states.dtype
        residual = hidden_states
        attn_pre, attn_post, attn_comb = self.attn_hc(hidden_states)
        collapsed = hc_collapse(hidden_states, pre_mix)
        attn_output, _ = self.self_attn(self.input_layernorm(collapsed), **kwargs)
        hidden_states = (
            attn_post.unsqueeze(-1) * attn_output.float().unsqueeze(-2)
            + torch.matmul(attn_comb.transpose(-1, -2), residual.float())
        ).to(dtype)

        residual = hidden_states
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc(hidden_states)
        collapsed = hc_collapse(hidden_states, attn_pre)
        mlp_output = self.mlp(self.post_attention_layernorm(collapsed), image_mask)
        hidden_states = (
            ffn_post.unsqueeze(-1) * mlp_output.float().unsqueeze(-2)
            + torch.matmul(ffn_comb.transpose(-1, -2), residual.float())
        ).to(dtype)
        return hidden_states, ffn_pre


class DeepseekV41MarkovHead(nn.Module):
    """Bigram correction head of the last DSpark stage (`model.py:1076-1086`)."""

    def __init__(self, vocab_size: int, markov_rank: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, markov_rank)
        self.head = DeepseekV41FP32Linear(markov_rank, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embed = self.embed(token_ids)
        return self.head(embed), embed


class DeepseekV41ConfidenceHead(nn.Module):
    """Per-draft-position confidence score of the last DSpark stage (`model.py:1088-1097`)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = DeepseekV41FP32Linear(input_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        hidden_states = torch.cat([hidden_states, markov_embed], dim=-1)
        return self.proj(hidden_states).squeeze(-1)


def sample_dspark(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Native DSpark sampling rule (Gumbel-max; greedy when temperature is zero)."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits / max(temperature, 1.0e-5), dim=-1, dtype=torch.float32)
    return probs.div(torch.empty_like(probs).exponential_()).argmax(dim=-1)


class DeepseekV41MTPAttention(DeepseekV41Attention):
    """DSpark attention over the local backbone window and complete draft block (`model.py:1021-1075`)."""

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.cache_stage = layer_idx - config.num_hidden_layers
        self.rotary_emb = DeepseekV41RotaryEmbedding(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        main_hidden: torch.Tensor,
        start_pos: int,
        past_key_values: Cache,
    ) -> torch.Tensor:
        batch, main_length, _ = main_hidden.shape
        main_positions = torch.arange(main_length, device=main_hidden.device) + start_pos
        main_positions = main_positions.unsqueeze(0).expand(batch, -1)
        main_cos, main_sin = self.rotary_emb(main_hidden, main_positions, layer_type="main")
        main_kv = self.kv_norm(self.kv_proj(main_hidden)).unsqueeze(1)
        main_kv = apply_rotary_pos_emb(main_kv, main_cos, main_sin)
        cached_main = past_key_values.update(main_kv, main_kv, self.cache_stage)[0]
        cached_main = cached_main[:, :, -self.sliding_window :]

        if start_pos == 0:
            return hidden_states

        block_length = hidden_states.shape[1]
        draft_positions = torch.arange(block_length, device=hidden_states.device) + start_pos + main_length
        draft_positions = draft_positions.unsqueeze(0).expand(batch, -1)
        cos, sin = self.rotary_emb(hidden_states, draft_positions, layer_type="main")
        q_residual = self.q_a_norm(self.q_a_proj(hidden_states))
        q = self.q_b_proj(q_residual).view(batch, block_length, self.num_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_pos_emb(q, cos, sin)
        draft_kv = self.kv_norm(self.kv_proj(hidden_states)).unsqueeze(1)
        draft_kv = apply_rotary_pos_emb(draft_kv, cos, sin)
        kv = torch.cat([cached_main, draft_kv], dim=2)

        attn_output, _ = deepseek_v41_attention_forward(self, q, kv, kv, None)
        attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)
        grouped = attn_output.reshape(batch, block_length, self.config.o_groups, -1)
        return self.o_b_proj(self.o_a_proj(grouped).flatten(2))


class DeepseekV41MTPBlock(nn.Module):
    r"""One DSpark / MTP draft stage, stored under the `mtp.*` checkpoint namespace
    (`model.py:1100-1157`).

    Structurally a decoder block whose attention is sliding-window only and whose MoE uses the
    `dspark_*` expert counts, plus the stage-specific pieces: stage 0 adapts the backbone taps through
    `main_proj` / `main_norm`, and the last stage adds the final norm, the bigram (Markov) correction
    head and the confidence head. `embed` and `head` are tied to the backbone in the reference and are
    deliberately absent from the checkpoint.

    The block exposes the native `forward_embed`, per-stage `forward`, and `forward_head` semantics.
    This is the model-side draft definition only; an optimized accept/rollback scheduling loop is not
    claimed or installed into `GenerationMixin`.
    """

    def __init__(self, config: DeepseekV41TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        stage = layer_idx - config.num_hidden_layers
        self.stage = stage
        self.block_size = config.dspark_block_size
        self.noise_token_id = config.dspark_noise_token_id
        self.temperature = config.dspark_temperature
        self.self_attn = DeepseekV41MTPAttention(config, layer_idx)
        self.mlp = DeepseekV41SparseMoeBlock(config, layer_idx)
        self.input_layernorm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn_hc = DeepseekV41HyperConnection(config)
        self.ffn_hc = DeepseekV41HyperConnection(config)
        if stage == 0:
            self.main_proj = nn.Linear(
                config.hidden_size * len(config.dspark_target_layer_ids), config.hidden_size, bias=False
            )
            self.main_norm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if stage == config.num_nextn_predict_layers - 1:
            self.norm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.markov_head = DeepseekV41MarkovHead(config.vocab_size, config.dspark_markov_rank)
            self.confidence_head = DeepseekV41ConfidenceHead(config.hidden_size + config.dspark_markov_rank)

    def forward(
        self,
        hidden_states: torch.Tensor,
        start_pos: int,
        pre_mix: torch.Tensor,
        main_hidden: torch.Tensor,
        past_key_values: Cache,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if start_pos == 0:
            self.self_attn(hidden_states, main_hidden, start_pos, past_key_values)
            return hidden_states, pre_mix

        dtype = hidden_states.dtype
        residual = hidden_states
        attn_pre, attn_post, attn_comb = self.attn_hc(hidden_states)
        collapsed = hc_collapse(hidden_states, pre_mix)
        attn_output = self.self_attn(self.input_layernorm(collapsed), main_hidden, start_pos, past_key_values)
        hidden_states = (
            attn_post.unsqueeze(-1) * attn_output.float().unsqueeze(-2)
            + torch.matmul(attn_comb.transpose(-1, -2), residual.float())
        ).to(dtype)

        residual = hidden_states
        ffn_pre, ffn_post, ffn_comb = self.ffn_hc(hidden_states)
        collapsed = hc_collapse(hidden_states, attn_pre)
        mlp_output = self.mlp(self.post_attention_layernorm(collapsed), image_mask=None)
        hidden_states = (
            ffn_post.unsqueeze(-1) * mlp_output.float().unsqueeze(-2)
            + torch.matmul(ffn_comb.transpose(-1, -2), residual.float())
        ).to(dtype)
        return hidden_states, ffn_pre

    def forward_embed(
        self, main_hidden: torch.Tensor, input_ids: torch.Tensor, embed_tokens: nn.Embedding
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not hasattr(self, "main_proj"):
            raise ValueError("`forward_embed` is only defined on the first DSpark stage.")
        main_hidden = self.main_norm(self.main_proj(main_hidden))
        input_ids = input_ids.reshape(input_ids.shape[0], -1)[:, -1]
        draft_ids = input_ids.new_full((input_ids.shape[0], self.block_size), self.noise_token_id)
        draft_ids[:, 0] = input_ids
        hidden_states = embed_tokens(draft_ids).unsqueeze(2).repeat(1, 1, self.attn_hc.hc_mult, 1)
        return hidden_states, main_hidden

    def forward_head(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        input_ids: torch.Tensor,
        lm_head: DeepseekV41LMHeadLinear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not hasattr(self, "markov_head"):
            raise ValueError("`forward_head` is only defined on the last DSpark stage.")
        collapsed = hc_collapse(hidden_states, pre_mix)
        logits = deepseek_v41_lm_head(self.norm(collapsed), lm_head)
        input_ids = input_ids.reshape(input_ids.shape[0], -1)[:, -1]
        output_ids = input_ids.new_empty((input_ids.shape[0], self.block_size + 1))
        output_ids[:, 0] = input_ids
        markov_embeds = []
        for index in range(self.block_size):
            logits_bias, markov_embed = self.markov_head(output_ids[:, index])
            logits[:, index] = logits[:, index] + logits_bias.to(device=logits.device, dtype=logits.dtype)
            markov_embeds.append(markov_embed)
            output_ids[:, index + 1] = sample_dspark(logits[:, index], self.temperature)
        markov_embed = torch.stack(markov_embeds, dim=1)
        confidence = self.confidence_head(collapsed, markov_embed)
        return output_ids, logits, confidence


def apply_rotary_pos_emb_vision(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Vision-tower rotary (`vision.py:18-21`).

    Note this is a *different* convention from the text tower's interleaved RoPE: the vision tower
    splits each head in half and rotates the two halves against each other, with `cos` / `sin` sized to
    `head_dim // 2` and laid out as `[height frequencies | width frequencies]`.
    """
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class DeepseekV41VisionRotaryEmbedding(nn.Module):
    """Axial 2D rotary for the ViT (`vision.py:8-15`)."""

    def __init__(self, config: DeepseekV41VisionConfig):
        super().__init__()
        self.rope_dim = config.hidden_size // config.num_attention_heads // 2
        self.rope_theta = config.rope_theta
        self.register_buffer("inv_freq", self._build_inv_freq(), persistent=False)

    def _build_inv_freq(self, device=None) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float32, device=device) / self.rope_dim)
        )

    def reset_inv_freq(self) -> None:
        """Rebuild the FP32 frequency buffer after meta-device pretrained loading."""
        init.copy_(self.inv_freq, self._build_inv_freq(self.inv_freq.device))

    def forward(self, num_patches_h: int, num_patches_w: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(device)
        h_positions = torch.arange(num_patches_h, device=device).unsqueeze(1).expand(num_patches_h, num_patches_w)
        w_positions = torch.arange(num_patches_w, device=device).unsqueeze(0).expand(num_patches_h, num_patches_w)
        freqs = torch.stack([h_positions, w_positions], dim=-1).reshape(-1, 2, 1).float() * inv_freq
        freqs = freqs.flatten(1)
        return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


class DeepseekV41VisionAttention(nn.Module):
    """Full bidirectional attention over the patches of a single image (`vision.py:45-60`). There is no
    mask and no causality: the reference encodes one image per call."""

    def __init__(self, config: DeepseekV41VisionConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.qkv_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        num_patches = hidden_states.shape[0]
        q, k, v = (
            t.view(num_patches, self.num_heads, self.head_dim) for t in self.qkv_proj(hidden_states).chunk(3, dim=-1)
        )
        q = apply_rotary_pos_emb_vision(q, cos, sin)
        k = apply_rotary_pos_emb_vision(k, cos, sin)
        attn_output = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return self.o_proj(attn_output.transpose(0, 1).reshape(num_patches, -1))


class DeepseekV41VisionMLP(nn.Module):
    """SwiGLU MLP with the gate and up projections fused into one weight (`vision.py:63-70`)."""

    def __init__(self, config: DeepseekV41VisionConfig):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


class DeepseekV41VisionLayer(nn.Module):
    def __init__(self, config: DeepseekV41VisionConfig):
        super().__init__()
        self.layernorm_before = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = DeepseekV41VisionAttention(config)
        self.layernorm_after = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = DeepseekV41VisionMLP(config)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(self.layernorm_before(hidden_states), cos, sin)
        return hidden_states + self.mlp(self.layernorm_after(hidden_states))


class DeepseekV41Aligner(nn.Module):
    r"""Folds a `downsample_ratio x downsample_ratio` block of ViT patches into one LLM token
    (`vision.py:109-119`).

    The channel order of the folded block is `(channel, row, column)` — `F.unfold`'s layout. A
    `pixel_unshuffle`-style reshape would produce `(row, column, channel)` and silently mismatch
    `linear_1.weight`.
    """

    def __init__(self, config: DeepseekV41Config):
        super().__init__()
        self.downsample_ratio = config.vision_config.downsample_ratio
        in_dim = config.vision_config.hidden_size * self.downsample_ratio**2
        self.linear_1 = nn.Linear(in_dim, config.text_config.hidden_size, bias=True)
        self.linear_2 = nn.Linear(config.text_config.hidden_size, config.text_config.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, num_patches_h: int, num_patches_w: int) -> torch.Tensor:
        ratio = self.downsample_ratio
        hidden_states = hidden_states.view(num_patches_h, num_patches_w, -1).permute(2, 0, 1)
        hidden_states = F.pad(hidden_states, (0, -num_patches_w % ratio, 0, -num_patches_h % ratio))
        hidden_states = F.unfold(hidden_states.unsqueeze(0), ratio, stride=ratio).squeeze(0).transpose(0, 1)
        return self.linear_2(F.gelu(self.linear_1(hidden_states)))


def _serialize_engram_source_identity(identity):
    return tuple(getattr(identity, field) for field in ("device", "inode", "size", "mtime_ns", "ctime_ns"))


def _serialize_engram_metadata_assets(assets):
    return tuple(
        (asset.relative_path, asset.sha256, _serialize_engram_source_identity(asset.identity)) for asset in assets
    )


@auto_docstring
class DeepseekV41PreTrainedModel(PreTrainedModel):
    config: DeepseekV41Config
    base_model_prefix = "model"
    # Stateful decoder/MTP/vision blocks and each Engram table are atomic placement units. Loading and
    # conversion must stream Engram tensors; no implementation path makes a second full-table copy.
    _no_split_modules = [
        "DeepseekV41DecoderLayer",
        "DeepseekV41MTPBlock",
        "DeepseekV41VisionLayer",
        "DeepseekV41Engram",
    ]
    # V4.1's text tower is eager-only, for the same three reasons as V4 plus one new one:
    #   * FlashAttention 2/3/4 cap the head dim at 256; `head_dim = 512` is structurally incompatible.
    #   * SDPA has no per-head learnable attention sink.
    #   * FlexAttention: the compressed KV entries are concatenated onto the KV axis *inside* the
    #     attention block, after the model-level mask was built, so a `BlockMask`'s `kv_len` no longer
    #     matches and cannot be resized at runtime.
    #   * The compressed branch is a per-query top-k gather, which no stock backend expresses.
    # The vision tower is maskless and bidirectional, so it calls `scaled_dot_product_attention`
    # directly (as the reference does) instead of going through the dispatcher.
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    # The compressor carries a partial-group buffer and the engram hasher carries an n-gram tail across
    # decode steps; neither is rewindable, so static/compiled cache paths and the generation modes that
    # roll the cache back (assisted generation, prompt lookup, contrastive search) are refused early
    # with a clear error instead of failing deep inside the compressor.
    _can_compile_fullgraph = False
    _is_stateful = True
    # These parameters are fp32 in the checkpoint. Norm/projection weights remain BF16; their
    # forward methods explicitly promote only the load-bearing reductions and products.
    _keep_in_fp32_modules_strict = [
        "attn_hc",
        "ffn_hc",
        "sinks",
        "e_score_correction_bias",
        "e_score_correction_bias_vl",
    ]
    _can_record_outputs = {
        "router_logits": OutputRecorder(DeepseekV41TopKRouter, index=0),
        "hidden_states": OutputRecorder(DeepseekV41DecoderLayer, index=0),
        "attentions": OutputRecorder(DeepseekV41Attention, index=1),
    }

    def _external_tensor_inventory(self):
        inventory = []
        for module in self.modules():
            if not isinstance(module, DeepseekV41EngramEmbedding) or not module.is_external:
                continue
            descriptor = module._row_provider.descriptor
            inventory.append(
                (
                    descriptor.runtime_key,
                    descriptor.source_key,
                    descriptor.saved_key,
                    tuple(descriptor.shape),
                    descriptor.dtype,
                    descriptor.shard,
                    descriptor.checkpoint_root,
                    descriptor.version,
                    descriptor.row_stride,
                    descriptor.payload_start,
                    descriptor.payload_bytes,
                    _serialize_engram_source_identity(descriptor.identity),
                    descriptor.header_sha256,
                    descriptor.index_sha256,
                    descriptor.config_sha256,
                    _serialize_engram_metadata_assets(descriptor.assets),
                )
            )
        return tuple(sorted(inventory))

    def _prepare_external_tensor_loading(self, load_config, checkpoint_files):
        inventory = self._external_tensor_inventory()
        bindings = load_config.external_tensor_bindings
        if not inventory or bindings is None or set(bindings) != {item[0] for item in inventory}:
            raise ValueError("constructed external Engram modules do not match the loader bindings")
        providers = {
            module._row_provider.descriptor.runtime_key: module._row_provider
            for module in self.modules()
            if isinstance(module, DeepseekV41EngramEmbedding) and module.is_external
        }
        if len(bindings) != len(providers) or any(
            bindings[runtime_key] is not provider for runtime_key, provider in providers.items()
        ):
            raise ValueError("loader and constructed Engram providers are not identical")
        if load_config.hf_quantizer is not None or load_config.device_mesh is not None:
            raise ValueError("external Engram loading does not support load-time quantization or distributed tensors")
        devices = set((load_config.device_map or {"": "cpu"}).values())
        if any(torch.device(device).type != "cpu" for device in devices):
            raise ValueError("the BF16 Engram row provider currently supports CPU loading only")
        if load_config.dtype != torch.bfloat16:
            raise ValueError("external Engram loading requires BF16 model dtype")
        if not checkpoint_files or any(not file.endswith(".safetensors") for file in checkpoint_files):
            raise ValueError("external Engram loading requires safetensors checkpoint files")

        root = os.path.realpath(os.fspath(load_config.pretrained_model_name_or_path))
        source_keys = {item[1] for item in inventory}
        for item in inventory:
            runtime_key, source_key, saved_key, _, dtype, shard, checkpoint_root = item[:7]
            if runtime_key != source_key or source_key != saved_key or dtype != "BF16":
                raise ValueError("unsupported external Engram source/runtime/saved-key conversion")
            if os.path.realpath(checkpoint_root) != root:
                raise ValueError("external Engram descriptor is bound to a different checkpoint root")
            if os.path.basename(shard) not in {os.path.basename(file) for file in checkpoint_files}:
                raise ValueError(f"external Engram shard is absent for `{source_key}`")
        metadata = load_config.sharded_metadata
        if metadata is not None:
            checkpoint_keys = metadata.get("all_checkpoint_keys")
            weight_map = metadata.get("weight_map")
            if not isinstance(checkpoint_keys, list) or not isinstance(weight_map, dict):
                raise ValueError("external Engram loading requires complete sharded checkpoint metadata")
            missing = source_keys - set(checkpoint_keys)
            if missing:
                raise ValueError(f"external Engram source keys are absent from the index: {sorted(missing)}")
            for item in inventory:
                source_key, shard = item[1], item[5]
                if os.path.basename(weight_map.get(source_key, "")) != os.path.basename(shard):
                    raise ValueError(f"external Engram shard mapping mismatch for `{source_key}`")
        return source_keys

    def _finalize_external_tensor_loading(self, loading_info):
        external_keys = {item[0] for item in self._external_tensor_inventory()}
        if external_keys & (loading_info.missing_keys | loading_info.unexpected_keys):
            raise RuntimeError("external Engram keys leaked into ordinary loader accounting")
        for module in self.modules():
            if isinstance(module, DeepseekV41EngramEmbedding) and module.is_external:
                module._external_binding_finalized = True

    def close_external_tensor_bindings(self):
        providers = []
        for module in self.modules():
            if (
                isinstance(module, DeepseekV41EngramEmbedding)
                and module.is_external
                and all(module._row_provider is not provider for provider in providers)
            ):
                providers.append(module._row_provider)
        for provider in providers:
            provider.close()
        for module in self.modules():
            if isinstance(module, DeepseekV41EngramEmbedding) and module.is_external:
                module._external_binding_finalized = False

    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None:
            dtype = next((arg for arg in args if isinstance(arg, torch.dtype)), None)
        if self._external_tensor_inventory() and dtype is not None and dtype != torch.bfloat16:
            raise ValueError("external Engram models have fixed BF16 table dtype and cannot be cast")
        return super().to(*args, **kwargs)

    def float(self):
        if self._external_tensor_inventory():
            raise ValueError("external Engram models have fixed BF16 table dtype and cannot be cast")
        return super().float()

    def half(self):
        if self._external_tensor_inventory():
            raise ValueError("external Engram models have fixed BF16 table dtype and cannot be cast")
        return super().half()

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        inventory = self._external_tensor_inventory()
        if inventory:
            state._metadata.setdefault("", {})["external_tensor_bindings"] = {
                "version": 2,
                "tensors": inventory,
            }
        return state

    def load_state_dict(self, state_dict, *args, **kwargs):
        expected = self._external_tensor_inventory()
        marker = getattr(state_dict, "_metadata", {}).get("", {}).get("external_tensor_bindings")
        if expected:
            if marker != {"version": 2, "tensors": expected}:
                raise RuntimeError("external Engram state marker is missing or incompatible")
        elif marker is not None:
            raise RuntimeError("cannot load an external Engram state into a dense model")
        return super().load_state_dict(state_dict, *args, **kwargs)

    def save_pretrained(self, *args, **kwargs):
        if self._external_tensor_inventory() and not getattr(self, "_external_tensor_export_active", False):
            raise RuntimeError(
                "generic `save_pretrained` cannot preserve external Engram tensors; use an external-aware exporter"
            )
        return super().save_pretrained(*args, **kwargs)

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        std = getattr(self.config, "initializer_range", None)
        if std is None:
            std = self.config.get_text_config().initializer_range
        if isinstance(module, DeepseekV41TopKRouter):
            init.normal_(module.weight, mean=0.0, std=std)
            init.zeros_(module.e_score_correction_bias)  # buffer
            if module.e_score_correction_bias_vl is not None:
                init.zeros_(module.e_score_correction_bias_vl)  # buffer
        elif isinstance(module, DeepseekV41Experts):
            init.normal_(module.gate_up_proj, mean=0.0, std=std)
            init.normal_(module.down_proj, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41Attention):
            init.zeros_(module.sinks)
        elif isinstance(module, DeepseekV41HyperConnection):
            init.normal_(module.fn, mean=0.0, std=std)
            init.zeros_(module.base)
            init.ones_(module.scale)
        elif isinstance(module, DeepseekV41Engram):
            # The reference initializes both gate weights to ones (`model.py:346-347`).
            init.ones_(module.q_weight)
            init.ones_(module.k_weight)
        elif isinstance(module, DeepseekV41EngramEmbedding) and not module.is_external:
            init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, DeepseekV41NgramHasher):
            module.reset_nonpersistent_buffers()
        elif isinstance(module, DeepseekV41VisionRotaryEmbedding):
            module.reset_inv_freq()
        elif isinstance(module, DeepseekV41Model):
            init.zeros_(module.image_start_embed)
            init.zeros_(module.image_end_embed)
            init.zeros_(module.image_newline_embed)
        elif isinstance(module, DeepseekV41RotaryEmbedding):
            for layer_type in module.layer_types:
                rope_init_fn = module.compute_default_rope_parameters
                if module.rope_type[layer_type] != "default":
                    rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type[layer_type]]
                curr_inv_freq, _ = rope_init_fn(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), curr_inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), curr_inv_freq)


@auto_docstring
class DeepseekV41VisionModel(DeepseekV41PreTrainedModel):
    config: DeepseekV41VisionConfig
    _no_split_modules = ["DeepseekV41VisionLayer"]

    def __init__(self, config: DeepseekV41VisionConfig):
        super().__init__(config)
        self.config = config
        self.patch_embed = nn.Linear(config.num_channels * config.patch_size**2, config.hidden_size, bias=True)
        self.layers = nn.ModuleList([DeepseekV41VisionLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV41VisionRotaryEmbedding(config)
        self.post_init()

    def forward(self, patches: torch.Tensor, num_patches_h: int, num_patches_w: int) -> torch.Tensor:
        """`patches`: `[num_patches_h * num_patches_w, num_channels, patch_size, patch_size]` for one
        image, in row-major order. Returns `[num_patches, hidden_size]`."""
        hidden_states = self.patch_embed(patches.flatten(1))
        # The reference keeps both the positions and rotation coefficients in fp32.
        cos, sin = self.rotary_emb(num_patches_h, num_patches_w, hidden_states.device)
        for layer in self.layers:
            hidden_states = layer(hidden_states, cos, sin)
        return self.norm(hidden_states)


@auto_docstring
class DeepseekV41TextModel(DeepseekV41PreTrainedModel):
    config: DeepseekV41TextConfig
    _can_record_outputs = {
        "router_logits": OutputRecorder(DeepseekV41TopKRouter, index=0),
        "hidden_states": OutputRecorder(DeepseekV41DecoderLayer, index=0),
        "attentions": OutputRecorder(DeepseekV41Attention, index=1),
    }

    def __init__(
        self,
        config: DeepseekV41TextConfig,
        external_tensor_bindings=None,
        _engram_runtime_prefix: str = "model.layers",
    ):
        """Construct the text model.

        Args:
            external_tensor_bindings (`dict[str, object]`, *optional*):
                Exact runtime-key to structural Engram row-provider bindings supplied by ``from_pretrained``.
        """
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        engram_providers = _engram_row_providers(config, external_tensor_bindings, _engram_runtime_prefix)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [
                DeepseekV41DecoderLayer(config, layer_idx, engram_providers.get(layer_idx))
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = DeepseekV41RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV41RotaryEmbedding(config)
        self.ngram_hasher = DeepseekV41NgramHasher(config) if config.engram_layer_ids else None
        # Draft stages are instantiated on the reference's own condition (`model.py:1217-1221`) so the
        # `mtp.*` checkpoint tensors have a home. Set `dspark_block_size = 0` to leave them out.
        self.mtp = nn.ModuleList(
            [
                DeepseekV41MTPBlock(config, config.num_hidden_layers + stage)
                for stage in range(config.num_nextn_predict_layers)
            ]
            if config.dspark_block_size and config.num_nextn_predict_layers
            else []
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        image_mask: torch.BoolTensor | None = None,
        engram_hash_ids: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> DeepseekV41ModelOutputWithPast:
        r"""
        image_mask (`torch.BoolTensor` of shape `(batch_size, sequence_length)`, *optional*):
            `True` for positions inside an image span. Selects the MoE routers' image-only correction
            bias and suppresses the engram memory write on those positions.
        engram_hash_ids (`torch.LongTensor` of shape `(batch_size, sequence_length, num_engram_layers, num_hash_columns)`, *optional*):
            Precomputed n-gram hash rows. When omitted they are derived from `input_ids` with
            :class:`DeepseekV41NgramHasher`, which needs a tokenizer-derived token map installed first.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        validate_deepseek_v41_unpadded_inputs(input_ids, attention_mask, self.config.pad_token_id)
        if use_cache and past_key_values is None:
            past_key_values = DeepseekV41DynamicCache(config=self.config)
        if (
            self.ngram_hasher is not None
            and past_key_values is not None
            and not isinstance(past_key_values, DeepseekV41DynamicCache)
        ):
            raise ValueError(
                "DeepSeek-V4.1 Engram generation requires `DeepseekV41DynamicCache`; other cache classes cannot "
                "carry the normalized token history safely."
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        engram_mask = None if image_mask is None else ~image_mask
        if engram_hash_ids is None and self.ngram_hasher is not None:
            if input_ids is None:
                raise ValueError(
                    "This checkpoint has engram layers, which hash the *token ids* of every position. Pass "
                    "`input_ids`, or precompute `engram_hash_ids` yourself, when calling with `inputs_embeds`."
                )
            engram_hash_ids = self.ngram_hasher(input_ids, past_seen_tokens, engram_mask, past_key_values)

        # `allow_is_causal_skip=False` because compressed layers need a materialized window mask.
        causal_mask = create_sliding_window_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            allow_is_causal_skip=False,
        )

        hidden_states = inputs_embeds.unsqueeze(2).repeat(1, 1, self.config.hc_mult, 1)
        pre_mix = make_identity_pre_mix(hidden_states, self.config.hc_mult)
        position_embeddings = {
            "main": self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type="main"),
            "compress": self.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type="compress"),
        }
        shared_state = DeepseekV41SharedAttentionState()
        main_hiddens = []

        for layer in self.layers:
            if layer.engram is not None:
                hidden_states = layer.engram(
                    hidden_states, engram_hash_ids[:, :, layer.engram.layer_hash_index, :], engram_mask
                )
            if layer.layer_idx in self.config.dspark_target_layer_ids:
                main_hiddens.append(hidden_states.mean(dim=2))
            hidden_states, pre_mix = layer(
                hidden_states,
                pre_mix=pre_mix,
                image_mask=image_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                attention_mask=causal_mask,
                past_key_values=past_key_values,
                shared_state=shared_state,
                **kwargs,
            )

        # Terminal collapse uses the *last* block's FFN mix; V4.1 has no separate head-level mHC
        # mapping and the checkpoint carries no `hc_head_*` tensors (`model.py:1271-1272`).
        hidden_states = self.norm(hc_collapse(hidden_states, pre_mix))
        # Decoder hooks align each layer independently under `device_map`; collect the pre-block taps
        # on the final text-output device before concatenation.
        main_hidden = (
            torch.cat([main_hidden.to(hidden_states.device) for main_hidden in main_hiddens], dim=-1)
            if main_hiddens
            else None
        )
        return DeepseekV41ModelOutputWithPast(
            last_hidden_state=hidden_states, past_key_values=past_key_values, main_hidden=main_hidden
        )

    @torch.inference_mode()
    def forward_spec(
        self,
        input_ids: torch.LongTensor,
        main_hidden: torch.Tensor,
        start_pos: int = 0,
        past_key_values: DeepseekV41MTPDynamicCache | None = None,
        lm_head: DeepseekV41LMHeadLinear | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Run the native DSpark draft definition.

        This mirrors `Transformer.forward_spec`; it does not implement an accept/rollback scheduler.
        Pass the `main_hidden` returned by the ordinary backbone forward and the outer LM head. The
        caller must own a separate :class:`DeepseekV41MTPDynamicCache`: call once with `start_pos=0`
        to seed it, then reuse that same cache for draft calls at its current sequence length.
        """
        if not self.mtp:
            raise ValueError("DSpark is disabled (`dspark_block_size == 0` or no MTP stages).")
        if lm_head is None:
            raise ValueError("`lm_head` is required because DSpark shares the backbone output head.")
        if not isinstance(past_key_values, DeepseekV41MTPDynamicCache):
            raise ValueError(
                "`forward_spec` requires a separate caller-owned `DeepseekV41MTPDynamicCache`; do not pass the "
                "backbone cache. Seed it with a `start_pos=0` call and retain it for subsequent draft calls."
            )
        if len(past_key_values.layers) != len(self.mtp):
            raise ValueError(
                f"The DSpark cache has {len(past_key_values.layers)} stages, but the model has {len(self.mtp)}."
            )
        if start_pos > 0 and main_hidden.shape[1] != 1:
            raise ValueError("DSpark decode accepts exactly one newly accepted backbone token per call.")
        cache_lengths = [layer.get_seq_length() for layer in past_key_values.layers]
        if any(length != start_pos for length in cache_lengths):
            raise ValueError(
                f"`start_pos` ({start_pos}) must match every DSpark cache stage length; got {cache_lengths}."
            )
        hidden_states, projected_main = self.mtp[0].forward_embed(main_hidden, input_ids, self.embed_tokens)
        pre_mix = make_identity_pre_mix(hidden_states, self.config.hc_mult)
        for layer in self.mtp:
            hidden_states, pre_mix = layer(hidden_states, start_pos, pre_mix, projected_main, past_key_values)
        if start_pos == 0:
            return None
        return self.mtp[-1].forward_head(hidden_states, pre_mix, input_ids, lm_head)


@auto_docstring
class DeepseekV41Model(DeepseekV41PreTrainedModel):
    r"""DeepSeek-V4.1 base model: the ViT + aligner image tower, the learned image-span delimiter
    embeddings, and the language backbone."""

    def __init__(self, config: DeepseekV41Config, external_tensor_bindings=None):
        """Construct the multimodal base model.

        Args:
            external_tensor_bindings (`dict[str, object]`, *optional*):
                Exact runtime-key to structural Engram row-provider bindings supplied by ``from_pretrained``.
        """
        super().__init__(config)
        vision_enabled = config.vision_config.num_hidden_layers > 0
        self.vision_tower = DeepseekV41VisionModel(config.vision_config) if vision_enabled else None
        self.aligner = DeepseekV41Aligner(config) if vision_enabled else None
        hidden_size = config.text_config.hidden_size
        self.image_start_embed = nn.Parameter(torch.empty(hidden_size))
        self.image_end_embed = nn.Parameter(torch.empty(hidden_size))
        self.image_newline_embed = nn.Parameter(torch.empty(hidden_size))
        self.language_model = DeepseekV41TextModel(
            config.text_config,
            external_tensor_bindings=external_tensor_bindings,
            _engram_runtime_prefix="model.language_model.layers",
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def set_engram_token_map(self, token_map, compressed_vocab_size: int | None = None) -> None:
        """Install the tokenizer-derived compressed token map on the engram n-gram hasher."""
        if self.language_model.ngram_hasher is None:
            raise ValueError("This configuration has no engram layers, so there is no token map to install.")
        self.language_model.ngram_hasher.set_token_map(token_map, compressed_vocab_size)

    def get_image_features(self, pixel_values: torch.Tensor, image_grid_hw: torch.Tensor) -> list[torch.Tensor]:
        """Encode every image and align it to the language hidden size.

        pixel_values (`torch.Tensor` of shape `(total_patches, num_channels, patch_size, patch_size)`):
            The patches of every image in the batch, concatenated in the order of `image_grid_hw`.
        image_grid_hw (`torch.Tensor` of shape `(num_images, 2)`):
            The `(num_patches_h, num_patches_w)` ViT grid of each image.

        Returns one `[num_image_tokens, hidden_size]` tensor per image. The reference encodes a single
        image per call with full bidirectional attention and no mask (`model.py:1222-1226`), so images
        are looped over rather than packed, to keep them from attending to each other.
        """
        if self.vision_tower is None:
            raise ValueError(
                "This configuration has no vision tower (`vision_config.num_hidden_layers == 0`), so it cannot "
                "encode images."
            )
        features, offset = [], 0
        for num_patches_h, num_patches_w in image_grid_hw.tolist():
            num_patches = num_patches_h * num_patches_w
            patches = pixel_values[offset : offset + num_patches]
            offset += num_patches
            encoded = self.vision_tower(patches, num_patches_h, num_patches_w)
            features.append(self.aligner(encoded, num_patches_h, num_patches_w))
        return features

    def merge_image_embeddings(
        self, inputs_embeds: torch.Tensor, token_types: torch.Tensor, image_features: list[torch.Tensor]
    ) -> torch.Tensor:
        """Overwrite each image span with its tower features and its learned delimiters
        (`model.py:1228-1240`)."""
        dtype = inputs_embeds.dtype
        inputs_embeds = inputs_embeds.clone()
        inputs_embeds[token_types == IMAGE_START_TOKEN_TYPE] = self.image_start_embed.to(dtype)
        inputs_embeds[token_types == IMAGE_END_TOKEN_TYPE] = self.image_end_embed.to(dtype)
        inputs_embeds[token_types == IMAGE_NEW_LINE_TOKEN_TYPE] = self.image_newline_embed.to(dtype)
        image_slots = token_types == IMAGE_TOKEN_TYPE
        num_slots = int(image_slots.sum())
        features = (
            torch.cat(image_features, dim=0)
            if image_features
            else inputs_embeds.new_zeros((0, inputs_embeds.shape[-1]))
        )
        if features.shape[0] != num_slots:
            raise ValueError(
                f"The image towers produced {features.shape[0]} image tokens but `token_types` marks {num_slots} "
                "image slots. Check that the processor and the model agree on the aligner grid."
            )
        inputs_embeds[image_slots] = features.to(dtype)
        return inputs_embeds

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_grid_hw: torch.LongTensor | None = None,
        token_types: torch.LongTensor | None = None,
        engram_hash_ids: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        r"""
        pixel_values (`torch.FloatTensor` of shape `(total_patches, num_channels, patch_size, patch_size)`, *optional*):
            Patches of every image in the batch, concatenated in the order of `image_grid_hw`.
        image_grid_hw (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
            `(num_patches_h, num_patches_w)` ViT grid of each image.
        token_types (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Role of each position: `-1` for text, `0` / `1` / `2` / `3` for an image span's start,
            image, newline and end slots. Every image-span position carries `config.image_token_id` in
            `input_ids`, so this is the only thing that tells the four roles apart.
        engram_hash_ids (`torch.LongTensor`, *optional*):
            Precomputed engram n-gram hash rows; see :class:`DeepseekV41NgramHasher`.
        """
        validate_deepseek_v41_unpadded_inputs(input_ids, attention_mask, self.config.text_config.pad_token_id)
        effective_use_cache = self.config.text_config.use_cache if use_cache is None else use_cache
        if effective_use_cache and past_key_values is None:
            past_key_values = DeepseekV41DynamicCache(config=self.config.text_config)

        if pixel_values is not None:
            if inputs_embeds is not None:
                raise ValueError("`pixel_values` and `inputs_embeds` are mutually exclusive.")
            if token_types is None or image_grid_hw is None:
                raise ValueError(
                    "`pixel_values` needs both `image_grid_hw` (the per-image ViT patch grid) and `token_types` (the "
                    "per-position image-span roles); DeepSeek-V4.1 gives all four span roles the same token id, so "
                    "the placement cannot be recovered from `input_ids` alone."
                )
            inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
            image_features = self.get_image_features(pixel_values, image_grid_hw)
            inputs_embeds = self.merge_image_embeddings(inputs_embeds, token_types, image_features)
            input_ids_for_engram = input_ids
            input_ids = None
        else:
            input_ids_for_engram = input_ids

        image_mask = None if token_types is None else token_types >= 0
        # The engram hashes are over token *ids*, so they have to be built from `input_ids` before the
        # image spans replace the corresponding embeddings.
        if (
            inputs_embeds is not None
            and input_ids_for_engram is not None
            and engram_hash_ids is None
            and self.language_model.ngram_hasher is not None
        ):
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            engram_mask = None if image_mask is None else ~image_mask
            engram_hash_ids = self.language_model.ngram_hasher(
                input_ids_for_engram, past_seen_tokens, engram_mask, past_key_values
            )

        return self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            image_mask=image_mask,
            engram_hash_ids=engram_hash_ids,
            **kwargs,
        )


@auto_docstring
class DeepseekV41ForCausalLM(DeepseekV41PreTrainedModel, GenerationMixin):
    _supported_generation_modes = [
        GenerationMode.GREEDY_SEARCH,
        GenerationMode.SAMPLE,
        GenerationMode.BEAM_SEARCH,
        GenerationMode.BEAM_SAMPLE,
        GenerationMode.CONSTRAINED_BEAM_SEARCH,
        GenerationMode.GROUP_BEAM_SEARCH,
    ]
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config: DeepseekV41Config, external_tensor_bindings=None):
        """Construct the causal language model.

        Args:
            external_tensor_bindings (`dict[str, object]`, *optional*):
                Exact runtime-key to structural Engram row-provider bindings supplied by ``from_pretrained``.
        """
        super().__init__(config)
        self.model = DeepseekV41Model(config, external_tensor_bindings=external_tensor_bindings)
        self.vocab_size = config.text_config.vocab_size
        self.lm_head = DeepseekV41LMHeadLinear(
            config.text_config.hidden_size, config.text_config.vocab_size, bias=False
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def set_engram_token_map(self, token_map, compressed_vocab_size: int | None = None) -> None:
        """Install the tokenizer-derived compressed token map on the engram n-gram hasher."""
        self.model.set_engram_token_map(token_map, compressed_vocab_size)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        image_grid_hw: torch.LongTensor | None = None,
        token_types: torch.LongTensor | None = None,
        engram_hash_ids: torch.LongTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> DeepseekV41CausalLMOutputWithPast:
        """
        Args:
            image_grid_hw (`torch.LongTensor` of shape `(num_images, 2)`, *optional*):
                Vision-patch grid height and width for each supplied image.
            token_types (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Per-position text or image-span role emitted by `DeepseekV41Processor`.
            engram_hash_ids (`torch.LongTensor`, *optional*):
                Precomputed Engram row ids. When omitted, the model hashes `input_ids` using its installed token map.
        """
        outputs: DeepseekV41ModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            image_grid_hw=image_grid_hw,
            token_types=token_types,
            engram_hash_ids=engram_hash_ids,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = deepseek_v41_lm_head(hidden_states[:, slice_indices, :], self.lm_head)

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)

        return DeepseekV41CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            main_hidden=outputs.main_hidden,
        )

    @torch.inference_mode()
    def forward_spec(
        self,
        input_ids: torch.LongTensor,
        main_hidden: torch.Tensor,
        start_pos: int = 0,
        past_key_values: DeepseekV41MTPDynamicCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Run the model-defined DSpark draft stages without claiming a speculative scheduler."""
        return self.model.language_model.forward_spec(
            input_ids, main_hidden, start_pos=start_pos, past_key_values=past_key_values, lm_head=self.lm_head
        )

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        cache_implementation = generation_config.cache_implementation
        if generation_config.use_cache and cache_implementation not in (None, "dynamic"):
            raise ValueError(
                "DeepSeek-V4.1 supports only its dynamic generation cache; offloaded, static, quantized, and "
                "paged caches cannot carry its shared compression and Engram state safely."
            )
        user_defined_cache = model_kwargs.get("past_key_values")
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )
        if generation_config.use_cache is False:
            return
        if user_defined_cache is not None:
            if not isinstance(user_defined_cache, DeepseekV41DynamicCache):
                raise ValueError(
                    "DeepSeek-V4.1 generation requires `DeepseekV41DynamicCache`; other cache classes cannot "
                    "carry compression and Engram state."
                )
            return
        model_kwargs["past_key_values"] = DeepseekV41DynamicCache(config=self.config.text_config)

    def _expand_inputs_for_generation(
        self,
        expand_size: int = 1,
        is_encoder_decoder: bool = False,
        input_ids: torch.LongTensor | None = None,
        **model_kwargs,
    ):
        """Expand packed image patches by whole sample, rather than repeating individual patches."""
        if expand_size == 1 or model_kwargs.get("pixel_values") is None:
            return super()._expand_inputs_for_generation(
                expand_size=expand_size,
                is_encoder_decoder=is_encoder_decoder,
                input_ids=input_ids,
                **model_kwargs,
            )

        pixel_values = model_kwargs.pop("pixel_values")
        image_grid_hw = model_kwargs.pop("image_grid_hw", None)
        token_types = model_kwargs.get("token_types")
        if image_grid_hw is None or token_types is None:
            raise ValueError("Expanding image inputs requires both `image_grid_hw` and `token_types`.")

        image_counts = (token_types == IMAGE_START_TOKEN_TYPE).sum(dim=1).tolist()
        if sum(image_counts) != image_grid_hw.shape[0]:
            raise ValueError("`token_types` image spans do not match the number of `image_grid_hw` rows.")
        grid_samples = image_grid_hw.split(image_counts, dim=0)
        patch_counts = [int((sample[:, 0] * sample[:, 1]).sum()) for sample in grid_samples]
        if sum(patch_counts) != pixel_values.shape[0]:
            raise ValueError("`pixel_values` patch count does not match `image_grid_hw`.")
        patch_samples = pixel_values.split(patch_counts, dim=0)

        def repeat_sample_blocks(samples):
            return torch.cat([sample for sample in samples for _ in range(expand_size)], dim=0)

        input_ids, model_kwargs = super()._expand_inputs_for_generation(
            expand_size=expand_size,
            is_encoder_decoder=is_encoder_decoder,
            input_ids=input_ids,
            **model_kwargs,
        )
        model_kwargs["pixel_values"] = repeat_sample_blocks(patch_samples)
        model_kwargs["image_grid_hw"] = repeat_sample_blocks(grid_samples)
        return input_ids, model_kwargs

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(input_ids, past_key_values=past_key_values, **kwargs)
        token_types = kwargs.get("token_types")
        if token_types is not None:
            # Generation does not grow arbitrary model kwargs, so append text roles locally before slicing
            # the interval selected by the generic generation helper. This also preserves image roles when
            # `use_cache=False` recomputes the complete image-conditioned prefix on every step.
            if token_types.shape[1] < input_ids.shape[1]:
                generated_types = token_types.new_full(
                    (token_types.shape[0], input_ids.shape[1] - token_types.shape[1]), TEXT_TOKEN_TYPE
                )
                token_types = torch.cat([token_types, generated_types], dim=1)
            input_length = model_inputs["input_ids"].shape[1] if model_inputs.get("input_ids") is not None else 0
            model_inputs["token_types"] = token_types[:, input_ids.shape[1] - input_length : input_ids.shape[1]]
        if past_key_values is not None and past_key_values.get_seq_length() > 0:
            # The image spans only exist in the cached prefill chunk. With `use_cache=False`, the generic
            # helper keeps the image tensors so the full conditioned prefix is reconstructed each step.
            model_inputs["pixel_values"] = None
            model_inputs["image_grid_hw"] = None
        return model_inputs


__all__ = [
    "DeepseekV41PreTrainedModel",
    "DeepseekV41DynamicCache",
    "DeepseekV41MTPDynamicCache",
    "DeepseekV41ModelOutputWithPast",
    "DeepseekV41CausalLMOutputWithPast",
    "build_engram_token_map",
    "DeepseekV41VisionModel",
    "DeepseekV41TextModel",
    "DeepseekV41Model",
    "DeepseekV41ForCausalLM",
]
