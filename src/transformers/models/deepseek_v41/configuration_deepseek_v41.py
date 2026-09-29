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
from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...utils import auto_docstring
from ..auto import AutoConfig


# V4.1 only ships two attention schedules. Unlike V4, the per-layer `compress_ratios` entry is a
# *pooling factor* (how many source tokens collapse into one compressed KV latent), not a type tag:
# the released checkpoint uses ratio 2 on layers 2..19 and ratio 1 on layers 20..39, and both run the
# exact same mechanism. So the ratio list is kept as a first-class config field and `layer_types`
# only records "does this layer have a compressed branch at all".
DEEPSEEK_V41_LAYER_TYPES = (
    "sliding_attention",
    "deepseek_v41_compressed_attention",
)

# How the routed experts of a MoE block are *constructed*, decided before any parameter is allocated:
#   * `fused` (default, native): one `gate_up_proj` / `down_proj` 3D `nn.Parameter` per block, exactly
#     the released checkpoint's layout.
#   * `split_linear_v1`: every routed expert is three bias-free `nn.Linear` children
#     (`experts.<E>.{gate_proj,up_proj,down_proj}`) with identical routing / accumulation arithmetic.
# This marker is a LOCAL runtime structural contract for this definition only. It is deliberately NOT
# a serving-format claim: `split_linear_v1` is not advertised as loadable by vLLM or any other runtime,
# and this definition ships no tensor/expert-parallel plan that describes per-expert `nn.Linear`s.
DEEPSEEK_V41_EXPERTS_LAYOUTS = (
    "fused",
    "split_linear_v1",
)


@auto_docstring(checkpoint="deepseek-ai/DeepSeek-V4.1-Flash")
@strict
class DeepseekV41TextConfig(PreTrainedConfig):
    r"""
    scoring_func (`str`):
        Router activation — `sqrtsoftplus`, `softmax`, or `sigmoid`.
    topk_method (`str`):
        Name of the expert-selection rule shipped by the released checkpoint (`noaux_tc`: an additive
        per-expert correction bias steers *selection* only, the routing weights come from the unbiased
        scores). Recorded for checkpoint round-tripping; the modeling code implements this rule
        unconditionally.
    gate_temp (`float`):
        Temperature the router logits are divided by before `scoring_func`. Absent from the released
        `config.json`, so it defaults to the reference value `1.0`
        (`DeepSeek-V4.1-Flash/inference/model.py:67`).
    vision_enabled (`bool`):
        Whether the MoE routers carry the second, image-only correction bias
        (`e_score_correction_bias_vl`). The reference gates this on `vision_n_layers > 0`
        (`model.py:139-141`, `model.py:811`); :class:`DeepseekV41Config` propagates it from the vision
        sub-config.
    rope_theta (`float`):
        RoPE base for the plain sliding-window ("main") rotary.
    compress_rope_theta (`float`):
        RoPE base for the compressed branches, paired with `rope_parameters["compress"]` for YaRN.
    layer_types (`list[str]`):
        Per-layer attention schedule with values from
        `{"sliding_attention", "deepseek_v41_compressed_attention"}`. Derived from `compress_ratios`
        when not given explicitly.
    compress_ratios (`list[int]`):
        Per-layer KV pooling factor, one entry per layer *including* the `num_nextn_predict_layers`
        DSpark/MTP stages appended after the backbone (released checkpoint: 43 = 40 + 3). `0` means the
        layer is sliding-window only, `r >= 1` means it additionally attends over compressed KV latents
        pooled `r`-to-1. `r == 1` skips the pooling gate entirely and is a plain per-token latent
        (`model.py:449-463`).
    kv_source_layer_ids (`list[int]`):
        Layers that own a `compressor` and therefore *produce* the shared compressed KV / index keys.
        Every later layer with a compressed branch reads that same cache until the next source
        overwrites it (`model.py:1166-1181`).
    index_source_layer_ids (`list[int]`):
        Layers that own an `indexer` and therefore produce the shared per-query top-k selection.
    index_n_heads (`int`):
        Number of Lightning-Indexer query heads.
    index_head_dim (`int`):
        Indexer head dim.
    index_topk (`int`):
        Number of compressed entries each query keeps.
    candidate_source_layer_id (`int`):
        Layer publishing the level-one candidate block mask; `-1` disables two-level selection.
        Later index-source layers score only inside those blocks (`model.py:563-568`).
    candidate_topk_blocks (`int`):
        Number of blocks level one keeps per query.
    candidate_block_size (`int`):
        Number of compressed positions per candidate block.
    hc_mult (`int`):
        Manifold-Constrained Hyper-Connection (mHC) expansion factor; the residual stream is carried as
        `hc_mult` parallel copies.
    hc_sinkhorn_iters (`int`):
        Sinkhorn-Knopp iterations used to project the mHC combine matrix onto the doubly-stochastic
        manifold.
    hc_eps (`float`):
        Numerical floor for the Sinkhorn-Knopp normalization.
    swiglu_limit (`float`):
        Clip bound for the experts' gate/up pre-activations.
    experts_layout (`str`):
        Structural layout of the routed experts, one of `DEEPSEEK_V41_EXPERTS_LAYOUTS`. `fused` is the
        native default and is unchanged. `split_linear_v1` opts in to per-expert bias-free
        `nn.Linear` children (`experts.<E>.{gate_proj,up_proj,down_proj}`) for both the backbone and
        the DSpark/MTP stages; the routing, FP32 clamp/SwiGLU and FP32 accumulation are identical.
        Validated here, i.e. before the model is constructed and before any weight is loaded.
    sliding_window (`int`):
        Local window size used by every attention block.
    o_groups (`int`):
        Number of head-groups in the grouped output projection.
    o_lora_rank (`int`):
        Per-group intermediate dim of the grouped output projection.
    engram_layer_ids (`list[int]`):
        Backbone layers that write an n-gram memory lookup into the residual stream.
    engram_num_embeddings (`list[int]`):
        Row count of each engram layer's hash table. Equals the sum of that layer's
        `(engram_max_ngram_size - 1) * engram_n_heads` bucket primes, so it is *not* free.
    engram_max_ngram_size (`int`):
        Longest n-gram hashed; each position contributes `engram_max_ngram_size - 1` n-gram sizes.
    engram_vocab_size (`int`):
        Value each bucket prime search starts from.
    engram_n_heads (`int`):
        Number of hash heads per n-gram size.
    engram_head_dim (`int`):
        Row width of the engram hash table.
    engram_pad_token_id (`int`):
        Token id that fills n-gram slots with no usable history.
    engram_compressed_vocab_size (`int`):
        Size of the normalized ("compressed") tokenizer vocabulary the n-grams are hashed over. Every
        hash multiplier is derived from it, so a mismatch silently rehashes the whole table.
    num_nextn_predict_layers (`int`):
        Number of DSpark / MTP draft stages stored under the `mtp.*` checkpoint namespace.
    dspark_block_size (`int`):
        Draft block length of the DSpark head. `0` disables the draft stages entirely.
    dspark_noise_token_id (`int`):
        Filler token id used for the not-yet-drafted positions of a draft block.
    dspark_target_layer_ids (`list[int]`):
        Backbone layers whose *input* hidden states feed the DSpark head.
    dspark_markov_rank (`int`):
        Rank of the DSpark bigram correction head.
    dspark_temperature (`float`):
        Sampling temperature used by the model-defined DSpark draft head. `0` selects greedy decoding.
    dspark_n_routed_experts (`int`):
        Routed expert count inside a DSpark stage (the backbone value is used when `0`).
    dspark_num_experts_per_tok (`int`):
        Activated expert count inside a DSpark stage (the backbone value is used when `0`).
    partial_rotary_factor (`float`, *optional*):
        Fraction of `head_dim` that gets RoPE. Defaults to `qk_rope_head_dim / head_dim`.
    """

    model_type = "deepseek_v41_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    # `num_local_experts` is the standard MoE attr name (read by TP / experts integrations);
    # `intermediate_size` is what the shared-expert MLP reads for its width — V4.1 only ships
    # `moe_intermediate_size`, so we route the read through.
    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "intermediate_size": "moe_intermediate_size",
    }

    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    # The plain-PyTorch expert implementation has no compatible grouped-GEMM / expert-parallel
    # adapter. Do not advertise V4's optimized expert backends for this dense definition.
    base_model_ep_plan = {}

    vocab_size: int = 129280
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    num_key_value_heads: int = 1
    head_dim: int = 512
    q_lora_rank: int = 1280
    o_groups: int = 8
    o_lora_rank: int = 1024
    default_partial_rotary_factor = 64 / 512  # `qk_rope_head_dim` (64) / `head_dim` (512)

    num_experts_per_tok: int = 6
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    scoring_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    experts_layout: str = "fused"
    vision_enabled: bool = True

    max_position_embeddings: int = 1048576
    rope_theta: float | int = 10000.0
    compress_rope_theta: float | int = 160000.0

    layer_types: list[str] | None = None
    compress_ratios: list[int] | None = None
    sliding_window: int = 128
    kv_source_layer_ids: list[int] | None = None
    index_source_layer_ids: list[int] | None = None
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0

    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1.0e-6

    engram_layer_ids: list[int] | None = None
    engram_num_embeddings: list[int] | None = None
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 0

    num_nextn_predict_layers: int = 3
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: list[int] | None = None
    dspark_markov_rank: int = 256
    dspark_temperature: float = 1.0
    dspark_n_routed_experts: int = 128
    dspark_num_experts_per_tok: int = 3

    output_router_logits: bool = False
    router_aux_loss_coef: float = 0.001
    router_jitter_noise: float = 0.0

    hidden_act: str = "silu"
    initializer_range: float = 0.02
    rms_norm_eps: float = 1.0e-20
    use_cache: bool = True
    pad_token_id: int | None = 2
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    partial_rotary_factor: float | None = None
    attention_bias: bool = False
    mlp_bias: bool = False
    attention_dropout: float = 0.0

    # Like V4, `rope_parameters` is keyed by *rope-type* labels (`main` / `compress`), not by
    # `layer_types`. The base `validate_rope` checks `keys ⊆ layer_types`, so it is overridden below to
    # iterate the rope-type-keyed sub-dicts directly.
    _rope_type_labels = ("main", "compress")

    def validate_rope(self):
        rope_parameters_dict = getattr(self, "rope_parameters", None) or {}
        ignore_keys = self.ignore_keys_at_rope_validation
        # The yarn validator reads `self.rope_parameters[<key>]` directly, so temporarily point
        # `self.rope_parameters` at the rope-type-specific sub-dict for the validation call.
        for rope_type_label in self._rope_type_labels:
            rope_parameters = rope_parameters_dict.get(rope_type_label)
            if not isinstance(rope_parameters, dict):
                continue
            rope_type = rope_parameters.get("rope_type", rope_parameters.get("type", "default"))
            rope_parameters["rope_type"] = rope_type
            validation_fn = getattr(self, f"_validate_{rope_type}_rope_parameters", None)
            if validation_fn is None:
                continue
            self.rope_parameters = rope_parameters
            try:
                validation_fn(rope_parameters, ignore_keys=ignore_keys)
            finally:
                self.rope_parameters = rope_parameters_dict

    def validate_layer_type(self):
        """Narrow the global `ALLOWED_LAYER_TYPES` to the two schedules V4.1 ships."""
        if self.num_hidden_layers is None or self.layer_types is None:
            return
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`num_hidden_layers` ({self.num_hidden_layers}) must equal `len(layer_types)` "
                f"({len(self.layer_types)})."
            )
        bad = [t for t in self.layer_types if t not in DEEPSEEK_V41_LAYER_TYPES]
        if bad:
            raise ValueError(f"`layer_types` entries must be one of {DEEPSEEK_V41_LAYER_TYPES}; got {bad}.")

    def get_moe_config(self, layer_idx: int) -> tuple[int, int]:
        """Routed / activated expert counts for `layer_idx`, mirroring `ModelArgs.get_moe_config`
        (`DeepSeek-V4.1-Flash/inference/model.py:142-150`): backbone layers use the top-level counts,
        the DSpark stages appended after the backbone use the `dspark_*` ones."""
        if layer_idx < self.num_hidden_layers:
            return self.n_routed_experts, self.num_experts_per_tok
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_num_experts_per_tok or self.num_experts_per_tok,
        )

    def get_compress_ratio(self, layer_idx: int) -> int:
        """Per-layer KV pooling factor, `0` for sliding-window-only layers."""
        if self.compress_ratios is None or layer_idx >= len(self.compress_ratios):
            return 0
        return self.compress_ratios[layer_idx]

    def __post_init__(self, **kwargs):
        # Reject an unknown expert layout marker first: the marker decides which module class the MoE
        # blocks instantiate, so it must fail here — before construction and before any allocation —
        # rather than deep inside `__init__` or, worse, silently falling back to the fused layout.
        if self.experts_layout not in DEEPSEEK_V41_EXPERTS_LAYOUTS:
            raise ValueError(
                f"`experts_layout` must be one of {DEEPSEEK_V41_EXPERTS_LAYOUTS}; got {self.experts_layout!r}."
            )

        # The released `config.json` ships `qk_rope_head_dim` explicitly; it is folded into
        # `partial_rotary_factor` below and kept as a runtime attribute (never a dataclass field).
        legacy_qk_rope_head_dim = kwargs.pop("qk_rope_head_dim", None)
        n = self.num_hidden_layers

        # Normalize an explicitly supplied schedule before the base validator sees it. The native
        # `compress_ratios` includes the three DSpark stages, while `layer_types` describes only the
        # backbone cache layers.
        if self.layer_types is not None:
            self.layer_types = list(self.layer_types[:n])
        PreTrainedConfig.__post_init__(self, **kwargs)

        # Checked after the base `__post_init__`, which is what applies any caller-supplied plan.
        # `base_model_ep_plan` is already empty and `base_model_tp_plan` unset for this definition, so
        # nothing advertises distributed expert support; refuse an override rather than let a marked
        # model silently inherit a plan that only describes fused 3D expert parameters.
        if self.experts_layout != "fused" and (self.base_model_tp_plan or self.base_model_ep_plan):
            raise ValueError(
                f"`experts_layout={self.experts_layout!r}` has no tensor/expert-parallel plan; the shipped "
                "plans describe fused 3D expert parameters only. Remove the distributed plan or use "
                "`experts_layout='fused'`."
            )

        if self.compress_ratios is None:
            self.compress_ratios = [0] * (n + max(self.num_nextn_predict_layers, 0))
        self.compress_ratios = list(self.compress_ratios)
        if len(self.compress_ratios) < n:
            raise ValueError(
                f"`compress_ratios` must cover at least `num_hidden_layers` ({n}) entries; got "
                f"{len(self.compress_ratios)}."
            )

        # `layer_types` only records whether a layer has a compressed branch; the pooling factor stays
        # in `compress_ratios` because V4.1 runs two different rates (2 and 1) under one mechanism.
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if ratio == 0 else "deepseek_v41_compressed_attention"
                for ratio in self.compress_ratios
            ]
        # The DSpark tail of `compress_ratios` is not part of the backbone schedule.
        self.layer_types = list(self.layer_types[:n])
        self.validate_layer_type()
        if any(not isinstance(ratio, int) or ratio < 0 for ratio in self.compress_ratios):
            raise ValueError("Every `compress_ratios` entry must be a non-negative integer.")
        if self.num_nextn_predict_layers and len(self.compress_ratios) < n + self.num_nextn_predict_layers:
            raise ValueError("`compress_ratios` must include one entry for every configured DSpark/MTP stage.")

        if self.kv_source_layer_ids is None:
            self.kv_source_layer_ids = []
        if self.index_source_layer_ids is None:
            self.index_source_layer_ids = []
        if self.engram_layer_ids is None:
            self.engram_layer_ids = []
        if self.engram_num_embeddings is None:
            self.engram_num_embeddings = []
        if self.dspark_target_layer_ids is None:
            self.dspark_target_layer_ids = []
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError(
                "`engram_layer_ids` and `engram_num_embeddings` must have the same length; got "
                f"{len(self.engram_layer_ids)} and {len(self.engram_num_embeddings)}."
            )
        invalid_sources = sorted(
            set(self.kv_source_layer_ids + self.index_source_layer_ids + self.engram_layer_ids)
            - set(range(self.num_hidden_layers))
        )
        if invalid_sources:
            raise ValueError(f"Layer-id registries contain out-of-range backbone layers: {invalid_sources}.")
        if not set(self.kv_source_layer_ids).issubset(self.index_source_layer_ids):
            raise ValueError("Every `kv_source_layer_ids` entry must also be an `index_source_layer_ids` entry.")
        zero_ratio_sources = [layer for layer in self.kv_source_layer_ids if self.compress_ratios[layer] == 0]
        if zero_ratio_sources:
            raise ValueError(f"KV source layers must have a positive compression ratio; got {zero_ratio_sources}.")
        if self.candidate_source_layer_id >= 0 and self.candidate_source_layer_id not in self.index_source_layer_ids:
            raise ValueError("`candidate_source_layer_id` must be an index source layer, or -1 to disable candidates.")

        # `partial_rotary_factor` = `qk_rope_head_dim / head_dim` if the legacy key was given.
        if self.partial_rotary_factor is None:
            self.partial_rotary_factor = (
                legacy_qk_rope_head_dim / self.head_dim
                if legacy_qk_rope_head_dim is not None
                else self.default_partial_rotary_factor
            )
        self.qk_rope_head_dim = int(self.head_dim * self.partial_rotary_factor)

        # YaRN applies ONLY to layers that have a compressed branch; pure sliding-window layers use
        # plain RoPE with `theta=rope_theta` and no scaling (`model.py:687-695`). For the compressed
        # rope we force `attention_factor=1.0`: `precompute_freqs_cis` (`model.py:369-390`) never
        # multiplies cos/sin by YaRN's mscale, while `_compute_yarn_parameters` would otherwise derive
        # `0.1·log(factor)+1 ≈ 1.277`.
        rp = self.rope_parameters or {}
        if isinstance(rp.get("main"), dict) and isinstance(rp.get("compress"), dict):
            self.rope_parameters = {"main": rp["main"], "compress": rp["compress"]}
        else:
            yarn = {k: v for k, v in rp.items() if k not in ("main", "compress")}
            main = {
                "rope_type": "default",
                "rope_theta": self.rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
            }
            compress = {
                **yarn,
                "rope_theta": self.compress_rope_theta,
                "partial_rotary_factor": self.partial_rotary_factor,
            }
            compress.setdefault("rope_type", "default")
            if compress["rope_type"] == "yarn":
                compress.setdefault("attention_factor", 1.0)
            self.rope_parameters = {"main": main, "compress": compress}


@auto_docstring(checkpoint="deepseek-ai/DeepSeek-V4.1-Flash")
@strict
class DeepseekV41VisionConfig(PreTrainedConfig):
    r"""
    rope_theta (`float`):
        Rotary-position-embedding base used by the vision tower.
    downsample_ratio (`int`):
        Side length of the square patch block the aligner folds into one LLM token (`3` → 3x3 = 9
        ViT patches per LLM token, `vision.py:109-119`).
    max_image_tokens (`int`):
        Upper bound on the number of LLM tokens one image may expand to, used by the image processor's
        resize solver.
    min_pixels (`int`):
        Lower bound on the resized pixel area.
    max_wh_ratio (`int`, *optional*):
        Optional clamp on the width/height ratio applied before resizing; `None` disables it.
    rms_norm_eps (`float`):
        The vision tower's RMSNorm epsilon. Note this is *not* the text tower's `1e-20`: the reference
        vision RMSNorm keeps its own `1e-6` default (`vision.py:26`).
    """

    model_type = "deepseek_v41_vision"
    base_config_key = "vision_config"

    hidden_size: int = 1024
    intermediate_size: int = 2816
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 14
    rope_theta: float | int = 10000.0
    downsample_ratio: int = 3
    max_image_tokens: int = 1024
    min_pixels: int = 295936
    max_wh_ratio: int | None = None
    rms_norm_eps: float = 1.0e-6
    hidden_act: str = "silu"
    attention_dropout: float = 0.0
    initializer_range: float = 0.02


@auto_docstring(checkpoint="deepseek-ai/DeepSeek-V4.1-Flash")
@strict
class DeepseekV41Config(PreTrainedConfig):
    r"""
    text_config (`DeepseekV41TextConfig` or `dict`, *optional*):
        Configuration of the language backbone.
    vision_config (`DeepseekV41VisionConfig` or `dict`, *optional*):
        Configuration of the ViT + aligner image tower.
    image_token_id (`int`):
        Token id carried by *every* position of an image span. The four span roles (start, image,
        newline, end) share this id and are told apart by the `token_types` model input
        (`DeepSeek-V4.1-Flash/inference/image_processor.py:1-24`).
    """

    model_type = "deepseek_v41"
    sub_configs = {"text_config": AutoConfig, "vision_config": AutoConfig}

    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    image_token_id: int = 129264
    pad_token_id: int | None = 2
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if isinstance(self.vision_config, dict):
            self.vision_config.pop("model_type", None)
            self.vision_config = DeepseekV41VisionConfig(**self.vision_config)
        elif self.vision_config is None:
            self.vision_config = DeepseekV41VisionConfig()

        if isinstance(self.text_config, dict):
            self.text_config.pop("model_type", None)
            self.text_config = DeepseekV41TextConfig(**self.text_config)
        elif self.text_config is None:
            self.text_config = DeepseekV41TextConfig()

        # `vision_enabled` gates the MoE routers' image-only correction bias, mirroring
        # `ModelArgs.vision_enabled` (`model.py:139-141`) which is `vision_n_layers > 0`.
        self.text_config.vision_enabled = self.vision_config.num_hidden_layers > 0

        if not self.tie_word_embeddings and self.text_config.tie_word_embeddings:
            self.tie_word_embeddings = self.text_config.tie_word_embeddings

        super().__post_init__(**kwargs)


__all__ = ["DeepseekV41Config", "DeepseekV41TextConfig", "DeepseekV41VisionConfig"]
