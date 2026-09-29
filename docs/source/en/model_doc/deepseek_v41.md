<!--Copyright 2026 The HuggingFace Team. All rights reserved.-->

# DeepSeek-V4.1-Flash

## Overview

DeepSeek-V4.1-Flash is a multimodal sparse mixture-of-experts causal language model. It combines a
ViT image tower and 3x3 patch aligner with a 40-layer language backbone, manifold-constrained
Hyper-Connections (mHC), shared compressed attention, a Lightning Indexer, and tokenizer-derived
Engram n-gram memory. The released checkpoint also contains three DSpark/MTP draft stages.

This implementation is a source-derived definition of the public DeepSeek reference. It was authored
under a **no runtime testing** constraint: it has not been instantiated, loaded with weights, or run.
The generated model file and focused tests were source-reviewed only.

## Supported representation and precision

This definition supports a converted, ordinary dense **BF16** checkpoint and ordinary PyTorch
execution. FP16 loading is not supported. Parameters stored as FP32 by the source checkpoint (mHC
parameters, attention sinks, and router correction biases) remain FP32. RMSNorm, RoPE, compressor
pooling, mHC residual mixing, Engram gating, routed/shared expert nonlinearities and expert accumulation
use the source-specified FP32 intermediate arithmetic and cast back at the corresponding boundaries.
The Lightning Indexer instead preserves the source's BF16 projected-weight, score-product, and
head-reduction boundaries because its rounded values feed discrete candidate/top-k selection. Vision RoPE
coefficients remain FP32.

The ordinary PyTorch attention helper uses a global-max softmax. The native TileLang kernel uses a
64-entry tiled online softmax and rounds each tile's exponentials relative to its running tile maximum
before rescaling the earlier FP32 numerator. Both preserve the same dtype roles, but their BF16 rounding
points are not identical, so small continuous output differences are an accepted implementation
deviation; exact fused-kernel numerical equivalence is not claimed.

The native release is not directly supported. Its FP8 dense matrices and packed FP4 expert matrices,
TileLang kernels, quantization configuration, and `.scale` companion tensors are intentionally not
part of this definition. A checkpoint converter must:

1. dequantize every FP8 matrix to BF16;
2. unpack every pair-packed FP4 expert matrix, dequantize it, and emit full-shape BF16 expert weights;
3. apply the names in the `deepseek_v41` conversion mapping (or emit those final Transformers names);
4. omit `quantization_config` and all `.scale` / `weight_scale_inv` tensors;
5. preserve integer and boolean metadata; and
6. persist the tokenizer-derived Engram token map and compressed-vocabulary size in the processor
   configuration, then install it with
   `model.set_engram_token_map(*processor.build_engram_token_map())`.

The model does not run this very large conversion. Fully materialized BF16 weights are roughly
1.42 TiB: routed experts about 1.01 TiB and the two Engram tables about 367 GiB. Conversion must stream
shards and must never make a second full Engram-table copy.

## Attention, cache, and generation limits

Ordinary cached and uncached causal-LM forward is defined for **unpadded** input. The native compressor
assumes padding never enters the model, so this implementation rejects any padded attention mask before
mutating cache state. Run prompts separately or batch only equal-length prompts. Greedy decoding,
sampling, beam search, beam sampling, constrained beam search, and group beam search are advertised.
Multimodal beam and multi-return expansion repeats complete per-sample image patch groups rather than
individual packed patches. Cache-owned Engram history follows reset, beam reorder, repeat-interleave,
and batch selection. Only `DeepseekV41DynamicCache` is supported for generation. Compressed cache
rollback would require retaining all pre-pooling activations and scores, so cache cropping is rejected;
offloaded, static, quantized, paged, assisted, contrastive, prompt-lookup, and DoLa
paths are rejected before producing output. Gradient checkpointing is intentionally unsupported because
the forward mutates shared compression/index and Engram state.

The ordinary PyTorch sparse path gathers only the selected compressed rows. During single-token decode,
its attention working memory scales as
`O(batch * heads * (sliding_window + index_topk))`, plus persistent compressed KV/index caches that
scale linearly with context. Prefill is different: `DynamicSlidingWindowLayer` returns the complete
prefill chunk, and the implementation materializes sliding-side score and causal-mask tensors of shape
`[batch, heads, query_length, query_length]`. Prefill attention memory is therefore quadratic in the
prompt length even though the compressed branch itself gathers only `index_topk` rows. The indexer also
scores the linearly growing compressed-key cache at each index-source layer. At the one-million-token
configured maximum, prefill, cache, and index scoring are substantial.

The three DSpark stages and their Markov/confidence heads are implemented through `forward_spec` and
the backbone returns `main_hidden` taps for them. This is the model-defined draft computation, not an
optimized speculative accept/rollback scheduler and not a claim of integrated speculative decoding.
DSpark requires a separate caller-owned `DeepseekV41MTPDynamicCache`: seed it with a `start_pos=0`
`forward_spec` call, retain it, then reuse it at the cache's current sequence length. The backbone cache
must not be reused for this purpose. Stage storage is bounded to the sliding window. The MTP experts add
roughly 24 GiB in BF16.

## Images and Engram preprocessing

[`DeepseekV41ImageProcessor`] implements the reference resize plan, grey padding, `[-1, 1]`
normalization, row-major patchification, and aligner-grid span layout. [`DeepseekV41Processor`]
expands each image placeholder into start, image, newline, and end roles. All roles use the same
`image_token_id`; `token_types` distinguishes them and also controls image-specific expert routing
and Engram suppression.

Engram hashing depends on the exact tokenizer vocabulary. Build and install its normalized token map
once:

```python
processor = DeepseekV41Processor.from_pretrained(checkpoint_directory)
model.set_engram_token_map(*processor.build_engram_token_map())
```

The map is derived in-package; no import from the native `inference/` folder is required. The processor
retains a newly built map so `save_pretrained()` can persist it for converted checkpoints.

## DeepseekV41Config

[[autodoc]] DeepseekV41Config

## DeepseekV41TextConfig

[[autodoc]] DeepseekV41TextConfig

## DeepseekV41VisionConfig

[[autodoc]] DeepseekV41VisionConfig

## DeepseekV41ImageProcessor

[[autodoc]] DeepseekV41ImageProcessor

## DeepseekV41Processor

[[autodoc]] DeepseekV41Processor

## DeepseekV41Model

[[autodoc]] DeepseekV41Model

## DeepseekV41ForCausalLM

[[autodoc]] DeepseekV41ForCausalLM
