# DeepSeek-V4.1-Flash mixed checkpoint → Transformers BF16

`convert_deepseek_v41_to_bf16.py` (this directory) converts the released DeepSeek-V4.1-Flash
checkpoint into the parameter names and layouts expected by the current local
Transformers `DeepseekV41ForCausalLM` implementation.

It handles the entire checkpoint:

- ordinary E4M3 FP8 matrices with direct E8M0 32×32 scales;
- packed E2M1 FP4 routed experts with direct E8M0 1×32 scales;
- both row-wise FP8 Engram/n-gram embedding tables;
- MTP/DSpark, attention, compressor/indexer, shared experts, vision, aligner,
  Hyper-Connections, router state, embeddings, and output heads;
- tokenizer-derived Engram normalization metadata in `processor_config.json`.

The result reconstructs the BF16 values represented by the released quantized
checkpoint. It cannot recover pre-quantization training weights.

## Capacity requirement

The released checkpoint expands to:

- **1,526,495,246,152 bytes** of tensor payload;
- **1.526 TB decimal / 1.388 TiB** before filesystem overhead;
- about **196.6 GB per BF16 Engram table**.

The converter streams tensors and does not materialize a full Engram table or a
full stacked expert tensor in RAM. The destination filesystem still needs the
entire output capacity plus a safety margin.

## Inspect before converting

```bash
python -m transformers.models.deepseek_v41.convert_deepseek_v41_to_bf16 \
  --input /path/to/DeepSeek-V4.1-Flash \
  --dry-run \
  --transformers-src "$(python -c 'import transformers, pathlib; print(pathlib.Path(transformers.__file__).parents[1])')"
```

This scans only safetensors headers, rebuilds and verifies the Engram token map,
and compares all planned target names and shapes with a meta-device
`DeepseekV41ForCausalLM`.

## Convert

```bash
python -m transformers.models.deepseek_v41.convert_deepseek_v41_to_bf16 \
  --input /path/to/DeepSeek-V4.1-Flash \
  --output /large-filesystem/DeepSeek-V4.1-Flash-BF16 \
  --transformers-src "$(python -c 'import transformers, pathlib; print(pathlib.Path(transformers.__file__).parents[1])')" \
  --max-shard-size 20GiB \
  --chunk-size 256MiB \
  --resume
```

Notes:

- A tensor is never split across safetensors files, so each Engram table becomes
  one ~196.6 GB shard even when `--max-shard-size` is smaller.
- The converter takes an exclusive destination lock and publishes completed
  files by atomically renaming uniquely owned `.incomplete.*` paths.
- `--resume` first requires an exact `conversion_state.json` match binding the
  source path/files, config/index/tokenizer hashes, converter version, and
  output plan. It then validates existing shard headers, shapes, dtypes, and
  lengths before skipping them. Unexpected safetensors—including a stale
  `model.safetensors` that could override the index—are rejected.
- The disk-space check accounts for all remaining tensor payload plus a 10 GiB
  default margin. `--overwrite` is destructive, mutually exclusive with
  `--resume`, and performs this capacity preflight before deleting old output.
  Do not use `--skip-disk-check` unless storage is managed externally.
- `--chunk-size` is a conservative target for temporary reconstruction tensors,
  not an output shard size. The converter opens at most one source mapping at a
  time and retains only the emitted BF16 chunk while writing it.
- `--fsync` syncs shard/metadata contents and destination directory entries; the
  safetensors index is the final completion artifact published.
- The script preserves the few parameters required to remain FP32 by
  `_keep_in_fp32_modules_strict`; all other parameters are stored as BF16.

## Load with Transformers

```python
import torch
from transformers import AutoProcessor, DeepseekV41ForCausalLM

path = "/large-filesystem/DeepSeek-V4.1-Flash-BF16"
model = DeepseekV41ForCausalLM.from_pretrained(
    path,
    dtype=torch.bfloat16,
    device_map="auto",  # or an explicit distributed map
    low_cpu_mem_usage=True,
)
processor = AutoProcessor.from_pretrained(path)
model.set_engram_token_map(*processor.build_engram_token_map())
```

Installing the processor's token map is required before a text forward that
uses Engram. Alternatively, callers may provide precomputed `engram_hash_ids`.

## Synthetic test

```bash
python -m pytest tests/models/deepseek_v41/test_convert_deepseek_v41_to_bf16.py
```

The test builds a fully covered tiny native-layout checkpoint, converts every
parameter class, checks every output tensor element exactly, loads it through
`from_pretrained`, loads `AutoProcessor`, installs the n-gram map, and runs a
real text forward with Engram enabled.
