#!/usr/bin/env python3
"""Convert DeepSeek-V4.1-Flash's mixed FP8/packed-FP4 checkpoint to HF BF16.

The released checkpoint uses three weight representations:

* E4M3 weights with direct E8M0 scales. Ordinary matrices use 32x32
  blocks; Engram embedding tables use 1x32 blocks.
* Routed-expert matrices packed as two E2M1 FP4 values per int8 byte,
  low nibble first, with one E8M0 scale per 1x32 logical block.
* Unquantized BF16/FP32 tensors.

The current Transformers DeepSeek-V4.1 implementation stores routed experts
as two stacked parameters rather than one module per expert. This converter
therefore both dequantizes and changes the checkpoint layout:

    gate_up_proj[e] = cat([w1[e], w3[e]], dim=0)
    down_proj[e] = w2[e]

Every output shard is written as a safetensors file through a streaming writer.
In particular, neither a complete Engram table nor a complete stacked expert
parameter is materialized in RAM.

The full released conversion needs roughly 1.53 TB of output space. Run
--dry-run first. Interrupted conversions can be continued with --resume.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import time
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import BinaryIO, Literal

import torch
from safetensors import safe_open


INDEX_NAME = "model.safetensors.index.json"
SINGLE_WEIGHTS_NAME = "model.safetensors"
STATE_NAME = "conversion_state.json"
LOCK_NAME = ".conversion.lock"
CONVERTER_VERSION = 1
BF16 = "BF16"
F32 = "F32"

SAFETENSORS_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    BF16: 2,
    "I32": 4,
    "U32": 4,
    F32: 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

FP4_TABLE = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)

EXPERT_RE = re.compile(
    r"^(?P<kind>layers|mtp)\.(?P<block>\d+)\.ffn\.experts\."
    r"(?P<expert>\d+)\.w(?P<projection>[123])\.weight$"
)
BLOCK_RE = re.compile(r"^(?P<kind>layers|mtp)\.(?P<block>\d+)\.(?P<suffix>.+)$")
VISION_BLOCK_RE = re.compile(r"^vision\.blocks\.(?P<block>\d+)\.(?P<suffix>.+)$")


@dataclasses.dataclass(frozen=True)
class TensorInfo:
    name: str
    shard: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


OutputKind = Literal["direct", "fp8", "expert_gate_up", "expert_down"]


@dataclasses.dataclass(frozen=True)
class OutputTensor:
    name: str
    shape: tuple[int, ...]
    dtype: str
    kind: OutputKind
    sources: tuple[str, ...]

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * SAFETENSORS_DTYPE_BYTES[self.dtype]


@dataclasses.dataclass(frozen=True)
class OutputShard:
    filename: str
    tensors: tuple[OutputTensor, ...]

    @property
    def nbytes(self) -> int:
        return sum(tensor.nbytes for tensor in self.tensors)


class ConversionError(RuntimeError):
    """A checkpoint invariant required for lossless dequantization was violated."""


class SourceCatalog:
    """Header-only catalog of a sharded or single-file safetensors checkpoint."""

    def __init__(self, root: Path):
        self.root = root
        self.weight_map = self._load_weight_map()
        self.tensors = self._scan_headers()

    def _load_weight_map(self) -> dict[str, str]:
        index_path = self.root / INDEX_NAME
        single_path = self.root / SINGLE_WEIGHTS_NAME
        if index_path.exists():
            with index_path.open(encoding="utf-8") as handle:
                index = json.load(handle)
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ConversionError(f"{index_path} has no non-empty weight_map")
            return {str(name): str(shard) for name, shard in weight_map.items()}
        if single_path.exists():
            with safe_open(single_path, framework="pt", device="cpu") as handle:
                return dict.fromkeys(handle.keys(), single_path.name)
        raise ConversionError(f"No {INDEX_NAME} or {SINGLE_WEIGHTS_NAME} found under {self.root}")

    def _scan_headers(self) -> dict[str, TensorInfo]:
        by_shard: dict[str, list[str]] = {}
        for name, shard in self.weight_map.items():
            by_shard.setdefault(shard, []).append(name)

        tensors: dict[str, TensorInfo] = {}
        for shard, indexed_names in sorted(by_shard.items()):
            path = self.root / shard
            if not path.is_file():
                raise ConversionError(f"Indexed shard does not exist: {path}")
            with safe_open(path, framework="pt", device="cpu") as handle:
                actual_names = set(handle.keys())
                expected_names = set(indexed_names)
                missing = sorted(expected_names - actual_names)
                if missing:
                    raise ConversionError(f"{shard} is missing indexed tensors: {missing[:8]}")
                for name in indexed_names:
                    tensor_slice = handle.get_slice(name)
                    tensors[name] = TensorInfo(
                        name=name,
                        shard=shard,
                        shape=tuple(tensor_slice.get_shape()),
                        dtype=tensor_slice.get_dtype(),
                    )
        return tensors

    def require(self, name: str) -> TensorInfo:
        try:
            return self.tensors[name]
        except KeyError as error:
            raise ConversionError(f"Required source tensor is absent: {name}") from error


class SourceReader:
    """Lazily opens at most one source shard and returns bounded first-dimension slices."""

    def __init__(self, catalog: SourceCatalog):
        self.catalog = catalog
        self._stack = contextlib.ExitStack()
        self._current_shard: str | None = None
        self._current_handle = None

    def __enter__(self) -> SourceReader:
        return self

    def __exit__(self, *exc_info) -> None:
        self._stack.close()

    def _handle(self, name: str):
        info = self.catalog.require(name)
        if info.shard != self._current_shard:
            self._stack.close()
            self._stack = contextlib.ExitStack()
            path = self.catalog.root / info.shard
            self._current_handle = self._stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            self._current_shard = info.shard
        return self._current_handle

    def read(self, name: str) -> torch.Tensor:
        return self._handle(name).get_tensor(name)

    def rows(self, name: str, start: int, stop: int) -> torch.Tensor:
        info = self.catalog.require(name)
        if not info.shape:
            if start != 0 or stop != 1:
                raise ConversionError(f"Invalid scalar slice for {name}: [{start}:{stop}]")
            return self.read(name).reshape(1)
        return self._handle(name).get_slice(name)[start:stop]


STRICT_FP32_FRAGMENTS = (
    ".attn_hc.",
    ".ffn_hc.",
    ".self_attn.sinks",
    ".mlp.gate.e_score_correction_bias",
)


def target_dtype(target_name: str) -> str:
    """Match DeepseekV41PreTrainedModel._keep_in_fp32_modules_strict."""
    if any(fragment in target_name for fragment in STRICT_FP32_FRAGMENTS):
        return F32
    return BF16


def map_native_name(name: str) -> str:
    """Map one non-scale, non-routed-expert native key to the HF model key."""
    exact = {
        "embed.weight": "model.language_model.embed_tokens.weight",
        "norm.weight": "model.language_model.norm.weight",
        "head.weight": "lm_head.weight",
        "image_start": "model.image_start_embed",
        "image_end": "model.image_end_embed",
        "image_newline": "model.image_newline_embed",
        "aligner.w1.weight": "model.aligner.linear_1.weight",
        "aligner.w1.bias": "model.aligner.linear_1.bias",
        "aligner.w2.weight": "model.aligner.linear_2.weight",
        "aligner.w2.bias": "model.aligner.linear_2.bias",
        "vision.patch_embed.proj.weight": "model.vision_tower.patch_embed.weight",
        "vision.patch_embed.proj.bias": "model.vision_tower.patch_embed.bias",
        "vision.norm.weight": "model.vision_tower.norm.weight",
    }
    if name in exact:
        return exact[name]

    vision_match = VISION_BLOCK_RE.match(name)
    if vision_match:
        block = vision_match.group("block")
        suffix = vision_match.group("suffix")
        vision_suffixes = {
            "norm1.weight": "layernorm_before.weight",
            "norm2.weight": "layernorm_after.weight",
            "attn.wqkv.weight": "attention.qkv_proj.weight",
            "attn.wqkv.bias": "attention.qkv_proj.bias",
            "attn.wo.weight": "attention.o_proj.weight",
            "attn.wo.bias": "attention.o_proj.bias",
            "mlp.w1.weight": "mlp.gate_up_proj.weight",
            "mlp.w2.weight": "mlp.down_proj.weight",
        }
        if suffix not in vision_suffixes:
            raise ConversionError(f"Unknown native vision tensor: {name}")
        return f"model.vision_tower.layers.{block}.{vision_suffixes[suffix]}"

    block_match = BLOCK_RE.match(name)
    if not block_match:
        raise ConversionError(f"Unknown native tensor: {name}")
    kind = block_match.group("kind")
    block = block_match.group("block")
    suffix = block_match.group("suffix")
    target_block = f"model.language_model.{kind}.{block}"

    suffixes = {
        "attn.attn_sink": "self_attn.sinks",
        "attn.q_norm.weight": "self_attn.q_a_norm.weight",
        "attn.kv_norm.weight": "self_attn.kv_norm.weight",
        "attn.wq_a.weight": "self_attn.q_a_proj.weight",
        "attn.wq_b.weight": "self_attn.q_b_proj.weight",
        "attn.wkv.weight": "self_attn.kv_proj.weight",
        "attn.wo_a.weight": "self_attn.o_a_proj.weight",
        "attn.wo_b.weight": "self_attn.o_b_proj.weight",
        "attn.compressor.wkv.weight": "self_attn.compressor.kv_proj.weight",
        "attn.compressor.norm.weight": "self_attn.compressor.kv_norm.weight",
        "attn.compressor.wgate.weight": "self_attn.compressor.gate_proj.weight",
        "attn.indexer.wq_b.weight": "self_attn.indexer.q_b_proj.weight",
        "attn.indexer.weights_proj.weight": "self_attn.indexer.scorer.weights_proj.weight",
        "attn.indexer.wk.weight": "self_attn.indexer.k_proj.weight",
        "attn.indexer.k_norm.weight": "self_attn.indexer.k_norm.weight",
        "ffn.gate.weight": "mlp.gate.weight",
        "ffn.gate.bias": "mlp.gate.e_score_correction_bias",
        "ffn.gate.bias_vl": "mlp.gate.e_score_correction_bias_vl",
        "ffn.shared_experts.w1.weight": "mlp.shared_experts.gate_proj.weight",
        "ffn.shared_experts.w2.weight": "mlp.shared_experts.down_proj.weight",
        "ffn.shared_experts.w3.weight": "mlp.shared_experts.up_proj.weight",
        "attn_norm.weight": "input_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "hc_attn_fn": "attn_hc.fn",
        "hc_attn_base": "attn_hc.base",
        "hc_attn_scale": "attn_hc.scale",
        "hc_ffn_fn": "ffn_hc.fn",
        "hc_ffn_base": "ffn_hc.base",
        "hc_ffn_scale": "ffn_hc.scale",
        "engram.embed.weight": "engram.embed.weight",
        "engram.q_weight": "engram.q_weight",
        "engram.k_weight": "engram.k_weight",
        "engram.wkv.weight": "engram.kv_proj.weight",
        "main_proj.weight": "main_proj.weight",
        "main_norm.weight": "main_norm.weight",
        "norm.weight": "norm.weight",
        "markov_head.embed.weight": "markov_head.embed.weight",
        "markov_head.head.weight": "markov_head.head.weight",
        "confidence_head.proj.weight": "confidence_head.proj.weight",
    }
    if suffix not in suffixes:
        raise ConversionError(f"Unknown native {kind} tensor: {name}")
    return f"{target_block}.{suffixes[suffix]}"


def _expected_scale_name(weight_name: str) -> str:
    if not weight_name.endswith(".weight"):
        raise ConversionError(f"Quantized key is not a .weight tensor: {weight_name}")
    return weight_name[: -len(".weight")] + ".scale"


def _validate_fp8_pair(weight: TensorInfo, scale: TensorInfo) -> None:
    if weight.dtype != "F8_E4M3":
        raise ConversionError(f"{weight.name} must be F8_E4M3, got {weight.dtype}")
    if scale.dtype != "F8_E8M0":
        raise ConversionError(f"{scale.name} must be F8_E8M0, got {scale.dtype}")
    if len(weight.shape) != 2 or len(scale.shape) != 2:
        raise ConversionError(f"FP8 pair must be rank 2: {weight.name} {weight.shape}, {scale.name} {scale.shape}")
    rows, columns = weight.shape
    scale_rows, scale_columns = scale.shape
    valid_rows = scale_rows == rows or scale_rows == math.ceil(rows / 32)
    valid_columns = scale_columns == math.ceil(columns / 32)
    if not valid_rows or not valid_columns:
        raise ConversionError(
            f"Unsupported FP8 scale geometry for {weight.name}: weight={weight.shape}, scale={scale.shape}; "
            "expected 1x32 (Engram) or 32x32 blocks"
        )


def _validate_fp4_pair(weight: TensorInfo, scale: TensorInfo) -> tuple[int, int]:
    if weight.dtype not in {"I8", "U8"}:
        raise ConversionError(f"{weight.name} must contain packed I8/U8 E2M1 values, got {weight.dtype}")
    if scale.dtype != "F8_E8M0":
        raise ConversionError(f"{scale.name} must be F8_E8M0, got {scale.dtype}")
    if len(weight.shape) != 2 or len(scale.shape) != 2:
        raise ConversionError(f"FP4 pair must be rank 2: {weight.name} {weight.shape}, {scale.name} {scale.shape}")
    rows, packed_columns = weight.shape
    logical_columns = packed_columns * 2
    expected_scale_shape = (rows, math.ceil(logical_columns / 32))
    if scale.shape != expected_scale_shape:
        raise ConversionError(
            f"Unsupported FP4 scale geometry for {weight.name}: logical weight={(rows, logical_columns)}, "
            f"scale={scale.shape}, expected={expected_scale_shape}"
        )
    return rows, logical_columns


def build_plan(catalog: SourceCatalog, config: dict) -> list[OutputTensor]:
    """Build and validate a complete source-to-target conversion plan."""
    quantization = config.get("quantization_config")
    if not isinstance(quantization, dict):
        raise ConversionError("config.json has no quantization_config")
    expected_quantization = {
        "quant_method": "fp8",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    mismatches = {
        key: (quantization.get(key), value)
        for key, value in expected_quantization.items()
        if quantization.get(key) != value
    }
    if mismatches:
        raise ConversionError(f"Unsupported quantization_config values: {mismatches}")

    source_names = set(catalog.tensors)
    consumed: set[str] = set()
    outputs: list[OutputTensor] = []

    expert_blocks: dict[tuple[str, int], set[int]] = {}
    for name in source_names:
        match = EXPERT_RE.match(name)
        if match:
            key = (match.group("kind"), int(match.group("block")))
            expert_blocks.setdefault(key, set()).add(int(match.group("expert")))

    for (kind, block), expert_ids_set in sorted(expert_blocks.items()):
        expert_ids = sorted(expert_ids_set)
        if expert_ids != list(range(len(expert_ids))):
            raise ConversionError(f"{kind}.{block} expert ids are not contiguous from zero: {expert_ids[:8]}...")

        projection_sources: dict[int, list[str]] = {1: [], 2: [], 3: []}
        logical_shapes: dict[int, tuple[int, int]] = {}
        for projection in (1, 2, 3):
            for expert in expert_ids:
                weight_name = f"{kind}.{block}.ffn.experts.{expert}.w{projection}.weight"
                scale_name = _expected_scale_name(weight_name)
                weight = catalog.require(weight_name)
                scale = catalog.require(scale_name)
                logical_shape = _validate_fp4_pair(weight, scale)
                if projection in logical_shapes and logical_shapes[projection] != logical_shape:
                    raise ConversionError(
                        f"{kind}.{block}.w{projection} expert shapes differ: "
                        f"{logical_shapes[projection]} vs {logical_shape}"
                    )
                logical_shapes[projection] = logical_shape
                projection_sources[projection].append(weight_name)
                consumed.update((weight_name, scale_name))

        if logical_shapes[1] != logical_shapes[3]:
            raise ConversionError(
                f"{kind}.{block} w1/w3 logical shapes differ: {logical_shapes[1]} vs {logical_shapes[3]}"
            )
        w1_rows, w1_columns = logical_shapes[1]
        w2_rows, w2_columns = logical_shapes[2]
        if w2_rows != w1_columns or w2_columns != w1_rows:
            raise ConversionError(
                f"{kind}.{block} expert projections are incompatible: w1={logical_shapes[1]}, w2={logical_shapes[2]}"
            )

        target_prefix = f"model.language_model.{kind}.{block}.mlp.experts"
        outputs.append(
            OutputTensor(
                name=f"{target_prefix}.gate_up_proj",
                shape=(len(expert_ids), 2 * w1_rows, w1_columns),
                dtype=BF16,
                kind="expert_gate_up",
                sources=tuple(projection_sources[1] + projection_sources[3]),
            )
        )
        outputs.append(
            OutputTensor(
                name=f"{target_prefix}.down_proj",
                shape=(len(expert_ids), w2_rows, w2_columns),
                dtype=BF16,
                kind="expert_down",
                sources=tuple(projection_sources[2]),
            )
        )

    for name in sorted(source_names - consumed):
        if name.endswith(".scale"):
            weight_name = name[: -len(".scale")] + ".weight"
            if weight_name in source_names:
                # It will be consumed while visiting its weight.
                continue
            raise ConversionError(f"Orphan quantization scale has no weight: {name}")

        if EXPERT_RE.match(name):
            raise ConversionError(f"Internal error: routed expert was not consumed: {name}")

        info = catalog.require(name)
        scale_name = _expected_scale_name(name) if name.endswith(".weight") else ""
        has_scale = scale_name in source_names
        target_name = map_native_name(name)
        dtype = target_dtype(target_name)
        if has_scale:
            scale = catalog.require(scale_name)
            _validate_fp8_pair(info, scale)
            outputs.append(
                OutputTensor(
                    name=target_name,
                    shape=info.shape,
                    dtype=dtype,
                    kind="fp8",
                    sources=(name, scale_name),
                )
            )
            consumed.update((name, scale_name))
        else:
            if info.dtype not in {BF16, F32, "F16"}:
                raise ConversionError(f"Unquantized source {name} has unsupported dtype {info.dtype}")
            outputs.append(
                OutputTensor(
                    name=target_name,
                    shape=info.shape,
                    dtype=dtype,
                    kind="direct",
                    sources=(name,),
                )
            )
            consumed.add(name)

    unconsumed = sorted(source_names - consumed)
    if unconsumed:
        raise ConversionError(f"Source tensors were not consumed: {unconsumed[:16]}")

    by_target: dict[str, list[OutputTensor]] = {}
    for output in outputs:
        by_target.setdefault(output.name, []).append(output)
    duplicates = sorted(name for name, tensors in by_target.items() if len(tensors) != 1)
    if duplicates:
        raise ConversionError(f"Multiple source transformations produce target keys: {duplicates[:16]}")

    text_config = config.get("text_config", {})
    expected_engram_layers = set(text_config.get("engram_layer_ids", []))
    actual_engram_layers = {
        int(match.group("block"))
        for output in outputs
        if output.name.endswith(".engram.embed.weight")
        if (match := re.search(r"\.layers\.(?P<block>\d+)\.", output.name))
    }
    if actual_engram_layers != expected_engram_layers:
        raise ConversionError(
            f"Engram layer mismatch: config={sorted(expected_engram_layers)}, "
            f"checkpoint={sorted(actual_engram_layers)}"
        )

    expected_engram_rows = dict(
        zip(
            text_config.get("engram_layer_ids", []),
            text_config.get("engram_num_embeddings", []),
            strict=True,
        )
    )
    for output in outputs:
        match = re.match(r"model\.language_model\.layers\.(\d+)\.engram\.embed\.weight$", output.name)
        if match:
            layer = int(match.group(1))
            if output.shape[0] != expected_engram_rows[layer]:
                raise ConversionError(
                    f"Engram layer {layer} row count differs: tensor={output.shape[0]}, "
                    f"config={expected_engram_rows[layer]}"
                )

    return sorted(outputs, key=lambda output: output.name)


def parse_size(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?i?B)?\s*", value, flags=re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"Invalid size: {value!r}")
    amount = float(match.group(1))
    suffix = (match.group(2) or "B").upper()
    units = {
        "B": 1,
        "KB": 1000,
        "MB": 1000**2,
        "GB": 1000**3,
        "TB": 1000**4,
        "KIB": 1024,
        "MIB": 1024**2,
        "GIB": 1024**3,
        "TIB": 1024**4,
    }
    return int(amount * units[suffix])


def format_size(size: int) -> str:
    if size >= 10**12:
        return f"{size / 10**12:.3f} TB ({size / 2**40:.3f} TiB)"
    if size >= 1024**3:
        return f"{size / 1024**3:.3f} GiB"
    if size >= 1024**2:
        return f"{size / 1024**2:.3f} MiB"
    if size >= 1024:
        return f"{size / 1024:.3f} KiB"
    return f"{size} B"


def make_shards(outputs: Sequence[OutputTensor], max_shard_size: int) -> list[OutputShard]:
    groups: list[list[OutputTensor]] = []
    current: list[OutputTensor] = []
    current_size = 0
    for output in outputs:
        if current and current_size + output.nbytes > max_shard_size:
            groups.append(current)
            current = []
            current_size = 0
        current.append(output)
        current_size += output.nbytes
        if output.nbytes >= max_shard_size:
            groups.append(current)
            current = []
            current_size = 0
    if current:
        groups.append(current)

    count = len(groups)
    width = max(5, len(str(count)))
    return [
        OutputShard(
            filename=f"model-{index:0{width}d}-of-{count:0{width}d}.safetensors",
            tensors=tuple(group),
        )
        for index, group in enumerate(groups, start=1)
    ]


def torch_dtype(dtype: str) -> torch.dtype:
    if dtype == BF16:
        return torch.bfloat16
    if dtype == F32:
        return torch.float32
    raise ConversionError(f"No output torch dtype for {dtype}")


def _rows_per_chunk(shape: tuple[int, ...], chunk_bytes: int, temporary_bytes_per_element: int = 8) -> int:
    if not shape:
        return 1
    row_elements = math.prod(shape[1:])
    return max(1, chunk_bytes // max(1, row_elements * temporary_bytes_per_element))


def _ensure_finite(tensor: torch.Tensor, name: str, enabled: bool) -> None:
    if enabled and not bool(torch.isfinite(tensor).all()):
        raise ConversionError(f"Non-finite reconstructed values in {name}")


def _iter_direct(
    spec: OutputTensor,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
) -> Iterator[torch.Tensor]:
    source = spec.sources[0]
    info = reader.catalog.require(source)
    output_dtype = torch_dtype(spec.dtype)
    rows_per_chunk = _rows_per_chunk(info.shape, chunk_bytes, temporary_bytes_per_element=8)
    total_rows = info.shape[0] if info.shape else 1
    for start in range(0, total_rows, rows_per_chunk):
        stop = min(total_rows, start + rows_per_chunk)
        tensor = reader.rows(source, start, stop).to(output_dtype)
        _ensure_finite(tensor, source, check_finite)
        yield tensor


def _fp8_block_geometry(weight: TensorInfo, scale: TensorInfo) -> tuple[int, int]:
    rows, columns = weight.shape
    scale_rows, scale_columns = scale.shape
    row_block = 1 if scale_rows == rows else 32
    column_block = 32
    if scale_rows != math.ceil(rows / row_block) or scale_columns != math.ceil(columns / column_block):
        raise ConversionError(f"Invalid FP8 block geometry: {weight.name} {weight.shape}, {scale.name} {scale.shape}")
    return row_block, column_block


def _iter_fp8(
    spec: OutputTensor,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
) -> Iterator[torch.Tensor]:
    weight_name, scale_name = spec.sources
    weight = reader.catalog.require(weight_name)
    scale = reader.catalog.require(scale_name)
    row_block, column_block = _fp8_block_geometry(weight, scale)
    rows, columns = weight.shape
    rows_per_chunk = _rows_per_chunk(weight.shape, chunk_bytes, temporary_bytes_per_element=20)
    if row_block > 1:
        rows_per_chunk = max(row_block, (rows_per_chunk // row_block) * row_block)
    output_dtype = torch_dtype(spec.dtype)

    for start in range(0, rows, rows_per_chunk):
        stop = min(rows, start + rows_per_chunk)
        scale_start = start // row_block
        scale_stop = math.ceil(stop / row_block)
        scale_chunk = reader.rows(scale_name, scale_start, scale_stop).float()
        expanded_scale = scale_chunk.repeat_interleave(row_block, dim=0)
        expanded_scale = expanded_scale[start - scale_start * row_block : stop - scale_start * row_block]
        expanded_scale = expanded_scale.repeat_interleave(column_block, dim=1)[:, :columns]
        reconstructed = reader.rows(weight_name, start, stop).float() * expanded_scale
        _ensure_finite(reconstructed, weight_name, check_finite)
        output = reconstructed.to(output_dtype)
        del scale_chunk, expanded_scale, reconstructed
        yield output


def _iter_fp4_weight(
    weight_name: str,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
) -> Iterator[torch.Tensor]:
    weight = reader.catalog.require(weight_name)
    scale_name = _expected_scale_name(weight_name)
    scale = reader.catalog.require(scale_name)
    rows, logical_columns = _validate_fp4_pair(weight, scale)
    logical_shape = (rows, logical_columns)
    rows_per_chunk = _rows_per_chunk(logical_shape, chunk_bytes, temporary_bytes_per_element=32)

    for start in range(0, rows, rows_per_chunk):
        stop = min(rows, start + rows_per_chunk)
        packed = reader.rows(weight_name, start, stop).view(torch.uint8)
        low = packed & 0x0F
        high = (packed >> 4) & 0x0F
        codes = torch.stack((low, high), dim=-1).flatten(-2).long()
        values = FP4_TABLE[codes]
        expanded_scale = reader.rows(scale_name, start, stop).float().repeat_interleave(32, dim=1)
        reconstructed = values * expanded_scale[:, :logical_columns]
        _ensure_finite(reconstructed, weight_name, check_finite)
        output = reconstructed.to(torch.bfloat16)
        del packed, low, high, codes, values, expanded_scale, reconstructed
        yield output


def _iter_expert_gate_up(
    spec: OutputTensor,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
) -> Iterator[torch.Tensor]:
    experts = spec.shape[0]
    if len(spec.sources) != experts * 2:
        raise ConversionError(f"Invalid source count for {spec.name}: {len(spec.sources)}")
    w1_sources = spec.sources[:experts]
    w3_sources = spec.sources[experts:]
    for expert in range(experts):
        yield from _iter_fp4_weight(w1_sources[expert], reader, chunk_bytes, check_finite)
        yield from _iter_fp4_weight(w3_sources[expert], reader, chunk_bytes, check_finite)


def _iter_expert_down(
    spec: OutputTensor,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
) -> Iterator[torch.Tensor]:
    if len(spec.sources) != spec.shape[0]:
        raise ConversionError(f"Invalid source count for {spec.name}: {len(spec.sources)}")
    for source in spec.sources:
        yield from _iter_fp4_weight(source, reader, chunk_bytes, check_finite)


def iter_output_chunks(
    spec: OutputTensor,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
) -> Iterator[torch.Tensor]:
    if spec.kind == "direct":
        yield from _iter_direct(spec, reader, chunk_bytes, check_finite)
    elif spec.kind == "fp8":
        yield from _iter_fp8(spec, reader, chunk_bytes, check_finite)
    elif spec.kind == "expert_gate_up":
        yield from _iter_expert_gate_up(spec, reader, chunk_bytes, check_finite)
    elif spec.kind == "expert_down":
        yield from _iter_expert_down(spec, reader, chunk_bytes, check_finite)
    else:
        raise ConversionError(f"Unsupported output kind: {spec.kind}")


def _make_safetensors_header(tensors: Sequence[OutputTensor]) -> bytes:
    header: dict[str, object] = {}
    offset = 0
    for tensor in tensors:
        next_offset = offset + tensor.nbytes
        header[tensor.name] = {
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "data_offsets": [offset, next_offset],
        }
        offset = next_offset
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((-len(blob)) % 8)
    return blob


def _write_tensor_bytes(output: BinaryIO, tensor: torch.Tensor) -> int:
    if tensor.device.type != "cpu":
        raise ConversionError("The streaming writer accepts CPU tensors only")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    byte_view = tensor.view(torch.uint8).reshape(-1).numpy()
    written = output.write(byte_view)
    if written != byte_view.nbytes:
        raise OSError(f"Short write: expected {byte_view.nbytes} bytes, wrote {written}")
    return written


def _temporary_path(destination: Path) -> Path:
    return destination.with_name(f"{destination.name}.incomplete.{os.getpid()}.{uuid.uuid4().hex}")


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextlib.contextmanager
def destination_lock(destination: Path):
    """Hold one exclusive converter lock for the destination directory."""
    lock_path = destination / LOCK_NAME
    handle = lock_path.open("a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ConversionError(f"Another conversion owns destination lock {lock_path}") from error
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()}\n")
        handle.flush()
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def write_shard(
    shard: OutputShard,
    destination: Path,
    reader: SourceReader,
    chunk_bytes: int,
    check_finite: bool,
    fsync: bool,
) -> None:
    temporary = _temporary_path(destination)
    header = _make_safetensors_header(shard.tensors)
    try:
        with temporary.open("wb", buffering=4 * 1024**2) as output:
            output.write(struct.pack("<Q", len(header)))
            output.write(header)
            for spec in shard.tensors:
                started = time.monotonic()
                written = 0
                for chunk in iter_output_chunks(spec, reader, chunk_bytes, check_finite):
                    written += _write_tensor_bytes(output, chunk)
                if written != spec.nbytes:
                    raise ConversionError(
                        f"Byte count mismatch for {spec.name}: wrote {written}, expected {spec.nbytes}"
                    )
                elapsed = time.monotonic() - started
                print(
                    f"    {spec.name}: {format_size(spec.nbytes)} in {elapsed:.1f}s",
                    flush=True,
                )
            output.flush()
            if fsync:
                os.fsync(output.fileno())
        os.replace(temporary, destination)
        if fsync:
            _fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def validate_existing_shard(path: Path, shard: OutputShard) -> bool:
    """Validate one converter-owned shard without mapping its potentially huge payload."""
    if not path.is_file():
        return False
    expected_header = _make_safetensors_header(shard.tensors)
    expected_size = 8 + len(expected_header) + shard.nbytes
    try:
        if path.stat().st_size != expected_size:
            return False
        with path.open("rb") as handle:
            encoded_length = handle.read(8)
            if len(encoded_length) != 8:
                return False
            header_length = struct.unpack("<Q", encoded_length)[0]
            return header_length == len(expected_header) and handle.read(header_length) == expected_header
    except OSError:
        return False


def output_config(source_config: dict) -> dict:
    config = json.loads(json.dumps(source_config))
    config.pop("quantization_config", None)
    config["dtype"] = "bfloat16"
    config["architectures"] = ["DeepseekV41ForCausalLM"]
    config["model_type"] = "deepseek_v41"
    return config


def validate_against_transformers(outputs: Sequence[OutputTensor], config: dict, transformers_src: Path) -> None:
    """Compare planned keys and shapes with the current HF implementation on meta."""
    source_path = str(transformers_src.resolve())
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
    try:
        from transformers.models.deepseek_v41.configuration_deepseek_v41 import (
            DeepseekV41Config,
        )
        from transformers.models.deepseek_v41.modeling_deepseek_v41 import (
            DeepseekV41ForCausalLM,
        )
    except Exception as error:
        raise ConversionError(
            "Could not import the current Transformers DeepSeek-V4.1 implementation. "
            f"transformers source={source_path}: {error}"
        ) from error

    hf_config = DeepseekV41Config.from_dict(output_config(config))
    with torch.device("meta"):
        model = DeepseekV41ForCausalLM(hf_config)
    expected = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    planned = {tensor.name: tensor.shape for tensor in outputs}
    missing = sorted(expected.keys() - planned.keys())
    unexpected = sorted(planned.keys() - expected.keys())
    wrong_shapes = sorted(
        (name, planned[name], expected[name])
        for name in expected.keys() & planned.keys()
        if planned[name] != expected[name]
    )
    if missing or unexpected or wrong_shapes:
        raise ConversionError(
            "Conversion plan does not match DeepseekV41ForCausalLM: "
            f"missing={missing[:12]}, unexpected={unexpected[:12]}, wrong_shapes={wrong_shapes[:12]}"
        )
    del model


def build_engram_processor_config(source: Path, config: dict) -> dict:
    """Build the tokenizer-derived lookup required by the current HF Engram hasher."""
    tokenizer_path = source / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise ConversionError(
            f"Missing {tokenizer_path}; the Engram n-gram token map cannot be reconstructed without the tokenizer"
        )
    try:
        from tokenizers import Regex, Tokenizer, normalizers
    except ImportError as error:
        raise ConversionError("The `tokenizers` package is required to reconstruct the Engram token map") from error

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    text_config = config["text_config"]
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    if vocab_size != text_config["vocab_size"]:
        raise ConversionError(
            f"Tokenizer size {vocab_size} does not match text_config.vocab_size={text_config['vocab_size']}"
        )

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
    key_to_new: dict[str, int] = {}
    lookup: list[int] = []
    for token_id in range(vocab_size):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tokenizer.id_to_token(token_id)
            if key is None:
                raise ConversionError(f"Tokenizer has no raw token for id {token_id}")
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized or text
        if key not in key_to_new:
            key_to_new[key] = len(key_to_new)
        lookup.append(key_to_new[key])

    compressed_vocab_size = len(key_to_new)
    expected_size = text_config["engram_compressed_vocab_size"]
    if compressed_vocab_size != expected_size:
        raise ConversionError(
            f"Tokenizer normalization produced {compressed_vocab_size} Engram ids, but "
            f"text_config.engram_compressed_vocab_size={expected_size}; writing this map would rehash every n-gram"
        )

    vision_config = config["vision_config"]
    image_processor = {
        "image_processor_type": "DeepseekV41ImageProcessor",
        "patch_size": vision_config["patch_size"],
        "downsample_ratio": vision_config["downsample_ratio"],
        "max_image_tokens": vision_config["max_image_tokens"],
        "min_pixels": vision_config["min_pixels"],
    }
    if vision_config.get("max_wh_ratio") is not None:
        image_processor["max_wh_ratio"] = vision_config["max_wh_ratio"]
    return {
        "processor_class": "DeepseekV41Processor",
        "image_processor": image_processor,
        "image_token_id": config["image_token_id"],
        "engram_token_map": lookup,
        "engram_compressed_vocab_size": compressed_vocab_size,
    }


def copy_assets(source: Path, destination: Path, fsync: bool = False) -> None:
    names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "LICENSE",
    )
    for name in names:
        source_path = source / name
        if not source_path.is_file():
            continue
        target_path = destination / name
        temporary = _temporary_path(target_path)
        try:
            shutil.copy2(source_path, temporary)
            if fsync:
                with temporary.open("rb") as handle:
                    os.fsync(handle.fileno())
            os.replace(temporary, target_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if fsync:
        _fsync_directory(destination)


def write_json_atomic(path: Path, payload: object, fsync: bool = False) -> None:
    temporary = _temporary_path(path)
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        os.replace(temporary, path)
        if fsync:
            _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def plan_report(
    source: Path,
    outputs: Sequence[OutputTensor],
    shards: Sequence[OutputShard],
) -> dict:
    kinds: dict[str, int] = {}
    kind_bytes: dict[str, int] = {}
    for output in outputs:
        kinds[output.kind] = kinds.get(output.kind, 0) + 1
        kind_bytes[output.kind] = kind_bytes.get(output.kind, 0) + output.nbytes
    return {
        "source": str(source.resolve()),
        "output_dtype": "BF16 except the Transformers implementation's strict FP32 modules",
        "tensor_count": len(outputs),
        "shard_count": len(shards),
        "total_size": sum(output.nbytes for output in outputs),
        "tensor_count_by_kind": kinds,
        "bytes_by_kind": kind_bytes,
        "largest_tensors": [
            {
                "name": output.name,
                "shape": list(output.shape),
                "dtype": output.dtype,
                "bytes": output.nbytes,
            }
            for output in sorted(outputs, key=lambda item: item.nbytes, reverse=True)[:16]
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def _json_digest(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_source_identity(catalog: SourceCatalog, include_tokenizer: bool) -> dict:
    metadata_files = [catalog.root / "config.json"]
    index_path = catalog.root / INDEX_NAME
    if index_path.is_file():
        metadata_files.append(index_path)
    if include_tokenizer:
        metadata_files.extend(
            path
            for path in (
                catalog.root / "tokenizer.json",
                catalog.root / "tokenizer_config.json",
            )
            if path.is_file()
        )

    shard_files = []
    for shard in sorted(set(catalog.weight_map.values())):
        logical_path = catalog.root / shard
        resolved_path = logical_path.resolve()
        stat = resolved_path.stat()
        shard_files.append(
            {
                "name": shard,
                "resolved_path": str(resolved_path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "device": stat.st_dev,
                "inode": stat.st_ino,
            }
        )
    catalog_payload = [
        [info.name, info.shard, list(info.shape), info.dtype]
        for info in sorted(catalog.tensors.values(), key=lambda item: item.name)
    ]
    return {
        "root": str(catalog.root.resolve()),
        "metadata_sha256": {path.name: _sha256_file(path) for path in metadata_files},
        "catalog_sha256": _json_digest(catalog_payload),
        "shards": shard_files,
    }


def build_conversion_state(
    catalog: SourceCatalog,
    outputs: Sequence[OutputTensor],
    shards: Sequence[OutputShard],
    include_tokenizer: bool,
) -> dict:
    plan_payload = {
        "outputs": [
            {
                "name": output.name,
                "shape": list(output.shape),
                "dtype": output.dtype,
                "kind": output.kind,
                "sources": list(output.sources),
            }
            for output in outputs
        ],
        "shards": [
            {
                "filename": shard.filename,
                "tensors": [tensor.name for tensor in shard.tensors],
                "bytes": shard.nbytes,
            }
            for shard in shards
        ],
    }
    return {
        "format_version": 1,
        "converter_version": CONVERTER_VERSION,
        "source": build_source_identity(catalog, include_tokenizer),
        "plan_sha256": _json_digest(plan_payload),
        "total_size": sum(output.nbytes for output in outputs),
        "output_shards": [shard.filename for shard in shards],
    }


def _read_json(path: Path) -> object:
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise ConversionError(f"Could not read conversion metadata {path}: {error}") from error


def _incomplete_files(destination: Path) -> list[Path]:
    return sorted(path for path in destination.iterdir() if path.is_file() and ".incomplete" in path.name)


def inspect_destination(
    destination: Path,
    expected_shards: set[str],
    resume: bool,
    overwrite: bool,
) -> tuple[list[Path], list[Path]]:
    existing_weights = sorted(destination.glob("*.safetensors"))
    incomplete = _incomplete_files(destination)
    unexpected = [path for path in existing_weights if path.name not in expected_shards]
    if unexpected and not overwrite:
        raise ConversionError(
            "Destination contains unexpected safetensors that could override or mix with this conversion: "
            f"{unexpected[:8]}"
        )
    if incomplete and not (resume or overwrite):
        raise ConversionError(f"Destination contains incomplete files; use --resume or --overwrite: {incomplete[:4]}")
    if existing_weights and not (resume or overwrite):
        raise ConversionError(f"Destination already contains safetensors; use --resume or --overwrite: {destination}")
    if not (resume or overwrite):
        stale_metadata = [
            destination / name
            for name in (STATE_NAME, INDEX_NAME, "conversion_report.json")
            if (destination / name).exists()
        ]
        if stale_metadata:
            raise ConversionError(
                f"Destination contains prior conversion metadata; use --resume or --overwrite: {stale_metadata}"
            )
    return existing_weights, incomplete


def reclaimable_bytes(paths: Sequence[Path], destination: Path) -> int:
    destination_device = destination.stat().st_dev
    total = 0
    for path in paths:
        if path.is_symlink():
            continue
        stat = path.stat()
        if stat.st_dev == destination_device and stat.st_nlink == 1:
            total += stat.st_size
    return total


def prepare_destination(
    destination: Path,
    existing_weights: Sequence[Path],
    incomplete: Sequence[Path],
    resume: bool,
    overwrite: bool,
) -> None:
    if resume or overwrite:
        for path in incomplete:
            path.unlink(missing_ok=True)
    if not overwrite:
        return
    for path in existing_weights:
        path.unlink(missing_ok=True)
    for name in (
        STATE_NAME,
        INDEX_NAME,
        "conversion_report.json",
        "config.json",
        "processor_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "LICENSE",
    ):
        (destination / name).unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source DeepSeek-V4.1-Flash directory")
    parser.add_argument("--output", type=Path, help="Destination BF16 model directory")
    parser.add_argument(
        "--max-shard-size",
        type=parse_size,
        default=parse_size("20GiB"),
        help="Greedy target shard size; a single tensor is never split (default: 20GiB)",
    )
    parser.add_argument(
        "--chunk-size",
        type=parse_size,
        default=parse_size("256MiB"),
        help=(
            "Target peak size of temporary reconstruction tensors; one row or one 32-row FP8 block is "
            "the minimum allocation (default: 256MiB)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate headers and print the plan without writing",
    )
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument(
        "--resume",
        action="store_true",
        help="Resume only when conversion_state.json binds existing shards to this source and plan",
    )
    continuation.add_argument(
        "--overwrite",
        action="store_true",
        help="Destructively replace existing output weights",
    )
    parser.add_argument(
        "--skip-disk-check",
        action="store_true",
        help="Do not require enough currently free disk for all remaining output",
    )
    parser.add_argument(
        "--disk-margin",
        type=parse_size,
        default=parse_size("10GiB"),
        help="Free-space margin in addition to remaining tensor bytes (default: 10GiB)",
    )
    parser.add_argument(
        "--no-finite-check",
        action="store_true",
        help="Skip per-chunk finite-value checks",
    )
    parser.add_argument(
        "--skip-processor-config",
        action="store_true",
        help="Do not reconstruct processor_config.json and the tokenizer-derived Engram token map",
    )
    parser.add_argument(
        "--fsync",
        action="store_true",
        help="fsync every completed shard before atomic rename",
    )
    parser.add_argument(
        "--transformers-src",
        type=Path,
        help="Path ending in transformers/src; validate planned keys/shapes against DeepseekV41ForCausalLM",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_shard_size <= 0 or args.chunk_size <= 0 or args.disk_margin < 0:
        raise ConversionError("Shard/chunk sizes must be positive and the disk margin must be non-negative")
    if sys.byteorder != "little":
        raise ConversionError("The raw safetensors writer currently requires a little-endian host")
    source = args.input.resolve()
    if args.output is not None and args.output.resolve() == source:
        raise ConversionError("Input and output directories must be different")
    config_path = source / "config.json"
    if not config_path.is_file():
        raise ConversionError(f"Missing source config: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    started = time.monotonic()
    print(f"Scanning source headers under {source}...", flush=True)
    catalog = SourceCatalog(source)
    outputs = build_plan(catalog, config)
    shards = make_shards(outputs, args.max_shard_size)
    report = plan_report(source, outputs, shards)
    total_size = report["total_size"]
    print(
        f"Plan: {len(catalog.tensors):,} source tensors -> {len(outputs):,} HF tensors in "
        f"{len(shards)} shards; {format_size(total_size)}",
        flush=True,
    )
    print(json.dumps(report, indent=2), flush=True)

    processor_config = None
    if not args.skip_processor_config:
        print("Reconstructing the tokenizer-derived Engram token map...", flush=True)
        processor_config = build_engram_processor_config(source, config)
        print(
            f"Engram token map: {len(processor_config['engram_token_map']):,} tokens -> "
            f"{processor_config['engram_compressed_vocab_size']:,} normalized ids",
            flush=True,
        )

    if args.transformers_src is not None:
        print(f"Validating against Transformers at {args.transformers_src}...", flush=True)
        validate_against_transformers(outputs, config, args.transformers_src)
        print("Transformers key/shape validation: PASS", flush=True)

    if args.dry_run:
        return 0
    if args.output is None:
        raise ConversionError("--output is required unless --dry-run is used")

    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    expected_shards = {shard.filename for shard in shards}
    expected_state = build_conversion_state(
        catalog,
        outputs,
        shards,
        include_tokenizer=not args.skip_processor_config,
    )

    with destination_lock(destination):
        existing_weights, incomplete = inspect_destination(
            destination,
            expected_shards,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        state_path = destination / STATE_NAME
        if args.resume:
            if state_path.is_file():
                actual_state = _read_json(state_path)
                if actual_state != expected_state:
                    raise ConversionError(
                        "Refusing to resume: conversion_state.json does not match this source, converter, or "
                        "output plan. Use the original inputs/options or choose --overwrite."
                    )
            elif existing_weights or incomplete or (destination / INDEX_NAME).exists():
                raise ConversionError(
                    "Refusing to resume existing artifacts without conversion_state.json; their source is unknown"
                )

        valid_existing: set[str] = set()
        if args.resume:
            for shard in shards:
                path = destination / shard.filename
                if path.exists():
                    if not validate_existing_shard(path, shard):
                        raise ConversionError(f"Existing resume shard failed validation: {path}")
                    valid_existing.add(shard.filename)

        remaining = sum(shard.nbytes for shard in shards if shard.filename not in valid_existing)
        report_path = destination / "conversion_report.json"
        preserve_report = False
        if args.resume and len(valid_existing) == len(shards) and report_path.is_file():
            previous_report = _read_json(report_path)
            preserve_report = (
                isinstance(previous_report, dict)
                and previous_report.get("weights_complete") is True
                and previous_report.get("total_size") == total_size
                and previous_report.get("tensor_count") == len(outputs)
                and previous_report.get("shard_count") == len(shards)
            )
        if not args.skip_disk_check:
            free = shutil.disk_usage(destination).free
            reclaimable = reclaimable_bytes(incomplete, destination)
            if args.overwrite:
                reclaimable += reclaimable_bytes(existing_weights, destination)
            available = free + reclaimable
            required = remaining + args.disk_margin
            if available < required:
                raise ConversionError(
                    f"Insufficient destination capacity: need at least {format_size(required)}, "
                    f"have {format_size(free)} free plus {format_size(reclaimable)} safely reclaimable. "
                    "Use another filesystem. --skip-disk-check is unsafe and does not reduce the output size."
                )

        prepare_destination(
            destination,
            existing_weights,
            incomplete,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        if args.resume and remaining and (destination / INDEX_NAME).exists():
            (destination / INDEX_NAME).unlink()
            (destination / "conversion_report.json").unlink(missing_ok=True)
            if args.fsync:
                _fsync_directory(destination)

        if not state_path.exists() or args.overwrite:
            write_json_atomic(state_path, expected_state, fsync=args.fsync)
        write_json_atomic(destination / "config.json", output_config(config), fsync=args.fsync)
        copy_assets(source, destination, fsync=args.fsync)
        if processor_config is not None:
            write_json_atomic(
                destination / "processor_config.json",
                processor_config,
                fsync=args.fsync,
            )

        weight_map: dict[str, str] = {}
        for shard in shards:
            for tensor in shard.tensors:
                weight_map[tensor.name] = shard.filename

        with SourceReader(catalog) as reader:
            for index, shard in enumerate(shards, start=1):
                path = destination / shard.filename
                if shard.filename in valid_existing:
                    print(f"[{index}/{len(shards)}] resume: {shard.filename}", flush=True)
                    continue
                print(
                    f"[{index}/{len(shards)}] writing {shard.filename}: "
                    f"{len(shard.tensors)} tensors, {format_size(shard.nbytes)}",
                    flush=True,
                )
                write_shard(
                    shard,
                    path,
                    reader,
                    args.chunk_size,
                    check_finite=not args.no_finite_check,
                    fsync=args.fsync,
                )

        if build_source_identity(catalog, not args.skip_processor_config) != expected_state["source"]:
            raise ConversionError(
                "Source checkpoint changed while conversion was running; final index was not published"
            )

        elapsed_seconds = time.monotonic() - started
        if not preserve_report:
            report["elapsed_seconds"] = elapsed_seconds
            report["weights_complete"] = True
            report["completion_artifact"] = INDEX_NAME
            report["conversion_state_sha256"] = _json_digest(expected_state)
            write_json_atomic(report_path, report, fsync=args.fsync)
        # Publish the index last: its presence means every referenced shard and all auxiliary metadata are complete.
        write_json_atomic(
            destination / INDEX_NAME,
            {"metadata": {"total_size": total_size}, "weight_map": weight_map},
            fsync=args.fsync,
        )

    operation = "Resume validation" if preserve_report else "Conversion"
    print(f"{operation} complete in {elapsed_seconds:.1f}s: {destination}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConversionError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from error
