"""Synthetic end-to-end test for `transformers.models.deepseek_v41.convert_deepseek_v41_to_bf16`.

The fixture covers every parameter in a tiny current Transformers
DeepseekV41ForCausalLM, including backbone and MTP routed experts, ordinary
32x32 FP8 weights, 1x32 FP8 Engram embeddings, vision, and strict-FP32 state.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, models

import transformers
from transformers import AutoProcessor  # noqa: E402
from transformers.models.deepseek_v41.configuration_deepseek_v41 import (  # noqa: E402
    DeepseekV41Config,
)
from transformers.models.deepseek_v41.convert_deepseek_v41_to_bf16 import (  # noqa: E402
    BF16,
    F32,
    INDEX_NAME,
    ConversionError,
    OutputTensor,
    SourceCatalog,
    SourceReader,
    _iter_fp4_weight,
    build_plan,
    destination_lock,
    iter_output_chunks,
    output_config,
    target_dtype,
)
from transformers.models.deepseek_v41.convert_deepseek_v41_to_bf16 import (
    main as convert_main,
)
from transformers.models.deepseek_v41.modeling_deepseek_v41 import (  # noqa: E402
    DeepseekV41ForCausalLM,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
TRANSFORMERS_SRC = Path(transformers.__file__).resolve().parents[1]


REFERENCE_FP4_TABLE = torch.tensor(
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


COMMON_TARGET_TO_NATIVE = {
    "self_attn.sinks": "attn.attn_sink",
    "self_attn.q_a_norm.weight": "attn.q_norm.weight",
    "self_attn.kv_norm.weight": "attn.kv_norm.weight",
    "self_attn.q_a_proj.weight": "attn.wq_a.weight",
    "self_attn.q_b_proj.weight": "attn.wq_b.weight",
    "self_attn.kv_proj.weight": "attn.wkv.weight",
    "self_attn.o_a_proj.weight": "attn.wo_a.weight",
    "self_attn.o_b_proj.weight": "attn.wo_b.weight",
    "self_attn.compressor.kv_proj.weight": "attn.compressor.wkv.weight",
    "self_attn.compressor.kv_norm.weight": "attn.compressor.norm.weight",
    "self_attn.compressor.gate_proj.weight": "attn.compressor.wgate.weight",
    "self_attn.indexer.q_b_proj.weight": "attn.indexer.wq_b.weight",
    "self_attn.indexer.scorer.weights_proj.weight": "attn.indexer.weights_proj.weight",
    "self_attn.indexer.k_proj.weight": "attn.indexer.wk.weight",
    "self_attn.indexer.k_norm.weight": "attn.indexer.k_norm.weight",
    "mlp.gate.weight": "ffn.gate.weight",
    "mlp.gate.e_score_correction_bias": "ffn.gate.bias",
    "mlp.gate.e_score_correction_bias_vl": "ffn.gate.bias_vl",
    "mlp.shared_experts.gate_proj.weight": "ffn.shared_experts.w1.weight",
    "mlp.shared_experts.down_proj.weight": "ffn.shared_experts.w2.weight",
    "mlp.shared_experts.up_proj.weight": "ffn.shared_experts.w3.weight",
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "attn_hc.fn": "hc_attn_fn",
    "attn_hc.base": "hc_attn_base",
    "attn_hc.scale": "hc_attn_scale",
    "ffn_hc.fn": "hc_ffn_fn",
    "ffn_hc.base": "hc_ffn_base",
    "ffn_hc.scale": "hc_ffn_scale",
    "engram.embed.weight": "engram.embed.weight",
    "engram.q_weight": "engram.q_weight",
    "engram.k_weight": "engram.k_weight",
    "engram.kv_proj.weight": "engram.wkv.weight",
    "main_proj.weight": "main_proj.weight",
    "main_norm.weight": "main_norm.weight",
    "norm.weight": "norm.weight",
    "markov_head.embed.weight": "markov_head.embed.weight",
    "markov_head.head.weight": "markov_head.head.weight",
    "confidence_head.proj.weight": "confidence_head.proj.weight",
}


def reverse_name(target: str) -> str:
    exact = {
        "model.language_model.embed_tokens.weight": "embed.weight",
        "model.language_model.norm.weight": "norm.weight",
        "lm_head.weight": "head.weight",
        "model.image_start_embed": "image_start",
        "model.image_end_embed": "image_end",
        "model.image_newline_embed": "image_newline",
        "model.aligner.linear_1.weight": "aligner.w1.weight",
        "model.aligner.linear_1.bias": "aligner.w1.bias",
        "model.aligner.linear_2.weight": "aligner.w2.weight",
        "model.aligner.linear_2.bias": "aligner.w2.bias",
        "model.vision_tower.patch_embed.weight": "vision.patch_embed.proj.weight",
        "model.vision_tower.patch_embed.bias": "vision.patch_embed.proj.bias",
        "model.vision_tower.norm.weight": "vision.norm.weight",
    }
    if target in exact:
        return exact[target]

    vision = re.match(r"model\.vision_tower\.layers\.(\d+)\.(.+)$", target)
    if vision:
        suffixes = {
            "layernorm_before.weight": "norm1.weight",
            "layernorm_after.weight": "norm2.weight",
            "attention.qkv_proj.weight": "attn.wqkv.weight",
            "attention.qkv_proj.bias": "attn.wqkv.bias",
            "attention.o_proj.weight": "attn.wo.weight",
            "attention.o_proj.bias": "attn.wo.bias",
            "mlp.gate_up_proj.weight": "mlp.w1.weight",
            "mlp.down_proj.weight": "mlp.w2.weight",
        }
        return f"vision.blocks.{vision.group(1)}.{suffixes[vision.group(2)]}"

    block = re.match(r"model\.language_model\.(layers|mtp)\.(\d+)\.(.+)$", target)
    if not block or block.group(3).startswith("mlp.experts."):
        raise KeyError(target)
    return f"{block.group(1)}.{block.group(2)}.{COMMON_TARGET_TO_NATIVE[block.group(3)]}"


def is_fp8_source(name: str) -> bool:
    return bool(
        re.search(r"\.attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)\.weight$", name)
        or name.endswith(".attn.indexer.wq_b.weight")
        or name.endswith(".engram.embed.weight")
        or name.endswith(".engram.wkv.weight")
        or re.search(r"\.ffn\.shared_experts\.w[123]\.weight$", name)
        or re.match(r"^mtp\.\d+\.main_proj\.weight$", name)
    )


def scale_values(shape: tuple[int, int], offset: int) -> torch.Tensor:
    values = torch.tensor([0.25, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=torch.float32)
    row = torch.arange(shape[0], dtype=torch.long).unsqueeze(1)
    column = torch.arange(shape[1], dtype=torch.long).unsqueeze(0)
    indices = (row * 3 + column * 5 + offset) % len(values)
    return values[indices].to(torch.float8_e8m0fnu)


def make_fp8(shape: tuple[int, int], row_block: int, offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_values = torch.tensor([-2.0, -1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0], dtype=torch.float32)
    row = torch.arange(shape[0], dtype=torch.long).unsqueeze(1)
    column = torch.arange(shape[1], dtype=torch.long).unsqueeze(0)
    indices = (row * 5 + column * 3 + offset) % len(raw_values)
    weight = raw_values[indices].to(torch.float8_e4m3fn)
    scale_shape = (math.ceil(shape[0] / row_block), math.ceil(shape[1] / 32))
    scale = scale_values(scale_shape, offset)
    expanded = scale.float().repeat_interleave(row_block, 0).repeat_interleave(32, 1)
    expected = (weight.float() * expanded[: shape[0], : shape[1]]).to(torch.bfloat16)
    return weight, scale, expected


def make_fp4(shape: tuple[int, int], offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, columns = shape
    assert columns % 2 == 0
    row = torch.arange(rows, dtype=torch.long).unsqueeze(1)
    column = torch.arange(columns, dtype=torch.long).unsqueeze(0)
    codes = ((row * 7 + column * 3 + offset) % len(REFERENCE_FP4_TABLE)).to(torch.uint8)
    pairs = codes.reshape(rows, columns // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).view(torch.int8)
    scale = scale_values((rows, math.ceil(columns / 32)), offset)
    expected = (REFERENCE_FP4_TABLE[codes.long()] * scale.float().repeat_interleave(32, 1)[:, :columns]).to(
        torch.bfloat16
    )
    return packed, scale, expected


def direct_value(name: str, shape: tuple[int, ...], dtype: torch.dtype, offset: int) -> torch.Tensor:
    if name.endswith("norm.weight") or name.endswith("q_weight") or name.endswith("k_weight"):
        return torch.ones(shape, dtype=dtype)
    if name.endswith("_base") or "e_score_correction_bias" in name:
        return torch.zeros(shape, dtype=dtype)
    values = ((torch.arange(math.prod(shape), dtype=torch.int64) + offset) % 17 - 8).float() / 64
    return values.reshape(shape).to(dtype)


def make_config() -> dict:
    with (FIXTURES / "tiny_config.json").open(encoding="utf-8") as handle:
        config = json.load(handle)
    text = config["text_config"]
    text["num_nextn_predict_layers"] = 2
    text["dspark_target_layer_ids"] = [1, 2, 3]
    config["quantization_config"] = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [32, 32],
        "scale_fmt": "ue8m0",
        "expert_dtype": "fp4",
    }
    return config


def make_source(source: Path) -> tuple[dict[str, torch.Tensor], dict]:
    config = make_config()
    hf_config = DeepseekV41Config.from_dict(output_config(config))
    with torch.device("meta"):
        model = DeepseekV41ForCausalLM(hf_config)
    target_shapes = {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}
    del model

    source_tensors: dict[str, torch.Tensor] = {}
    expected: dict[str, torch.Tensor] = {}
    offset = 0
    for target, shape in sorted(target_shapes.items()):
        expert = re.match(
            r"model\.language_model\.(layers|mtp)\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$",
            target,
        )
        if expert:
            kind, block, projection = expert.groups()
            expert_count = shape[0]
            if projection == "gate_up_proj":
                intermediate = shape[1] // 2
                hidden = shape[2]
                pieces = []
                for expert_id in range(expert_count):
                    expert_pieces = []
                    for native_projection in (1, 3):
                        native = f"{kind}.{block}.ffn.experts.{expert_id}.w{native_projection}.weight"
                        packed, scale, dense = make_fp4((intermediate, hidden), offset)
                        source_tensors[native] = packed
                        source_tensors[native[: -len(".weight")] + ".scale"] = scale
                        expert_pieces.append(dense)
                        offset += 1
                    pieces.append(torch.cat(expert_pieces, dim=0))
                expected[target] = torch.stack(pieces)
            else:
                hidden, intermediate = shape[1:]
                pieces = []
                for expert_id in range(expert_count):
                    native = f"{kind}.{block}.ffn.experts.{expert_id}.w2.weight"
                    packed, scale, dense = make_fp4((hidden, intermediate), offset)
                    source_tensors[native] = packed
                    source_tensors[native[: -len(".weight")] + ".scale"] = scale
                    pieces.append(dense)
                    offset += 1
                expected[target] = torch.stack(pieces)
            continue

        native = reverse_name(target)
        if is_fp8_source(native):
            row_block = 1 if native.endswith(".engram.embed.weight") else 32
            weight, scale, dense = make_fp8(shape, row_block, offset)
            source_tensors[native] = weight
            source_tensors[native[: -len(".weight")] + ".scale"] = scale
            expected[target] = dense
        else:
            output_dtype = torch.float32 if target_dtype(target) == F32 else torch.bfloat16
            source_dtype = torch.float32 if "compressor." in native else output_dtype
            value = direct_value(native, shape, source_dtype, offset)
            source_tensors[native] = value
            expected[target] = value.to(output_dtype)
        offset += 1

    source.mkdir()
    shard = "model-00001-of-00001.safetensors"
    save_file(source_tensors, source / shard, metadata={"format": "pt"})
    index = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in source_tensors.values())},
        "weight_map": dict.fromkeys(source_tensors, shard),
    }
    with (source / INDEX_NAME).open("w", encoding="utf-8") as handle:
        json.dump(index, handle)
    with (source / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle)
    tokenizer = Tokenizer(models.WordLevel(vocab={f"token_{index}": index for index in range(1024)}))
    tokenizer.save(str(source / "tokenizer.json"))
    with (source / "tokenizer_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "bos_token": "token_0",
                "eos_token": "token_1",
                "pad_token": "token_2",
            },
            handle,
        )
    return expected, config


def check_partial_quantized_chunks(root: Path) -> None:
    source = root / "partial-blocks"
    source.mkdir()
    fp4_weight, fp4_scale, fp4_expected = make_fp4((35, 66), offset=3)
    fp8_weight, fp8_scale, fp8_expected = make_fp8((35, 66), row_block=32, offset=4)
    tensors = {
        "fp4.weight": fp4_weight,
        "fp4.scale": fp4_scale,
        "fp8.weight": fp8_weight,
        "fp8.scale": fp8_scale,
    }
    shard = "model.safetensors"
    save_file(tensors, source / shard, metadata={"format": "pt"})
    catalog = SourceCatalog(source)
    with SourceReader(catalog) as reader:
        fp4_actual = torch.cat(list(_iter_fp4_weight("fp4.weight", reader, 1024, True)), dim=0)
        fp8_spec = OutputTensor(
            name="fp8.output",
            shape=(35, 66),
            dtype=BF16,
            kind="fp8",
            sources=("fp8.weight", "fp8.scale"),
        )
        fp8_actual = torch.cat(list(iter_output_chunks(fp8_spec, reader, 1024, True)), dim=0)
    assert torch.equal(fp4_actual, fp4_expected)
    assert torch.equal(fp8_actual, fp8_expected)


def load_output(destination: Path) -> dict[str, torch.Tensor]:
    with (destination / INDEX_NAME).open(encoding="utf-8") as handle:
        weight_map = json.load(handle)["weight_map"]
    result = {}
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(name)
    for shard, names in by_shard.items():
        with safe_open(destination / shard, framework="pt", device="cpu") as handle:
            for name in names:
                result[name] = handle.get_tensor(name)
    return result


def run() -> None:
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory(prefix="deepseek-v41-bf16-test-") as temporary:
        root = Path(temporary)
        source = root / "source"
        destination = root / "output"
        expected, config = make_source(source)
        check_partial_quantized_chunks(root)

        catalog = SourceCatalog(source)
        plan = build_plan(catalog, config)
        planned = {item.name: item.shape for item in plan}
        expected_shapes = {name: tuple(tensor.shape) for name, tensor in expected.items()}
        assert planned == expected_shapes

        command = [
            "--input",
            str(source),
            "--output",
            str(destination),
            "--max-shard-size",
            "4MiB",
            "--chunk-size",
            "64KiB",
            "--disk-margin",
            "0B",
            "--transformers-src",
            str(TRANSFORMERS_SRC),
        ]
        assert convert_main(command) == 0
        completed_report = (destination / "conversion_report.json").read_bytes()
        assert convert_main(command + ["--resume"]) == 0
        assert (destination / "conversion_report.json").read_bytes() == completed_report

        with destination_lock(destination):
            try:
                with destination_lock(destination):
                    raise AssertionError("A concurrent destination lock was unexpectedly acquired")
            except ConversionError:
                pass

        stale_single = destination / "model.safetensors"
        save_file({"stale": torch.zeros(1)}, stale_single)
        try:
            convert_main(command + ["--resume"])
        except ConversionError as error:
            assert "unexpected safetensors" in str(error)
        else:
            raise AssertionError("Resume accepted a stale model.safetensors")
        stale_single.unlink()

        source_config_path = source / "config.json"
        original_source_config = source_config_path.read_text(encoding="utf-8")
        changed_source_config = json.loads(original_source_config)
        changed_source_config["resume_identity_test"] = True
        source_config_path.write_text(json.dumps(changed_source_config), encoding="utf-8")
        try:
            convert_main(command + ["--resume"])
        except ConversionError as error:
            assert "does not match this source" in str(error)
        else:
            raise AssertionError("Resume accepted a changed source checkpoint")
        finally:
            source_config_path.write_text(original_source_config, encoding="utf-8")

        actual = load_output(destination)
        assert actual.keys() == expected.keys()
        for name in expected:
            if not torch.equal(actual[name], expected[name]):
                difference = (actual[name].float() - expected[name].float()).abs().max().item()
                raise AssertionError(f"Converted tensor differs: {name}, max_abs={difference}")

        with (destination / "config.json").open(encoding="utf-8") as handle:
            converted_config = json.load(handle)
        assert "quantization_config" not in converted_config
        assert converted_config["dtype"] == "bfloat16"

        model, loading_info = DeepseekV41ForCausalLM.from_pretrained(
            destination,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            output_loading_info=True,
        )
        assert not loading_info["missing_keys"], loading_info["missing_keys"]
        assert not loading_info["unexpected_keys"], loading_info["unexpected_keys"]
        assert not loading_info["mismatched_keys"], loading_info["mismatched_keys"]
        assert set(model.state_dict()) == set(expected)

        processor = AutoProcessor.from_pretrained(destination)
        lookup, compressed_vocab_size = processor.build_engram_token_map()
        assert len(lookup) == 1024
        assert compressed_vocab_size == converted_config["text_config"]["engram_compressed_vocab_size"]
        model.set_engram_token_map(lookup, compressed_vocab_size)
        model.eval()
        with torch.no_grad():
            result = model(input_ids=torch.tensor([[5, 6, 7, 8]]), use_cache=False)
        assert result.logits.shape == (1, 4, 1024)
        assert bool(torch.isfinite(result.logits).all())

    print("synthetic conversion, Transformers load, Engram setup, and forward: PASS")


def test_convert_deepseek_v41_to_bf16() -> None:
    run()


if __name__ == "__main__":
    run()
