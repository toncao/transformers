from contextlib import nullcontext

import pytest
import torch
from compressed_tensors.compressors import BaseCompressor, ModelCompressor
from compressed_tensors.offload import load_offloaded_model
from compressed_tensors.offload.source import lease
from compressed_tensors.quantization import QuantizationArgs, QuantizationConfig, QuantizationScheme
from safetensors.torch import save_file

from transformers import CompressedTensorsConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.integrations.compressed_tensors import CompressedTensorsDequantize
from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer


OWNER = "model.layers.0.mlp.experts"
BANK = "gate_up_proj"


@pytest.fixture(
    params=["nvfp4-pack-quantized", "mxfp4-pack-quantized", "mxfp8-quantized", "tensor", "channel", "block"]
)
def fp_bank(request):
    fmt = request.param
    packed = fmt.endswith("pack-quantized")
    if fmt in {"tensor", "channel", "block"}:
        kwargs = {"block_structure": [8, 16]} if fmt == "block" else {}
        args = QuantizationArgs(type="float", num_bits=8, strategy=fmt, **kwargs)
        scale = torch.arange(1, {"tensor": 2, "channel": 33, "block": 9}[fmt], dtype=torch.float32)
        scale = scale.reshape({"tensor": (1,), "channel": (32, 1), "block": (4, 2)}[fmt])
        fmt = "float-quantized"
    else:
        group = 16 if fmt.startswith("nvfp4") else 32
        args = QuantizationArgs(type="float", num_bits=4 if packed else 8, strategy="group", group_size=group)
        if group == 16:
            scale = torch.tensor([1.5, 2.0]).repeat(32, 1).to(torch.float8_e4m3fn)
        else:
            scale = torch.tensor([126, 129], dtype=torch.uint8).repeat(16).reshape(32, 1)
    scheme = QuantizationScheme(targets=[f"{OWNER}.{BANK}"], weights=args, format=fmt)
    code_key = "weight_packed" if packed else "weight"
    if packed:
        code = torch.tensor([0x76, 0x21], dtype=torch.uint8).repeat(32, 8)
    else:
        code = torch.tensor([0.5, 1.0]).repeat(32, 16).to(torch.float8_e4m3fn)
    fields = {code_key: torch.stack((code, code)), "weight_scale": torch.stack((scale, scale))}
    if fmt.startswith("nvfp4"):
        fields["weight_global_scale"] = torch.tensor([0.994, 2.0])
    compressor = BaseCompressor.get_value_from_registry(fmt)
    expected = []
    for i in range(2):
        matrix = {key: value[i] for key, value in fields.items()}
        if "weight_global_scale" in matrix:
            matrix["weight_global_scale"] = fields["weight_global_scale"][i : i + 1]
        expected.append(compressor.decompress(matrix, scheme)["weight"].to(torch.bfloat16))
    return scheme, fields, torch.stack(expected)


@pytest.mark.parametrize("mode", ["eager", "compressed", "staged", "excluded"])
def test_load_named_fp_bank(tmp_path, fp_bank, mode):
    scheme, fields, expected = fp_bank
    model = (
        Qwen3MoeForCausalLM(
            Qwen3MoeConfig(
                vocab_size=32,
                hidden_size=32,
                intermediate_size=64,
                moe_intermediate_size=16,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=1,
                num_experts=2,
                num_experts_per_tok=2,
            )
        )
        .to(torch.bfloat16)
        .eval()
    )
    model.config.save_pretrained(tmp_path)
    owner = model.get_submodule(OWNER)
    with torch.no_grad():
        owner.gate_up_proj.copy_(expected)
    state = model.state_dict()
    state.pop(f"{OWNER}.{BANK}")
    payload = {f"{BANK}{key.removeprefix('weight')}": value for key, value in fields.items()}
    state.update({f"{OWNER}.{key}": value for key, value in payload.items()})
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    ModelCompressor(
        QuantizationConfig(config_groups={"source": scheme}, format=scheme.format, quantization_status="compressed")
    ).update_config(tmp_path)

    config = CompressedTensorsConfig(
        dequantize=mode == "eager",
        source_mode="staged" if mode in ("staged", "excluded") else None,
        staged_ignore=[f"{OWNER}.{BANK}"] if mode == "excluded" else None,
    )
    with load_offloaded_model(Qwen3MoeForCausalLM) if mode == "staged" else nullcontext():
        loaded = Qwen3MoeForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16, quantization_config=config)
    loaded_owner = loaded.get_submodule(OWNER)
    if mode in ("compressed", "staged"):
        for key, value in payload.items():
            actual = loaded_owner._parameters[key]
            assert actual.dtype == value.dtype
            assert torch.equal(actual.view(torch.uint8), value.view(torch.uint8))
    x = torch.arange(64, dtype=torch.bfloat16).reshape(2, 32) / 64
    indices = torch.tensor([[0, 1], [1, 0]])
    scores = torch.tensor([[0.25, 0.75], [0.375, 0.625]], dtype=torch.bfloat16)
    with torch.no_grad(), lease([loaded_owner]) if mode == "staged" else nullcontext():
        if mode != "compressed":
            assert torch.equal(loaded_owner.gate_up_proj.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(loaded_owner(x, indices, scores), owner(x, indices, scores))


def test_convert_per_expert_fp(fp_bank):
    scheme, fields, expected = fp_bank
    config = CompressedTensorsConfig(config_groups={"source": scheme}, format=scheme.format, dequantize=True)
    quantizer = CompressedTensorsHfQuantizer(config)
    model = torch.nn.Module()
    model.register_parameter(BANK, torch.nn.Parameter(torch.empty_like(expected)))
    input_dict = {f"experts.*.gate_proj.{key}": list(value.unbind(0)) for key, value in fields.items()}
    output = CompressedTensorsDequantize(quantizer, scheme).convert(input_dict, [], [], BANK, model=model)
    key = "weight_packed" if scheme.format.endswith("pack-quantized") else "weight"
    assert torch.equal(output[f"experts.*.gate_proj.{key}"].to(expected.dtype), expected)
