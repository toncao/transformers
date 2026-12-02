import pytest
import torch
from compressed_tensors.compressors import BaseCompressor, ModelCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationConfig, QuantizationScheme
from safetensors.torch import save_file

from transformers import AutoModelForCausalLM, CompressedTensorsConfig, LlamaConfig, LlamaForCausalLM


OWNER = "model.layers.0.self_attn.q_proj"


@pytest.fixture
def packed_source(tmp_path):
    model = LlamaForCausalLM(
        LlamaConfig(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1)
    ).to(torch.bfloat16)
    model.config.save_pretrained(tmp_path)
    scheme = QuantizationScheme(
        targets=[OWNER],
        weights=QuantizationArgs(num_bits=4, strategy="group", group_size=16, symmetric=False, actorder="group"),
        format="pack-quantized",
    )
    state = model.state_dict()
    fields = {
        "weight": state.pop(f"{OWNER}.weight"),
        "weight_g_idx": torch.arange(32, dtype=torch.int32) % 2,
        "weight_scale": torch.tensor([0.01, 0.04], dtype=torch.bfloat16).repeat(32, 1),
        "weight_zero_point": torch.tensor([-2, 3], dtype=torch.int8).repeat(32, 1),
    }
    codec = BaseCompressor.get_value_from_registry(scheme.format)
    payload = codec.compress(fields, scheme)
    expected = codec.decompress(payload, scheme)["weight"]
    state.update({f"{OWNER}.{key}": value for key, value in payload.items()})
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    ModelCompressor(
        QuantizationConfig(config_groups={"source": scheme}, format=scheme.format, quantization_status="compressed")
    ).update_config(tmp_path)
    return tmp_path, expected


def test_dequantize_preserves_nontrivial_group_map(packed_source):
    source, expected = packed_source
    loaded = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, quantization_config=CompressedTensorsConfig(dequantize=True)
    )
    assert torch.equal(loaded.get_submodule(OWNER).weight, expected)


def test_staged_ignore_loads_native_bf16(packed_source):
    source, expected = packed_source
    loaded = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
        quantization_config=CompressedTensorsConfig(source_mode="staged", staged_ignore=[OWNER]),
    )
    assert loaded._ct_source_quantized == {f"{OWNER}.weight"}
    owner = loaded.get_submodule(OWNER)
    assert torch.equal(owner.weight, expected)
    assert set(dict(owner.named_parameters(recurse=False))) == {"weight"}
    assert not hasattr(owner, "quantization_scheme")


def test_staged_rejects_stock_accelerate_auto(packed_source):
    source, _ = packed_source
    with pytest.raises(NotImplementedError, match="load_offloaded_model"):
        AutoModelForCausalLM.from_pretrained(
            source, device_map="auto", quantization_config=CompressedTensorsConfig(source_mode="staged")
        )


@pytest.mark.requires_lease
def test_staged_payload_and_leased_forward(packed_source):
    from compressed_tensors.offload.source import lease
    from safetensors.torch import load_file

    source, expected = packed_source
    loaded = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
        quantization_config=CompressedTensorsConfig(source_mode="staged"),
    )
    owner = loaded.get_submodule(OWNER)
    desc = owner._ct_source["weight"]
    serialized = load_file(source / "model.safetensors")
    assert "weight" not in owner._parameters
    assert not hasattr(owner, "quantization_scheme")
    assert not hasattr(owner, "quantization_status")
    for key in desc.payload_keys:
        assert torch.equal(owner._parameters[key], serialized[f"{OWNER}.{key}"])
    x = torch.ones(1, expected.size(1), dtype=torch.bfloat16)
    with lease([owner]):
        assert torch.equal(owner.weight, expected)
        assert torch.equal(owner(x), torch.nn.functional.linear(x, expected))
