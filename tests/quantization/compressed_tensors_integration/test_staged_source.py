import torch
from safetensors.torch import load_file
from source_formats import write_source

from transformers import AutoModelForCausalLM, CompressedTensorsConfig


def test_dequantize_preserves_nontrivial_group_map(tmp_path):
    source, bf16 = write_source(tmp_path, symmetric=False, with_g_idx=True)
    owner = "model.layers.0.self_attn.q_proj"
    group_map = load_file(source / "model.safetensors")[f"{owner}.weight_g_idx"]
    assert not torch.equal(group_map, torch.arange(group_map.numel()) // 16)
    expected = load_file(bf16 / "model.safetensors")[f"{owner}.weight"]
    loaded = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
        quantization_config=CompressedTensorsConfig(dequantize=True),
    )
    assert torch.equal(loaded.get_submodule(owner).weight, expected)
