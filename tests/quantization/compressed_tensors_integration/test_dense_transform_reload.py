import json

import pytest
import torch
from compressed_tensors.compressors import ModelCompressor
from compressed_tensors.transform import (
    TransformArgs,
    TransformConfig,
    TransformScheme,
    apply_transform_config,
)

from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM


@pytest.mark.parametrize("legacy_bindings", [False, True])
@torch.no_grad()
def test_dense_checkpoint_restores_online_hadamard(tmp_path, legacy_bindings):
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=1,
    )
    model = LlamaForCausalLM(config).eval()
    owner = "model.layers.0.self_attn.q_proj"
    scheme = TransformScheme(type="hadamard", apply=[TransformArgs(targets=[owner], location="input")])
    apply_transform_config(model, TransformConfig(config_groups={"quip": scheme}))
    model.save_pretrained(tmp_path)
    ModelCompressor.from_pretrained_model(model).update_config(tmp_path)
    # The rules describe the online transforms
    config_path = tmp_path / "config.json"
    saved = json.loads(config_path.read_text())
    assert "online_bindings" not in saved["quantization_config"]["transform_config"]
    if legacy_bindings:
        # Earlier checkpoints also recorded the resolved transforms, which are ignored
        saved["quantization_config"]["transform_config"]["online_bindings"] = [
            {"group": "quip", "application": 0, "owner": owner}
        ]
        config_path.write_text(json.dumps(saved))
    loaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    inputs = torch.tensor([[1, 4, 7]])
    torch.testing.assert_close(loaded(inputs).logits, model(inputs).logits)
