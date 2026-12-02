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
        LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1)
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


def test_nonstaged_load_without_quantization_groups(tmp_path):
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1)
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    config.quantization_config = {"quant_method": "compressed-tensors"}
    config.save_pretrained(tmp_path)

    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert torch.equal(loaded.get_submodule(OWNER).weight, model.get_submodule(OWNER).weight)


def test_dequantize_preserves_nontrivial_group_map(packed_source):
    source, expected = packed_source
    loaded = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, quantization_config=CompressedTensorsConfig(dequantize=True)
    )
    assert torch.equal(loaded.get_submodule(OWNER).weight, expected)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_staged_ignore_loads_native_bf16(packed_source, device):
    source, expected = packed_source
    loaded = AutoModelForCausalLM.from_pretrained(
        source,
        dtype=torch.bfloat16,
        device_map=device,
        quantization_config=CompressedTensorsConfig(source_mode="staged", staged_ignore=[OWNER]),
    )
    assert loaded._ct_source_quantized == {f"{OWNER}.weight"}
    owner = loaded.get_submodule(OWNER)
    assert owner.weight.device == torch.device(device)
    assert torch.equal(owner.weight.cpu(), expected)
    assert set(dict(owner.named_parameters(recurse=False))) == {"weight"}
    assert not hasattr(owner, "quantization_scheme")


def test_staged_rejects_fp_scale_payload(packed_source):
    from safetensors.torch import load_file

    source, _ = packed_source
    checkpoint = source / "model.safetensors"
    state = load_file(checkpoint)
    state[f"{OWNER}.weight_scale_inv"] = torch.ones(1)
    save_file(state, checkpoint, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="weight_scale_inv"):
        AutoModelForCausalLM.from_pretrained(source, quantization_config=CompressedTensorsConfig(source_mode="staged"))


def test_staged_rejects_sparsity_config():
    from transformers.quantizers.quantizer_compressed_tensors import CompressedTensorsHfQuantizer

    scheme = QuantizationScheme(targets=[OWNER], weights=QuantizationArgs(num_bits=4, strategy="channel"))
    config = CompressedTensorsConfig(
        config_groups={"source": scheme},
        format="pack-quantized",
        source_mode="staged",
        sparsity_config={"sparsity": {}},
    )
    quantizer = CompressedTensorsHfQuantizer(config)
    with pytest.raises(ValueError, match="sparsity_config"):
        quantizer.validate_environment()


def test_staged_rejects_stock_accelerate_auto(packed_source):
    source, _ = packed_source
    with pytest.raises(NotImplementedError, match="load_offloaded_model"):
        AutoModelForCausalLM.from_pretrained(
            source, device_map="auto", quantization_config=CompressedTensorsConfig(source_mode="staged")
        )


@pytest.mark.requires_lease
def test_staged_payload_and_leased_forward(packed_source):
    from compressed_tensors.offload import load_offloaded_model
    from compressed_tensors.offload.source import lease
    from safetensors.torch import load_file

    source, expected = packed_source
    with load_offloaded_model():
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


def test_staged_ct_wrapper_rejects_device_cache(packed_source, monkeypatch):
    from compressed_tensors.compressors.model_compressors import model_compressor
    from compressed_tensors.offload import load_offloaded_model
    from compressed_tensors.offload.cache import DeviceCache, OffloadCache

    def attach(owner, desc):
        vars(owner).setdefault("_ct_source", {})[desc.name] = desc

    monkeypatch.setattr(model_compressor, "attach_descriptor", attach)
    # Exercise the real Accelerate-to-CT conversion without using a GPU.
    monkeypatch.setattr(OffloadCache, "cls_from_device", staticmethod(lambda device: DeviceCache))
    source, _ = packed_source
    with (
        load_offloaded_model(),
        pytest.raises(NotImplementedError, match="Unsupported staged offload tier: DeviceCache"),
    ):
        AutoModelForCausalLM.from_pretrained(
            source, device_map="cpu", quantization_config=CompressedTensorsConfig(source_mode="staged")
        )


def test_staged_exclusion_placed_on_ct_disk(packed_source, tmp_path):
    from compressed_tensors.offload import load_offloaded_model
    from compressed_tensors.offload.cache import DiskCache
    from safetensors.torch import load_file

    source, expected = packed_source
    offload = tmp_path / "offload"
    with load_offloaded_model():
        model = AutoModelForCausalLM.from_pretrained(
            source,
            dtype=torch.bfloat16,
            device_map={
                "model.embed_tokens": "cpu",
                "model.layers": "disk",
                "model.norm": "cpu",
                "model.rotary_emb": "cpu",
                "lm_head": "cpu",
            },
            offload_folder=offload,
            quantization_config=CompressedTensorsConfig(source_mode="staged", staged_ignore=[OWNER]),
        )
    cache = model.get_submodule(OWNER)._parameters
    assert isinstance(cache, DiskCache)
    assert set(cache) == {"weight", "bias"}
    assert torch.equal(cache["weight"], expected)
    stored = offload / f"{OWNER}.weight.safetensors"
    assert {path.name for path in offload.glob(f"{OWNER}.*.safetensors")} == {stored.name}
    assert torch.equal(load_file(stored)[f"{OWNER}.weight"], expected)


def test_named_bank_payload_bypasses_conversion(packed_source, monkeypatch):
    from safetensors.torch import load_file

    from transformers import modeling_utils
    from transformers.core_model_loading import Transpose, WeightConverter, WeightRenaming

    class BankLlama(LlamaForCausalLM):
        def __init__(self, config):
            super().__init__(config)
            self.model.norm.register_parameter("bank", torch.nn.Parameter(torch.empty(2, 4, 32)))

    def attach(module, desc):
        vars(module).setdefault("_ct_source", {})[desc.name] = desc

    source, _ = packed_source
    state = load_file(source / "model.safetensors")
    native = torch.arange(1024, dtype=torch.float32).reshape(32, 32).div(32).to(torch.bfloat16)
    native_owner = "model.layers.0.self_attn.o_proj"
    state[f"{native_owner}.legacy_weight"] = native.T.contiguous()
    del state[f"{native_owner}.weight"]
    bank = "model.norm.bank"
    bank_payload = {
        f"{bank}_packed": torch.arange(32, dtype=torch.int32).reshape(2, 4, 4),
        f"{bank}_scale": torch.full((2, 4, 1), 0.125, dtype=torch.bfloat16),
        f"{bank}_shape": torch.tensor([2, 4, 32]),
    }
    state.update(bank_payload)
    save_file(state, source / "model.safetensors", metadata={"format": "pt"})
    config = LlamaConfig.from_pretrained(source).quantization_config
    compressor = ModelCompressor(QuantizationConfig.model_validate(config))
    compressor.quantization_config.config_groups["bank"] = QuantizationScheme(
        targets=[bank], weights=QuantizationArgs(num_bits=4, strategy="channel"), format="pack-quantized"
    )
    compressor.update_config(source)
    conversions = [
        WeightRenaming(source_patterns=r"bank_packed$", target_patterns="renamed_packed"),
        WeightConverter(source_patterns=r"bank_scale$", target_patterns="converted_scale", operations=[Transpose()]),
        WeightConverter(source_patterns=r"legacy_weight$", target_patterns="weight", operations=[Transpose()]),
    ]
    monkeypatch.setattr(modeling_utils, "get_model_conversion_mapping", lambda *_: conversions)
    monkeypatch.setattr("compressed_tensors.compressors.model_compressors.model_compressor.attach_descriptor", attach)
    model = BankLlama.from_pretrained(
        source, dtype=torch.bfloat16, quantization_config=CompressedTensorsConfig(source_mode="staged")
    )
    assert torch.equal(model.get_submodule(native_owner).weight, native)
    assert not hasattr(model.model.norm, "bank")
    for key, payload_tensor in bank_payload.items():
        assert torch.equal(model.state_dict()[key], payload_tensor)


TIED_OWNER = "lm_head"


class TiedProjectionLlama(LlamaForCausalLM):
    _tied_weights_keys = {f"{TIED_OWNER}.weight": f"{OWNER}.weight"}


@pytest.fixture
def tied_source(packed_source):
    from safetensors.torch import load_file

    source, expected = packed_source
    config = LlamaConfig.from_pretrained(source)
    config.tie_word_embeddings = True
    config.save_pretrained(source)
    compressor = ModelCompressor(QuantizationConfig.model_validate(config.quantization_config))
    compressor.quantization_config.config_groups["source"].targets.append(TIED_OWNER)
    compressor.update_config(source)
    state = load_file(source / "model.safetensors")
    del state[f"{TIED_OWNER}.weight"]
    for key in list(state):
        if key.startswith(f"{OWNER}.weight_"):
            state[key.replace(OWNER, TIED_OWNER, 1)] = state.pop(key)
    save_file(state, source / "model.safetensors", metadata={"format": "pt"})
    return source, expected


def test_inconsistent_staged_tie_selection_rejected(tied_source):
    source, _ = tied_source
    with pytest.raises(ValueError, match="Inconsistent staged selection"):
        TiedProjectionLlama.from_pretrained(
            source, quantization_config=CompressedTensorsConfig(source_mode="staged", staged_ignore=[TIED_OWNER])
        )


def test_excluded_tie_restores_parameter_identity(tied_source):
    source, expected = tied_source
    model = TiedProjectionLlama.from_pretrained(
        source,
        dtype=torch.bfloat16,
        quantization_config=CompressedTensorsConfig(source_mode="staged", staged_targets=[]),
    )
    canonical, secondary = (model.get_submodule(path) for path in (OWNER, TIED_OWNER))
    assert secondary.weight is canonical.weight
    assert torch.equal(canonical.weight, expected)


@pytest.mark.requires_lease
@pytest.mark.requires_codecs
def test_staged_tie_uses_one_payload_and_overlay(tied_source):
    from compressed_tensors.offload import load_offloaded_model
    from compressed_tensors.offload.source import lease

    source, expected = tied_source
    with load_offloaded_model(TiedProjectionLlama):
        model = TiedProjectionLlama.from_pretrained(
            source,
            device_map="auto_offload",
            dtype=torch.bfloat16,
            quantization_config=CompressedTensorsConfig(source_mode="staged"),
        )
    canonical, secondary = (model.get_submodule(path) for path in (OWNER, TIED_OWNER))
    assert canonical._ct_source_aliases["weight"] is secondary._ct_source_aliases["weight"]
    assert set(dict(canonical.named_parameters())) == set(canonical._ct_source["weight"].payload_keys)
    assert not list(secondary.parameters())
    with lease([secondary]):
        assert torch.equal(secondary.weight, expected)
        with lease([canonical]):
            assert secondary.weight is canonical.weight


def test_dequantize_uses_per_module_mixed_bit_schemes(tmp_path):
    model = LlamaForCausalLM(
        LlamaConfig(vocab_size=32, hidden_size=128, intermediate_size=256, num_attention_heads=4, num_hidden_layers=1)
    ).to(torch.bfloat16)
    model.config.save_pretrained(tmp_path)
    state = model.state_dict()
    fmt = "pack-quantized"
    codec = BaseCompressor.get_value_from_registry(fmt)
    groups, expected = {}, {}
    for owner, bits, size in [(OWNER, 6, 128), (OWNER.replace("q_proj", "k_proj"), 4, 32)]:
        target = owner if bits == 6 else "re:^" + owner.replace(".", r"\.") + "$"
        scheme = QuantizationScheme(
            targets=[target], weights=QuantizationArgs(num_bits=bits, strategy="group", group_size=size), format=fmt
        )
        groups[f"int{bits}"] = scheme
        weight = state.pop(f"{owner}.weight")
        payload = codec.compress(
            {"weight": weight, "weight_scale": torch.full((weight.shape[0], 128 // size), 0.01, dtype=weight.dtype)},
            scheme,
        )
        expected[owner] = codec.decompress(payload, scheme)["weight"]
        state.update({f"{owner}.{key}": value for key, value in payload.items()})
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    ModelCompressor(QuantizationConfig(config_groups=groups, format=fmt, quantization_status="compressed")).update_config(
        tmp_path
    )
    loaded = AutoModelForCausalLM.from_pretrained(
        tmp_path, dtype=torch.bfloat16, quantization_config=CompressedTensorsConfig(dequantize=True)
    )
    for owner, weight in expected.items():
        assert torch.equal(loaded.get_submodule(owner).weight, weight), owner
