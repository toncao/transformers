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
"""Focused tests for the opt-in `experts_layout="split_linear_v1"` DeepSeek-V4.1 expert layout.

Everything here is tiny and CPU-only. No tolerance is used anywhere: the split layout is a pure
restructuring of the fused expert parameters, so the assertions compare raw bit patterns. A failure
means the two layouts really diverged (e.g. because the backend picked a different GEMM for the
`[2*I, H]` fused shape than for the two `[I, H]` split shapes) and must be investigated, not relaxed.
"""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import is_torch_available
from transformers.testing_utils import require_torch

from .test_modeling_deepseek_v41 import tiny_composite_config, tiny_text_config


if is_torch_available():
    import torch
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file

    from transformers import DeepseekV41Config, DeepseekV41TextConfig
    from transformers.core_model_loading import WeightConverter, rename_source_key
    from transformers.models.deepseek_v41.modeling_deepseek_v41 import (
        DeepseekV41Experts,
        DeepseekV41ForCausalLM,
        DeepseekV41MTPDynamicCache,
        DeepseekV41SplitExperts,
    )


# Names whose parameters/buffers are strict FP32 in the checkpoint (`_keep_in_fp32_modules_strict`).
_STRICT_FP32 = ("attn_hc", "ffn_hc", "sinks", "e_score_correction_bias", "e_score_correction_bias_vl")


if is_torch_available():

    class _AllocationRecorder(torch.overrides.TorchFunctionMode):
        """Record the shape of every tensor a torch function produces while constructing a model.

        A `TorchFunctionMode` is used instead of monkeypatching `torch.empty`, because
        `torch.utils._device.DeviceContext` recognizes the factory functions by identity: replacing
        the `torch.empty` attribute silently disables the surrounding `torch.device("meta")` context
        and would make the trap construct real CPU tensors.
        """

        def __init__(self):
            super().__init__()
            self.shapes = set()

        def __torch_function__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if isinstance(result, torch.Tensor):
                self.shapes.add(tuple(result.shape))
            return result


def _bits(tensor):
    """Raw bit view, so NaN/-0.0 cannot compare equal by accident."""
    widths = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return tensor.contiguous().view(widths[tensor.element_size()])


def _assert_bit_identical(case, actual, expected, message=""):
    case.assertEqual(actual.dtype, expected.dtype, message)
    case.assertEqual(actual.shape, expected.shape, message)
    case.assertTrue(torch.equal(_bits(actual), _bits(expected)), message)


def _copy_fused_into_split(case, fused_model, split_model):
    """Copy the ACTUAL fused values into the split Linears (seeding both is not enough).

    Every non-expert tensor is copied verbatim too, so the two models differ only in how the same
    numbers are stored.
    """
    fused_state = fused_model.state_dict()
    split_state = split_model.state_dict()
    copied_experts = 0
    for name, module in fused_model.named_modules():
        if not isinstance(module, DeepseekV41Experts):
            continue
        split = split_model.get_submodule(name)
        case.assertIsInstance(split, DeepseekV41SplitExperts)
        case.assertEqual(len(split), module.num_experts)
        intermediate = module.intermediate_dim
        for expert_idx in range(module.num_experts):
            expert = split[expert_idx]
            expert.gate_proj.weight.data.copy_(module.gate_up_proj[expert_idx][:intermediate])
            expert.up_proj.weight.data.copy_(module.gate_up_proj[expert_idx][intermediate:])
            expert.down_proj.weight.data.copy_(module.down_proj[expert_idx])
            copied_experts += 1
    case.assertGreater(copied_experts, 0)
    for key, tensor in fused_state.items():
        if ".experts." in key:
            continue
        split_state[key].data.copy_(tensor)
    return split_model


def _split_expert_keys(config, prefix="model.language_model.layers"):
    """The canonical runtime expert key set implied by `get_moe_config` for every MoE block."""
    text = config.get_text_config()
    keys = set()
    blocks = [(f"{prefix}.{idx}.mlp", idx) for idx in range(text.num_hidden_layers)]
    if text.dspark_block_size and text.num_nextn_predict_layers:
        blocks += [
            (f"{prefix.rsplit('.layers', 1)[0]}.mtp.{stage}.mlp", text.num_hidden_layers + stage)
            for stage in range(text.num_nextn_predict_layers)
        ]
    for module_prefix, layer_idx in blocks:
        num_experts, _ = text.get_moe_config(layer_idx)
        for expert_idx in range(num_experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                keys.add(f"{module_prefix}.experts.{expert_idx}.{projection}.weight")
    return keys


def _load_strict(path, **kwargs):
    """A strict consumer: refuse any inexact ordinary accounting.

    `from_pretrained` itself only WARNS about missing/unexpected keys, so strictness has to be
    asserted by the consumer. This mirrors `EngramCalibrationSession.load_model`.
    """
    model, loading_info = DeepseekV41ForCausalLM.from_pretrained(path, output_loading_info=True, **kwargs)
    if loading_info["missing_keys"] or loading_info["unexpected_keys"]:
        raise RuntimeError(
            f"inexact accounting: missing={sorted(loading_info['missing_keys'])}, "
            f"unexpected={sorted(loading_info['unexpected_keys'])}"
        )
    return model, loading_info


def _canonical_save(model, directory):
    """The canonical runtime-name artifact: the EXISTING `save_original_format=False` kwarg."""
    model.save_pretrained(directory, save_original_format=False, safe_serialization=True)
    return directory


def _artifact_tensors(directory):
    directory = Path(directory)
    shards = sorted(directory.glob("*.safetensors"))
    tensors = {}
    for shard in shards:
        for key, tensor in safe_load_file(shard).items():
            assert key not in tensors, key
            tensors[key] = tensor
    return tensors


def _split_composite_config(**text_kwargs):
    text_kwargs.setdefault("experts_layout", "split_linear_v1")
    return tiny_composite_config(**text_kwargs)


@require_torch
class DeepseekV41SplitLayoutConfigTest(unittest.TestCase):
    def test_default_layout_is_fused(self):
        self.assertEqual(tiny_text_config().experts_layout, "fused")
        self.assertEqual(DeepseekV41TextConfig().experts_layout, "fused")

    def test_unknown_marker_is_rejected_before_model_construction(self):
        # The config raises, so no model object (and no parameter) can exist yet.
        with self.assertRaisesRegex(ValueError, "experts_layout"):
            tiny_text_config(experts_layout="split_linear_v2")
        with self.assertRaisesRegex(ValueError, "experts_layout"):
            tiny_text_config(experts_layout="")
        with self.assertRaisesRegex(ValueError, "experts_layout"):
            tiny_composite_config(experts_layout="fused_linear")
        # ... including when it only appears inside a nested `text_config` dict.
        text = tiny_text_config().to_dict()
        text["experts_layout"] = "not-a-layout"
        with self.assertRaisesRegex(ValueError, "experts_layout"):
            DeepseekV41Config(text_config=text, image_token_id=7)

    def test_marker_serializes_and_roundtrips(self):
        config = _split_composite_config()
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            written = json.loads((Path(directory) / "config.json").read_text())
            self.assertEqual(written["text_config"]["experts_layout"], "split_linear_v1")
            reloaded = DeepseekV41Config.from_pretrained(directory)
        self.assertEqual(reloaded.text_config.experts_layout, "split_linear_v1")

        fused = tiny_composite_config()
        with tempfile.TemporaryDirectory() as directory:
            fused.save_pretrained(directory)
            self.assertEqual(DeepseekV41Config.from_pretrained(directory).text_config.experts_layout, "fused")

    def test_split_layout_refuses_distributed_expert_plans(self):
        # Nothing shipped advertises split-expert TP/EP: both plans stay empty/unset by default.
        self.assertEqual(DeepseekV41TextConfig.base_model_ep_plan, {})
        self.assertIsNone(DeepseekV41TextConfig.base_model_tp_plan)
        with self.assertRaisesRegex(ValueError, "tensor/expert-parallel plan"):
            tiny_text_config(
                experts_layout="split_linear_v1",
                base_model_tp_plan={"layers.*.mlp.experts.gate_up_proj": "local_packed_rowwise"},
            )
        with self.assertRaisesRegex(ValueError, "tensor/expert-parallel plan"):
            tiny_text_config(
                experts_layout="split_linear_v1",
                base_model_ep_plan={"layers.*.mlp.experts": [["hidden_states"], ["hidden_states"]]},
            )
        # The fused default keeps whatever plan a caller supplies; this guard is split-only.
        self.assertEqual(
            tiny_text_config(base_model_tp_plan={"layers.*.mlp.experts.gate_up_proj": "local_packed_rowwise"})
            .base_model_tp_plan,
            {"layers.*.mlp.experts.gate_up_proj": "local_packed_rowwise"},
        )


@require_torch
class DeepseekV41SplitLayoutConstructionTest(unittest.TestCase):
    def test_split_constructor_is_selected_for_backbone_and_mtp(self):
        config = _split_composite_config(
            num_nextn_predict_layers=2,
            compress_ratios=[0, 1, 0, 0],
            dspark_block_size=2,
            dspark_target_layer_ids=[1],
            dspark_n_routed_experts=3,
            dspark_num_experts_per_tok=1,
        )
        # The counts must actually differ, otherwise MTP parity proves nothing about `get_moe_config`.
        self.assertNotEqual(config.text_config.n_routed_experts, config.text_config.dspark_n_routed_experts)
        model = DeepseekV41ForCausalLM(config)

        containers = [module for module in model.modules() if isinstance(module, DeepseekV41SplitExperts)]
        self.assertEqual(len(containers), config.text_config.num_hidden_layers + 2)
        self.assertFalse([module for module in model.modules() if isinstance(module, DeepseekV41Experts)])
        self.assertEqual(
            [len(module) for module in containers],
            [config.text_config.n_routed_experts] * config.text_config.num_hidden_layers
            + [config.text_config.dspark_n_routed_experts] * 2,
        )

        state = model.state_dict()
        self.assertFalse([key for key in state if "gate_up_proj" in key and ".experts." in key])
        self.assertEqual({key for key in state if ".experts." in key}, _split_expert_keys(config))
        for key in _split_expert_keys(config):
            self.assertEqual(state[key].ndim, 2, key)

    def test_fused_default_module_and_key_layout_is_unchanged(self):
        model = DeepseekV41ForCausalLM(tiny_composite_config())
        self.assertFalse([module for module in model.modules() if isinstance(module, DeepseekV41SplitExperts)])
        state = model.state_dict()
        self.assertEqual(
            {key for key in state if ".experts." in key},
            {
                f"model.language_model.layers.{idx}.mlp.experts.{name}"
                for idx in range(2)
                for name in ("gate_up_proj", "down_proj")
            },
        )

    def test_meta_construction_allocates_no_fused_expert_tensor(self):
        config = _split_composite_config(
            num_nextn_predict_layers=1,
            compress_ratios=[0, 1, 0],
            dspark_block_size=2,
            dspark_target_layer_ids=[1],
            dspark_n_routed_experts=3,
            dspark_num_experts_per_tok=1,
        )
        text = config.text_config
        fused_shapes = set()
        for num_experts in (text.n_routed_experts, text.dspark_n_routed_experts):
            fused_shapes.add((num_experts, 2 * text.moe_intermediate_size, text.hidden_size))
            fused_shapes.add((num_experts, text.hidden_size, text.moe_intermediate_size))

        with torch.device("meta"), _AllocationRecorder() as recorder:
            split = DeepseekV41ForCausalLM(config)
        self.assertFalse(fused_shapes & recorder.shapes)
        self.assertTrue(all(parameter.is_meta for parameter in split.parameters()))
        self.assertEqual({key for key in split.state_dict() if ".experts." in key}, _split_expert_keys(config))

        # Positive control: the same trap DOES catch the fused layout, so it is discriminating.
        fused_config = DeepseekV41Config(
            text_config=DeepseekV41TextConfig(**{**text.to_dict(), "experts_layout": "fused"}),
            vision_config=config.vision_config,
            image_token_id=config.image_token_id,
        )
        with torch.device("meta"), _AllocationRecorder() as control:
            DeepseekV41ForCausalLM(fused_config)
        self.assertEqual(fused_shapes & control.shapes, fused_shapes)


@require_torch
class DeepseekV41SplitLayoutNumericsTest(unittest.TestCase):
    def _expert_pair(self, **config_kwargs):
        fused_config = tiny_text_config(**config_kwargs)
        split_config = tiny_text_config(experts_layout="split_linear_v1", **config_kwargs)
        torch.manual_seed(17)
        fused = DeepseekV41Experts(fused_config, 0)
        with torch.no_grad():
            fused.gate_up_proj.copy_(torch.randn(fused.gate_up_proj.shape) * 0.5)
            fused.down_proj.copy_(torch.randn(fused.down_proj.shape) * 0.5)
        split = DeepseekV41SplitExperts(split_config, 0)
        intermediate = fused.intermediate_dim
        with torch.no_grad():
            for expert_idx in range(fused.num_experts):
                split[expert_idx].gate_proj.weight.copy_(fused.gate_up_proj[expert_idx][:intermediate])
                split[expert_idx].up_proj.weight.copy_(fused.gate_up_proj[expert_idx][intermediate:])
                split[expert_idx].down_proj.weight.copy_(fused.down_proj[expert_idx])
        return fused, split

    def test_split_expert_outputs_match_fused_expert_outputs(self):
        fused, split = self._expert_pair()
        torch.manual_seed(23)
        hidden = torch.randn(6, fused.hidden_dim)
        top_k_index = torch.tensor([[0, 1], [1, 2], [3, 0], [2, 3], [0, 3], [1, 1]])
        top_k_weights = torch.rand(6, 2)
        with torch.no_grad():
            _assert_bit_identical(
                self,
                split(hidden, top_k_index, top_k_weights),
                fused(hidden, top_k_index, top_k_weights),
            )

    def test_split_expert_outputs_match_under_clamp_negative_and_extreme_inputs(self):
        fused, split = self._expert_pair(swiglu_limit=2.0)
        torch.manual_seed(29)
        hidden = torch.randn(5, fused.hidden_dim)
        # Row 0 saturates the gate clamp, row 1 the negative up clamp, row 2 the positive up clamp,
        # row 3 is exactly zero, row 4 stays in the linear region.
        hidden[0] *= 1e3
        hidden[1] *= -1e3
        hidden[2] *= 1e4
        hidden[3] = 0.0
        top_k_index = torch.tensor([[0, 1], [2, 3], [1, 3], [0, 2], [3, 3]])
        top_k_weights = torch.tensor(
            [
                [1.0, -1.0],  # negative routing scale
                [0.0, 1e4],  # zero and extreme scale
                [-1e4, 1.0],  # extreme negative scale
                [1e-8, 1.0],
                [0.5, 0.5],
            ]
        )
        with torch.no_grad():
            fused_out = fused(hidden, top_k_index, top_k_weights)
            split_out = split(hidden, top_k_index, top_k_weights)
        # The clamp must actually engage, otherwise this case degenerates to the plain one.
        with torch.no_grad():
            saturated = torch.nn.functional.linear(hidden[0], fused.gate_up_proj[0])
        self.assertTrue(bool((saturated.float().abs() > fused.limit).any()))
        _assert_bit_identical(self, split_out, fused_out)

    def test_split_expert_outputs_match_fused_in_bf16_activation_dtype(self):
        """The production activation dtype: the fused `[2I, H]` GEMM against the two split `[I, H]` GEMMs.

        The FP32 clamp/SwiGLU, the FP32 routing multiply and the FP32 `index_add_` accumulation are
        shared; what differs is only the BF16 input GEMM shape, so a kernel-selection difference would
        show up here first.
        """
        fused, split = self._expert_pair()
        fused = fused.to(torch.bfloat16)
        split = split.to(torch.bfloat16)
        torch.manual_seed(43)
        hidden = torch.randn(6, fused.hidden_dim).to(torch.bfloat16)
        top_k_index = torch.tensor([[0, 1], [1, 2], [3, 0], [2, 3], [0, 3], [1, 1]])
        top_k_weights = torch.rand(6, 2)
        with torch.no_grad():
            fused_out = fused(hidden, top_k_index, top_k_weights)
            split_out = split(hidden, top_k_index, top_k_weights)
        # Both accumulate in FP32 even though the activations (and `down_proj` input) are BF16.
        self.assertEqual(fused_out.dtype, torch.float32)
        _assert_bit_identical(self, split_out, fused_out)

    def test_model_logits_match_fused_in_bf16(self):
        """Whole-model parity with every parameter cast to BF16 in BOTH layouts (uniform-dtype check)."""
        torch.manual_seed(47)
        fused = DeepseekV41ForCausalLM(tiny_composite_config(use_cache=False))
        torch.manual_seed(107)
        split = DeepseekV41ForCausalLM(_split_composite_config(use_cache=False))
        _copy_fused_into_split(self, fused, split)
        fused = fused.to(torch.bfloat16).eval()
        split = split.to(torch.bfloat16).eval()

        input_ids = torch.tensor([[1, 3, 4, 5]])
        with torch.no_grad():
            fused_logits = fused(input_ids=input_ids, use_cache=False).logits
            split_logits = split(input_ids=input_ids, use_cache=False).logits
        _assert_bit_identical(self, split_logits, fused_logits)

    def test_model_logits_and_strict_fp32_state_match_fused(self):
        kwargs = dict(
            engram_layer_ids=[1],
            engram_num_embeddings=[24],
            engram_vocab_size=2,
            engram_compressed_vocab_size=32,
            engram_n_heads=1,
            engram_max_ngram_size=2,
            engram_head_dim=4,
            use_cache=False,
        )
        torch.manual_seed(31)
        fused = DeepseekV41ForCausalLM(tiny_composite_config(**kwargs))
        torch.manual_seed(101)  # deliberately a DIFFERENT seed: parity must come from the copy
        split = DeepseekV41ForCausalLM(_split_composite_config(**kwargs))
        _copy_fused_into_split(self, fused, split)

        token_map = list(range(fused.config.text_config.vocab_size))
        for model in (fused, split):
            model.set_engram_token_map(token_map, fused.config.text_config.engram_compressed_vocab_size)
            model.eval()

        strict_fused = {
            name: tensor
            for name, tensor in (*fused.named_parameters(), *fused.named_buffers())
            if any(part in name for part in _STRICT_FP32)
        }
        self.assertTrue(strict_fused)
        split_named = dict((*split.named_parameters(), *split.named_buffers()))
        for name, tensor in strict_fused.items():
            self.assertEqual(tensor.dtype, torch.float32, name)
            _assert_bit_identical(self, split_named[name], tensor, name)

        input_ids = torch.tensor([[1, 3, 4, 5]])
        with torch.no_grad():
            fused_logits = fused(input_ids=input_ids, use_cache=False).logits
            split_logits = split(input_ids=input_ids, use_cache=False).logits
        _assert_bit_identical(self, split_logits, fused_logits)

    def test_dense_mtp_block_forward_parity_with_distinct_dspark_counts(self):
        kwargs = dict(
            num_nextn_predict_layers=1,
            compress_ratios=[0, 1, 0],
            dspark_block_size=2,
            dspark_target_layer_ids=[1],
            dspark_n_routed_experts=3,
            dspark_num_experts_per_tok=1,
            use_cache=False,
        )
        fused_config = tiny_composite_config(**kwargs)
        text = fused_config.text_config
        self.assertNotEqual(text.n_routed_experts, text.dspark_n_routed_experts)
        self.assertNotEqual(text.num_experts_per_tok, text.dspark_num_experts_per_tok)

        torch.manual_seed(37)
        fused = DeepseekV41ForCausalLM(fused_config)
        torch.manual_seed(103)
        split = DeepseekV41ForCausalLM(_split_composite_config(**kwargs))
        _copy_fused_into_split(self, fused, split)
        fused.eval()
        split.eval()

        fused_block = fused.model.language_model.mtp[0]
        split_block = split.model.language_model.mtp[0]
        self.assertEqual(len(split_block.mlp.experts), text.dspark_n_routed_experts)
        self.assertEqual(fused_block.mlp.experts.num_experts, text.dspark_n_routed_experts)

        torch.manual_seed(41)
        hidden = torch.randn(1, text.dspark_block_size, text.hc_mult, text.hidden_size)
        pre_mix = torch.randn(1, text.dspark_block_size, text.hc_mult)
        main_hidden = torch.randn(1, text.dspark_block_size, text.hidden_size)
        with torch.no_grad():
            fused_out, fused_mix = fused_block(
                hidden.clone(), 1, pre_mix.clone(), main_hidden.clone(), DeepseekV41MTPDynamicCache(text)
            )
            split_out, split_mix = split_block(
                hidden.clone(), 1, pre_mix.clone(), main_hidden.clone(), DeepseekV41MTPDynamicCache(text)
            )
        # The MTP stage is dense and keeps its construction dtype in both layouts.
        self.assertEqual(split_out.dtype, fused_out.dtype)
        _assert_bit_identical(self, split_out, fused_out)
        _assert_bit_identical(self, split_mix, fused_mix)


@require_torch
class DeepseekV41CanonicalLayoutNamingTest(unittest.TestCase):
    def _conversions(self, model):
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import WeightRenaming

        conversions = get_model_conversion_mapping(model, add_legacy=False)
        renamings = [entry for entry in conversions if isinstance(entry, WeightRenaming)]
        converters = [entry for entry in conversions if isinstance(entry, WeightConverter)]
        return conversions, renamings, converters

    def test_canonical_expert_keys_are_load_direction_fixed_points(self):
        config = _split_composite_config(
            num_nextn_predict_layers=1,
            compress_ratios=[0, 1, 0],
            dspark_block_size=2,
            dspark_target_layer_ids=[1],
            dspark_n_routed_experts=3,
            dspark_num_experts_per_tok=1,
        )
        model = DeepseekV41ForCausalLM(config)
        _, renamings, converters = self._conversions(model)
        self.assertTrue(converters, "the V4.1 mapping must still ship its expert converters")
        expert_keys = _split_expert_keys(config)
        self.assertTrue(expert_keys)
        for key in sorted(expert_keys):
            renamed, matched_converter = rename_source_key(key, renamings, converters)
            self.assertEqual(renamed, key, key)
            self.assertIsNone(matched_converter, key)
        # Same for the compressed-artifact spellings a packed consumer would carry.
        for key in sorted(expert_keys):
            for suffix in ("_packed", "_scale", "_shape", "_zero_point"):
                quantized = key + suffix
                renamed, matched_converter = rename_source_key(quantized, renamings, converters)
                self.assertEqual(renamed, quantized, quantized)
                self.assertIsNone(matched_converter, quantized)

    def test_expert_fusion_converters_cannot_match_canonical_keys(self):
        import re

        config = _split_composite_config()
        model = DeepseekV41ForCausalLM(config)
        _, _, converters = self._conversions(model)
        # `CompressedTensorsHfQuantizer.update_weight_conversions` rewrites exactly the converters
        # whose source patterns ALL mention `experts`, prepending `DecompressExperts`. It only ever
        # derives new patterns from the existing ones (`p`, `p+"$"`, `p+"_scale$"`, `p+"_packed$"`,
        # `p+"_shape$"`), so if none of those can match a canonical key, the fusing dequantizer is
        # unreachable for this layout. No mapping is rewritten here.
        expert_converters = [
            converter
            for converter in converters
            if all("experts" in pattern for pattern in converter.source_patterns)
        ]
        self.assertTrue(expert_converters)
        candidate_patterns = set()
        for converter in expert_converters:
            for pattern in converter.source_patterns:
                candidate_patterns.update(
                    {pattern, pattern + "$", pattern + "_scale$", pattern + "_packed$", pattern + "_shape$"}
                )
        keys = set()
        for key in _split_expert_keys(config):
            keys.update({key, key + "_packed", key + "_scale", key + "_shape", key + "_zero_point"})
        for pattern in sorted(candidate_patterns):
            for key in sorted(keys):
                self.assertIsNone(re.search(pattern, key), f"{pattern} matched {key}")
        # Discriminating control: the very same patterns DO match the fused/native expert spelling.
        native = "model.language_model.layers.0.ffn.experts.0.w1.weight"
        self.assertTrue(any(re.search(pattern, native) for pattern in candidate_patterns))

    def test_default_save_would_mangle_expert_keys_so_canonical_save_is_required(self):
        """Why `save_original_format=False` is mandatory rather than cosmetic."""
        model = DeepseekV41ForCausalLM(_split_composite_config())
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory, safe_serialization=True)
            reverted = set(_artifact_tensors(directory))
        canonical = _split_expert_keys(model.config)
        self.assertFalse(canonical & reverted)
        self.assertTrue({key for key in reverted if ".wgate." in key})


@require_torch
class DeepseekV41CanonicalArtifactTest(unittest.TestCase):
    def _built_split_model(self, seed=53, **kwargs):
        torch.manual_seed(seed)
        model = DeepseekV41ForCausalLM(_split_composite_config(use_cache=False, **kwargs))
        model.eval()
        return model

    def test_direct_and_loaded_split_models_write_identical_canonical_artifacts(self):
        model = self._built_split_model()
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            direct = _canonical_save(model, root / "direct")
            direct_tensors = _artifact_tensors(direct)
            self.assertTrue(_split_expert_keys(model.config) <= set(direct_tensors))

            # History independence: reload, then canonically save again from the LOADED model.
            loaded, loading_info = _load_strict(direct, dtype=torch.float32)
            self.assertEqual(set(loading_info["missing_keys"]), set())
            self.assertEqual(set(loading_info["unexpected_keys"]), set())
            self.assertEqual(loaded.config.text_config.experts_layout, "split_linear_v1")
            self.assertTrue(
                [module for module in loaded.modules() if isinstance(module, DeepseekV41SplitExperts)]
            )
            reloaded_tensors = _artifact_tensors(_canonical_save(loaded, root / "loaded"))

        self.assertEqual(set(reloaded_tensors), set(direct_tensors))
        for key in sorted(direct_tensors):
            _assert_bit_identical(self, reloaded_tensors[key], direct_tensors[key], key)

    def test_canonical_artifact_reload_is_bit_identical_and_forward_equal(self):
        model = self._built_split_model(
            engram_layer_ids=[1],
            engram_num_embeddings=[24],
            engram_vocab_size=2,
            engram_compressed_vocab_size=32,
            engram_n_heads=1,
            engram_max_ngram_size=2,
            engram_head_dim=4,
        )
        token_map = list(range(model.config.text_config.vocab_size))
        model.set_engram_token_map(token_map, model.config.text_config.engram_compressed_vocab_size)
        input_ids = torch.tensor([[1, 3, 4, 5]])
        with torch.no_grad():
            expected = model(input_ids=input_ids, use_cache=False).logits

        with tempfile.TemporaryDirectory() as root:
            loaded, _ = _load_strict(_canonical_save(model, Path(root) / "artifact"), dtype=torch.float32)
        loaded.set_engram_token_map(token_map, model.config.text_config.engram_compressed_vocab_size)
        loaded.eval()

        source = dict((*model.named_parameters(), *model.named_buffers()))
        for name, tensor in (*loaded.named_parameters(), *loaded.named_buffers()):
            _assert_bit_identical(self, tensor, source[name], name)
        with torch.no_grad():
            _assert_bit_identical(self, loaded(input_ids=input_ids, use_cache=False).logits, expected)

    def test_fused_and_mixed_artifacts_are_refused_by_strict_accounting(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            torch.manual_seed(59)
            fused = DeepseekV41ForCausalLM(tiny_composite_config(use_cache=False))
            fused_artifact = _canonical_save(fused, root / "fused")
            split = self._built_split_model()
            split_artifact = _canonical_save(split, root / "split")

            # A fused artifact against a `split_linear_v1` config: `from_pretrained` only WARNS, so
            # the refusal comes from the consumer's own missing/unexpected accounting.
            fused_with_split_config = root / "fused-marked-split"
            fused_with_split_config.mkdir()
            for shard in fused_artifact.glob("*.safetensors"):
                safe_save_file(safe_load_file(shard), fused_with_split_config / shard.name)
            split.config.save_pretrained(fused_with_split_config)
            _, warned = DeepseekV41ForCausalLM.from_pretrained(
                fused_with_split_config, output_loading_info=True, dtype=torch.float32
            )
            self.assertTrue(warned["missing_keys"] and warned["unexpected_keys"])
            with self.assertRaisesRegex(RuntimeError, "inexact accounting"):
                _load_strict(fused_with_split_config, dtype=torch.float32)

            # ... and the reverse direction: a split artifact against the fused default config.
            split_with_fused_config = root / "split-marked-fused"
            split_with_fused_config.mkdir()
            for shard in split_artifact.glob("*.safetensors"):
                safe_save_file(safe_load_file(shard), split_with_fused_config / shard.name)
            fused.config.save_pretrained(split_with_fused_config)
            with self.assertRaisesRegex(RuntimeError, "inexact accounting"):
                _load_strict(split_with_fused_config, dtype=torch.float32)

            # ... and a doctored MIXED artifact (one block fused, the rest split).
            mixed_directory = root / "mixed"
            mixed_directory.mkdir()
            mixed = _artifact_tensors(split_artifact)
            fused_tensors = _artifact_tensors(fused_artifact)
            block = "model.language_model.layers.0.mlp.experts"
            mixed = {key: value for key, value in mixed.items() if not key.startswith(f"{block}.")}
            for name in ("gate_up_proj", "down_proj"):
                mixed[f"{block}.{name}"] = fused_tensors[f"{block}.{name}"]
            safe_save_file(mixed, mixed_directory / "model.safetensors")
            split.config.save_pretrained(mixed_directory)
            with self.assertRaisesRegex(RuntimeError, "inexact accounting"):
                _load_strict(mixed_directory, dtype=torch.float32)

    def test_source_fused_loading_without_marker_is_unchanged(self):
        """The native path: default (reverting) save, no marker, BF16 reload."""
        torch.manual_seed(61)
        fused = DeepseekV41ForCausalLM(tiny_composite_config(use_cache=False))
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "native"
            fused.save_pretrained(directory, safe_serialization=True)
            config_path = directory / "config.json"
            written = json.loads(config_path.read_text())
            self.assertEqual(written["text_config"].pop("experts_layout"), "fused")
            config_path.write_text(json.dumps(written))
            self.assertNotIn(
                "experts_layout", json.loads(config_path.read_text())["text_config"]
            )
            native_keys = set(_artifact_tensors(directory))
            self.assertTrue({key for key in native_keys if ".ffn.experts." in key})
            loaded, loading_info = _load_strict(directory, dtype=torch.bfloat16)
        self.assertEqual(set(loading_info["missing_keys"]), set())
        self.assertEqual(set(loading_info["unexpected_keys"]), set())
        self.assertEqual(loaded.config.text_config.experts_layout, "fused")
        self.assertTrue([module for module in loaded.modules() if isinstance(module, DeepseekV41Experts)])
        source = dict(fused.named_parameters())
        for name, tensor in loaded.named_parameters():
            expected = source[name]
            if any(part in name for part in _STRICT_FP32):
                self.assertEqual(tensor.dtype, torch.float32, name)
            else:
                self.assertEqual(tensor.dtype, torch.bfloat16, name)
                expected = expected.to(torch.bfloat16)
            _assert_bit_identical(self, tensor, expected, name)
