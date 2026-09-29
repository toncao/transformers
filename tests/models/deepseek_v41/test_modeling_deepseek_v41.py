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
"""Focused definition tests for DeepSeek-V4.1-Flash.

These tests are authored with the port but were not executed while the port was prepared.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from transformers import is_torch_available, is_vision_available
from transformers.testing_utils import require_torch, require_vision


if is_torch_available():
    import torch
    from safetensors.torch import save_file as safe_save_file

    from transformers import DeepseekV41Config, DeepseekV41TextConfig, DeepseekV41VisionConfig, GenerationConfig
    from transformers.models.deepseek_v41.modeling_deepseek_v41 import (
        DeepseekV41DynamicCache,
        DeepseekV41EngramEmbedding,
        DeepseekV41ForCausalLM,
        DeepseekV41IndexerScorer,
        DeepseekV41MTPDynamicCache,
        DeepseekV41NgramHasher,
        DeepseekV41TextModel,
        DeepseekV41VisionModel,
    )

if is_vision_available():
    from PIL import Image

    from transformers import DeepseekV41ImageProcessor, DeepseekV41Processor
    from transformers.feature_extraction_utils import BatchFeature


def tiny_text_config(**kwargs):
    values = {
        "vocab_size": 32,
        "hidden_size": 16,
        "moe_intermediate_size": 8,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "q_lora_rank": 8,
        "o_groups": 2,
        "o_lora_rank": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "compress_ratios": [0, 1],
        "sliding_window": 4,
        "kv_source_layer_ids": [1],
        "index_source_layer_ids": [1],
        "index_n_heads": 2,
        "index_head_dim": 8,
        "index_topk": 2,
        "candidate_source_layer_id": -1,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 2,
        "engram_layer_ids": [],
        "engram_num_embeddings": [],
        "num_nextn_predict_layers": 0,
        "dspark_block_size": 0,
        "vision_enabled": False,
    }
    values.update(kwargs)
    return DeepseekV41TextConfig(**values)


def tiny_composite_config(**text_kwargs):
    return DeepseekV41Config(
        text_config=tiny_text_config(**text_kwargs),
        vision_config=DeepseekV41VisionConfig(num_hidden_layers=0),
        image_token_id=7,
    )


_EXTERNAL_KEY = "model.language_model.layers.1.engram.embed.weight"


class _TinyRowProvider:
    def __init__(self, table, checkpoint_root, shard="engram.safetensors", source_generation=1):
        self.table = table
        self.closed = False
        self.calls = 0
        payload_bytes = table.numel() * table.element_size()
        self.descriptor = SimpleNamespace(
            version=1,
            checkpoint_root=os.fspath(checkpoint_root),
            source_key=_EXTERNAL_KEY,
            runtime_key=_EXTERNAL_KEY,
            saved_key=_EXTERNAL_KEY,
            shard=shard,
            dtype="BF16",
            shape=tuple(table.shape),
            row_stride=table.shape[1] * 2,
            payload_start=8,
            payload_bytes=payload_bytes,
            identity=SimpleNamespace(
                device=1,
                inode=source_generation,
                size=payload_bytes + 8,
                mtime_ns=source_generation,
                ctime_ns=source_generation,
            ),
            header_sha256=f"header-{source_generation}",
            index_sha256=f"index-{source_generation}",
            config_sha256="config",
            assets=(),
        )

    def lookup(self, indices, *, output_device):
        if self.closed:
            raise RuntimeError("closed")
        self.calls += 1
        return torch.nn.functional.embedding(indices, self.table).to(output_device)

    def close(self):
        self.closed = True


def _tiny_engram_checkpoint(root, *, mixed=False):
    config = tiny_composite_config(
        engram_layer_ids=[1],
        engram_num_embeddings=[24],
        engram_vocab_size=2,
        engram_compressed_vocab_size=32,
        engram_n_heads=1,
        engram_max_ngram_size=2,
        engram_head_dim=4,
        use_cache=False,
    )
    model = DeepseekV41ForCausalLM(config)
    state = model.state_dict()
    table = state.pop(_EXTERNAL_KEY).to(torch.bfloat16).contiguous()
    ordinary = {}
    strict_fp32 = ("attn_hc", "ffn_hc", "sinks", "e_score_correction_bias")
    for key, tensor in state.items():
        if tensor.is_floating_point() and not any(name in key for name in strict_fp32):
            tensor = tensor.to(torch.bfloat16)
        ordinary[key] = tensor.clone().contiguous()
    if mixed:
        safe_save_file({_EXTERNAL_KEY: table, **ordinary}, root / "mixed.safetensors")
        weight_map = dict.fromkeys([_EXTERNAL_KEY, *ordinary], "mixed.safetensors")
    else:
        safe_save_file({_EXTERNAL_KEY: table}, root / "engram.safetensors")
        safe_save_file(ordinary, root / "ordinary.safetensors")
        weight_map = {_EXTERNAL_KEY: "engram.safetensors", **dict.fromkeys(ordinary, "ordinary.safetensors")}
    total_size = table.numel() * table.element_size() + sum(
        tensor.numel() * tensor.element_size() for tensor in ordinary.values()
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map})
    )
    config.save_pretrained(root)
    return table


@require_torch
class DeepseekV41DefinitionTest(unittest.TestCase):
    def test_dense_engram_embedding_default_is_unchanged(self):
        embedding = DeepseekV41EngramEmbedding(24, 4)
        self.assertIn("weight", dict(embedding.named_parameters()))
        self.assertEqual(tuple(embedding.weight.shape), (24, 4))

    def test_from_pretrained_external_engram_skips_whole_table_and_matches_dense(self):
        from transformers import modeling_utils

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = _tiny_engram_checkpoint(root)
            dense = DeepseekV41ForCausalLM.from_pretrained(root, dtype=torch.bfloat16, local_files_only=True)
            provider = _TinyRowProvider(table, root)
            real_safe_open = modeling_utils.safe_open
            real_empty = torch.empty
            opened = []

            def safe_open_spy(filename, *args, **kwargs):
                opened.append(os.path.basename(filename))
                if os.path.basename(filename) == "engram.safetensors":
                    raise AssertionError("dedicated external table shard was opened")
                return real_safe_open(filename, *args, **kwargs)

            def empty_spy(*args, **kwargs):
                shape = tuple(args[:2])
                if shape == tuple(table.shape):
                    raise AssertionError("whole Engram table allocation attempted")
                return real_empty(*args, **kwargs)

            with (
                patch.object(modeling_utils, "safe_open", side_effect=safe_open_spy),
                patch.object(torch, "empty", side_effect=empty_spy),
            ):
                external, info = DeepseekV41ForCausalLM.from_pretrained(
                    root,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    external_tensor_bindings={_EXTERNAL_KEY: provider},
                    output_loading_info=True,
                )

            self.assertNotIn("engram.safetensors", opened)
            self.assertEqual(info["missing_keys"], set())
            self.assertEqual(info["unexpected_keys"], set())
            self.assertNotIn(_EXTERNAL_KEY, dict(external.named_parameters()))
            self.assertNotIn(_EXTERNAL_KEY, external.state_dict())
            marker = external.state_dict()._metadata[""]["external_tensor_bindings"]
            self.assertEqual(marker["version"], 2)
            self.assertEqual(marker["tensors"][0][0], _EXTERNAL_KEY)

            input_ids = torch.tensor([[3, 4, 5]])
            hash_ids = torch.tensor([[[[0]], [[2]], [[2]]]])
            with torch.no_grad():
                dense_logits = dense(input_ids=input_ids, engram_hash_ids=hash_ids, use_cache=False).logits
                external_logits = external(input_ids=input_ids, engram_hash_ids=hash_ids, use_cache=False).logits
            torch.testing.assert_close(external_logits, dense_logits, rtol=0, atol=0)
            self.assertEqual(provider.calls, 1)

            external.cpu()
            with self.assertRaisesRegex(ValueError, "fixed BF16"):
                external.to(torch.float32)
            with self.assertRaisesRegex(RuntimeError, "state marker"):
                external.load_state_dict(dict(external.state_dict()))
            with self.assertRaisesRegex(RuntimeError, "external-aware exporter"):
                external.save_pretrained(root / "unsupported-save")
            self.assertFalse((root / "unsupported-save").exists())
            external.close_external_tensor_bindings()
            self.assertTrue(provider.closed)

    def test_external_engram_rejects_zero3_before_construction_or_loading(self):
        from transformers import modeling_utils

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = _tiny_engram_checkpoint(root)
            provider = _TinyRowProvider(table, root)
            with (
                patch.object(modeling_utils, "is_deepspeed_zero3_enabled", return_value=True),
                patch.object(
                    modeling_utils, "load_state_dict", side_effect=AssertionError("loader reached")
                ) as loader,
                patch.object(
                    DeepseekV41ForCausalLM, "__init__", side_effect=AssertionError("constructor reached")
                ) as constructor,
                self.assertRaisesRegex(ValueError, "DeepSpeed ZeRO-3"),
            ):
                DeepseekV41ForCausalLM.from_pretrained(
                    root,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    external_tensor_bindings={_EXTERNAL_KEY: provider},
                )
            loader.assert_not_called()
            constructor.assert_not_called()

    def test_dense_loading_on_hf_mount_avoids_mmap_by_default(self):
        from transformers import modeling_utils

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _tiny_engram_checkpoint(root)
            with (
                patch.object(modeling_utils, "_is_on_hf_mount", return_value=True) as mount_detector,
                patch.object(modeling_utils, "safe_open", side_effect=AssertionError("mmap loader reached")),
            ):
                model = DeepseekV41ForCausalLM.from_pretrained(
                    root,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                )
            self.assertGreaterEqual(mount_detector.call_count, 1)
            self.assertIn(_EXTERNAL_KEY, dict(model.named_parameters()))

    def test_external_engram_state_marker_rejects_new_source_generation_at_same_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = tiny_composite_config(
                engram_layer_ids=[1],
                engram_num_embeddings=[24],
                engram_vocab_size=2,
                engram_compressed_vocab_size=32,
                engram_n_heads=1,
                engram_max_ngram_size=2,
                engram_head_dim=4,
                use_cache=False,
            )
            table = torch.zeros(24, 4, dtype=torch.bfloat16)
            first_provider = _TinyRowProvider(table, root, source_generation=1)
            first = DeepseekV41ForCausalLM(config, external_tensor_bindings={_EXTERNAL_KEY: first_provider})
            state = first.state_dict()
            second_provider = _TinyRowProvider(table, root, source_generation=2)
            second = DeepseekV41ForCausalLM(config, external_tensor_bindings={_EXTERNAL_KEY: second_provider})

            with self.assertRaisesRegex(RuntimeError, "state marker"):
                second.load_state_dict(state)

            first.close_external_tensor_bindings()
            second.close_external_tensor_bindings()

    def test_external_engram_mixed_shard_uses_pread_and_skips_table_slice(self):
        from transformers import modeling_utils

        class SafeOpenSpy:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def keys(self):
                return self.wrapped.keys()

            def get_slice(self, key):
                if key == _EXTERNAL_KEY:
                    raise AssertionError("external table slice was requested")
                return self.wrapped.get_slice(key)

            def __exit__(self, *args):
                return self.wrapped.__exit__(*args)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = _tiny_engram_checkpoint(root, mixed=True)
            provider = _TinyRowProvider(table, root, shard="mixed.safetensors")
            real_safe_open = modeling_utils.safe_open
            backends = []

            def safe_open_spy(filename, *args, **kwargs):
                backends.append(kwargs.get("backend"))
                return SafeOpenSpy(real_safe_open(filename, *args, **kwargs))

            with (
                patch.object(modeling_utils, "_is_on_hf_mount", return_value=True),
                patch.object(modeling_utils, "safe_open", side_effect=safe_open_spy),
            ):
                model = DeepseekV41ForCausalLM.from_pretrained(
                    root,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    external_tensor_bindings={_EXTERNAL_KEY: provider},
                )
            self.assertEqual(backends, ["pread"])
            model.close_external_tensor_bindings()

    def test_external_engram_missing_index_key_closes_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = _tiny_engram_checkpoint(root)
            index_path = root / "model.safetensors.index.json"
            index = json.loads(index_path.read_text())
            index["weight_map"].pop(_EXTERNAL_KEY)
            index_path.write_text(json.dumps(index))
            provider = _TinyRowProvider(table, root)
            with self.assertRaisesRegex(ValueError, "absent"):
                DeepseekV41ForCausalLM.from_pretrained(
                    root,
                    dtype=torch.bfloat16,
                    local_files_only=True,
                    external_tensor_bindings={_EXTERNAL_KEY: provider},
                )
            self.assertTrue(provider.closed)

    def test_layer_schedule_is_normalized_to_backbone(self):
        config = tiny_text_config(
            layer_types=["sliding_attention", "deepseek_v41_compressed_attention", "sliding_attention"]
        )
        self.assertEqual(len(config.layer_types), config.num_hidden_layers)

    def test_invalid_shared_attention_sources_are_rejected(self):
        with self.assertRaises(ValueError):
            tiny_text_config(kv_source_layer_ids=[1], index_source_layer_ids=[])

    def test_indexer_scorer_keeps_native_activation_dtype_boundaries(self):
        config = tiny_text_config()
        scorer = DeepseekV41IndexerScorer(config).to(torch.bfloat16)
        scorer.weights_proj.weight.data.fill_(0.25)
        q = torch.arange(1, 1 + 2 * config.index_n_heads * config.index_head_dim, dtype=torch.bfloat16)
        q = q.view(1, 2, config.index_n_heads, config.index_head_dim) / 16
        keys = torch.arange(1, 1 + 3 * config.index_head_dim, dtype=torch.bfloat16).view(1, 3, config.index_head_dim)
        keys = keys / 16
        hidden_states = torch.ones(1, 2, config.hidden_size, dtype=torch.bfloat16)

        scores = scorer(q, keys, hidden_states)
        weights = scorer.weights_proj(hidden_states) * (scorer.softmax_scale * scorer.weights_scaling)
        expected = (torch.einsum("bshd,btd->bsht", q, keys).relu() * weights.unsqueeze(-1)).sum(dim=2)

        self.assertEqual(scores.dtype, torch.bfloat16)
        torch.testing.assert_close(scores, expected)
        self.assertEqual(scores.topk(2, dim=-1).indices.tolist(), expected.topk(2, dim=-1).indices.tolist())

    def test_ngram_hash_metadata_is_rebuilt_after_buffer_materialization(self):
        config = tiny_text_config(
            engram_layer_ids=[1],
            engram_num_embeddings=[24],
            engram_vocab_size=2,
            engram_compressed_vocab_size=32,
            engram_n_heads=1,
            engram_max_ngram_size=2,
        )
        model = DeepseekV41TextModel(config)
        hasher = model.ngram_hasher
        expected = (hasher.primes.clone(), hasher.offsets.clone(), hasher.multipliers.clone())
        hasher.primes.zero_()
        hasher.offsets.fill_(-1)
        hasher.multipliers.zero_()
        hasher.token_map.fill_(7)
        hasher.is_token_map_initialized = True

        model._init_weights(hasher)

        torch.testing.assert_close(hasher.primes, expected[0])
        torch.testing.assert_close(hasher.offsets, expected[1])
        torch.testing.assert_close(hasher.multipliers, expected[2])
        self.assertEqual(hasher.token_map.count_nonzero().item(), 0)
        self.assertFalse(hasher.is_token_map_initialized)

    def test_vision_rope_frequency_is_rebuilt_after_buffer_materialization(self):
        config = DeepseekV41VisionConfig(
            hidden_size=8, intermediate_size=16, num_hidden_layers=0, num_attention_heads=2, patch_size=2
        )
        model = DeepseekV41VisionModel(config)
        expected = model.rotary_emb.inv_freq.clone()
        model.rotary_emb.inv_freq.zero_()

        model._init_weights(model.rotary_emb)

        self.assertEqual(model.rotary_emb.inv_freq.dtype, torch.float32)
        torch.testing.assert_close(model.rotary_emb.inv_freq, expected)

    def test_ngram_history_is_cache_owned_and_reordered(self):
        config = tiny_text_config(
            engram_layer_ids=[1],
            engram_num_embeddings=[24],
            engram_vocab_size=2,
            engram_compressed_vocab_size=32,
            engram_n_heads=1,
            engram_max_ngram_size=2,
        )
        hasher = DeepseekV41NgramHasher(config)
        hasher.set_token_map(torch.arange(config.vocab_size), config.vocab_size)
        cache = DeepseekV41DynamicCache(config=config)
        hasher(torch.tensor([[3, 4], [5, 6]]), 0, cache=cache)
        cache.reorder_cache(torch.tensor([1, 0]))
        self.assertEqual(cache.engram_token_history.tolist(), [[5, 6], [3, 4]])

    def test_gradient_checkpointing_is_explicitly_unsupported(self):
        model = DeepseekV41TextModel(tiny_text_config())
        with self.assertRaises(ValueError):
            model.gradient_checkpointing_enable()

    def test_generation_prepares_model_specific_dynamic_cache(self):
        model = DeepseekV41ForCausalLM(tiny_composite_config())
        model_kwargs = {}
        model._prepare_cache_for_generation(GenerationConfig(use_cache=True), model_kwargs, None, 1, 8)
        self.assertIsInstance(model_kwargs["past_key_values"], DeepseekV41DynamicCache)

    def test_dspark_cache_is_separate_and_window_bounded(self):
        config = tiny_text_config(num_nextn_predict_layers=3, compress_ratios=[0, 1, 0, 0, 0])
        cache = DeepseekV41MTPDynamicCache(config)
        self.assertEqual(len(cache.layers), 3)
        self.assertTrue(all(layer.sliding_window == config.sliding_window for layer in cache.layers))

    def test_dspark_attention_uses_module_call_hooks(self):
        config = tiny_composite_config(
            num_nextn_predict_layers=1,
            compress_ratios=[0, 1, 0],
            dspark_block_size=2,
            dspark_target_layer_ids=[1],
            dspark_n_routed_experts=4,
            dspark_num_experts_per_tok=2,
        )
        model = DeepseekV41ForCausalLM(config)
        block = model.model.language_model.mtp[0]
        cache = DeepseekV41MTPDynamicCache(config.text_config)
        calls = []
        hook = block.self_attn.register_forward_pre_hook(lambda *_: calls.append(True))
        try:
            block(
                torch.zeros(1, 2, config.text_config.hc_mult, config.text_config.hidden_size),
                0,
                torch.zeros(1, 2, config.text_config.hc_mult),
                torch.zeros(1, 3, config.text_config.hidden_size),
                cache,
            )
        finally:
            hook.remove()
        self.assertEqual(calls, [True])

    def test_uncached_image_generation_extends_text_roles_and_keeps_images(self):
        model = DeepseekV41ForCausalLM(tiny_composite_config())
        pixel_values = torch.zeros(1, 3, 1, 1)
        prepared = model.prepare_inputs_for_generation(
            torch.tensor([[7, 7, 0]]),
            use_cache=False,
            token_types=torch.tensor([[0, 3]]),
            pixel_values=pixel_values,
            image_grid_hw=torch.tensor([[1, 1]]),
        )
        self.assertEqual(prepared["token_types"].tolist(), [[0, 3, -1]])
        self.assertIs(prepared["pixel_values"], pixel_values)

    def test_image_expansion_repeats_whole_sample_patch_groups(self):
        model = DeepseekV41ForCausalLM(tiny_composite_config())
        input_ids = torch.tensor([[7, 7, 7, 7], [7, 7, 0, 0]])
        # Sample 0 owns two images (3 patches total); sample 1 owns one image (3 patches).
        token_types = torch.tensor([[0, 3, 0, 3], [0, 3, -1, -1]])
        pixel_values = torch.arange(6).view(6, 1, 1, 1)
        image_grid_hw = torch.tensor([[1, 2], [1, 1], [1, 3]])
        _, expanded = model._expand_inputs_for_generation(
            expand_size=2,
            input_ids=input_ids,
            token_types=token_types,
            pixel_values=pixel_values,
            image_grid_hw=image_grid_hw,
        )
        self.assertEqual(expanded["pixel_values"].flatten().tolist(), [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5])
        self.assertEqual(
            expanded["image_grid_hw"].tolist(),
            [[1, 2], [1, 1], [1, 2], [1, 1], [1, 3], [1, 3]],
        )


@require_vision
class DeepseekV41ImageProcessorTest(unittest.TestCase):
    def test_processor_emits_patch_grid_and_native_span_roles(self):
        processor = DeepseekV41ImageProcessor(patch_size=14, downsample_ratio=1, max_image_tokens=16, min_pixels=0)
        outputs = processor(Image.new("RGB", (28, 28), color=(127, 127, 127)))
        self.assertEqual(outputs["pixel_values"].shape, (4, 3, 14, 14))
        self.assertEqual(outputs["image_grid_hw"].tolist(), [[2, 2]])
        self.assertEqual(outputs["image_token_types"][0], [0, 1, 1, 2, 1, 1, 2, 3])

    @require_torch
    def test_combined_processor_passes_return_tensors_once(self):
        processor = object.__new__(DeepseekV41Processor)
        processor.image_token_id = 7
        processor.engram_token_map = None
        processor.engram_compressed_vocab_size = None
        processor.image_processor = MagicMock(
            return_value=BatchFeature(
                {
                    "pixel_values": torch.zeros(1, 3, 14, 14),
                    "image_grid_hw": torch.tensor([[1, 1]]),
                    "image_token_types": [[0, 1, 2, 3]],
                }
            )
        )
        processor.tokenizer = MagicMock()
        processor.tokenizer.init_kwargs = {}
        processor.tokenizer.padding_side = "right"
        processor.tokenizer.return_value = {"input_ids": [[7]]}
        processor.tokenizer.pad.return_value = {
            "input_ids": torch.tensor([[7, 7, 7, 7]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
        }
        processor._merge_kwargs = MagicMock(
            return_value={
                "text_kwargs": {"padding": False, "return_tensors": "pt"},
                "images_kwargs": {"return_tensors": "pt"},
            }
        )

        outputs = processor(images=Image.new("RGB", (14, 14)), text="<image>")

        self.assertEqual(outputs["token_types"].tolist(), [[0, 1, 2, 3]])
        processor.image_processor.assert_called_once()
        self.assertEqual(processor.image_processor.call_args.kwargs["return_tensors"], "pt")


if __name__ == "__main__":
    unittest.main()
