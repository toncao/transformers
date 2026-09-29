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
"""Combined tokenizer and image processor for DeepSeek-V4.1-Flash."""

import torch

from ...feature_extraction_utils import BatchFeature
from ...image_utils import ImageInput, make_flat_list_of_images
from ...processing_utils import ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import TextInput
from ...utils import auto_docstring
from .modeling_deepseek_v41 import build_engram_token_map


TEXT_TOKEN_TYPE = -1


class DeepseekV41ProcessorKwargs(ProcessingKwargs, total=False):
    _defaults = {
        "text_kwargs": {"padding": False},
        "common_kwargs": {"return_tensors": "pt"},
    }


@auto_docstring
class DeepseekV41Processor(ProcessorMixin):
    """Expand each image placeholder into the native start/grid/newline/end span.

    The tokenizer-derived Engram map can be installed with
    ``model.set_engram_token_map(*processor.build_engram_token_map())``.
    """

    valid_processor_kwargs = DeepseekV41ProcessorKwargs

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        image_token_id: int = 129264,
        engram_token_map: list[int] | None = None,
        engram_compressed_vocab_size: int | None = None,
        **kwargs,
    ):
        r"""
        image_token_id (`int`):
            Token id used for every position in an expanded image span.
        engram_token_map (`list[int]`, *optional*):
            Precomputed tokenizer-id to normalized Engram-id lookup.
        engram_compressed_vocab_size (`int`, *optional*):
            Number of normalized Engram token ids. Must be stored together with `engram_token_map`.
        """
        if (engram_token_map is None) != (engram_compressed_vocab_size is None):
            raise ValueError("`engram_token_map` and `engram_compressed_vocab_size` must be stored together.")
        self.image_token_id = image_token_id
        self.engram_token_map = engram_token_map
        self.engram_compressed_vocab_size = engram_compressed_vocab_size
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)

    def build_engram_token_map(self) -> tuple[list[int], int]:
        """Return the stored normalized-token lookup, or build and retain it for `save_pretrained`."""
        if self.engram_token_map is None:
            self.engram_token_map, self.engram_compressed_vocab_size = build_engram_token_map(self.tokenizer)
        return self.engram_token_map, self.engram_compressed_vocab_size

    @auto_docstring
    def __call__(
        self,
        images: ImageInput | None = None,
        text: TextInput | list[TextInput] | None = None,
        **kwargs: Unpack[DeepseekV41ProcessorKwargs],
    ) -> BatchFeature:
        if text is None:
            raise ValueError("DeepseekV41Processor requires text containing one image-token placeholder per image.")
        output_kwargs = self._merge_kwargs(
            DeepseekV41ProcessorKwargs, tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs
        )
        text_kwargs = output_kwargs["text_kwargs"]
        image_kwargs = output_kwargs["images_kwargs"]
        return_tensors = text_kwargs.pop("return_tensors", "pt")
        image_return_tensors = image_kwargs.pop("return_tensors", return_tensors)
        if return_tensors != "pt" or image_return_tensors != "pt":
            raise ValueError("DeepseekV41Processor currently returns PyTorch tensors only.")

        texts = [text] if isinstance(text, str) else list(text)
        flat_images = [] if images is None else make_flat_list_of_images(images)
        image_inputs = (
            self.image_processor(flat_images, return_tensors=image_return_tensors, **image_kwargs)
            if flat_images
            else None
        )
        span_types = [] if image_inputs is None else list(image_inputs.pop("image_token_types"))

        tokenizer_kwargs = dict(text_kwargs)
        padding = tokenizer_kwargs.pop("padding", False)
        tokenized = self.tokenizer(texts, padding=False, return_tensors=None, **tokenizer_kwargs)
        expanded_ids, expanded_types = [], []
        image_index = 0
        for ids in tokenized["input_ids"]:
            row_ids, row_types = [], []
            for token_id in ids:
                if token_id != self.image_token_id:
                    row_ids.append(token_id)
                    row_types.append(TEXT_TOKEN_TYPE)
                    continue
                if image_index >= len(span_types):
                    raise ValueError("The text contains more image placeholders than supplied images.")
                types = span_types[image_index]
                image_index += 1
                row_ids.extend([self.image_token_id] * len(types))
                row_types.extend(types)
            expanded_ids.append(row_ids)
            expanded_types.append(row_types)
        if image_index != len(span_types):
            raise ValueError(f"Found {image_index} image placeholders for {len(span_types)} supplied images.")

        padded = self.tokenizer.pad(
            {"input_ids": expanded_ids}, padding=padding, return_attention_mask=True, return_tensors="pt"
        )
        sequence_length = padded["input_ids"].shape[1]
        padded_types = []
        for types in expanded_types:
            pad = [TEXT_TOKEN_TYPE] * (sequence_length - len(types))
            padded_types.append(pad + types if self.tokenizer.padding_side == "left" else types + pad)
        padded["token_types"] = torch.tensor(padded_types, dtype=torch.long)
        if image_inputs is not None:
            padded.update(image_inputs)
        return BatchFeature(data=dict(padded))

    @property
    def model_input_names(self) -> list[str]:
        image_names = [] if self.image_processor is None else self.image_processor.model_input_names
        return list(dict.fromkeys(self.tokenizer.model_input_names + image_names + ["token_types"]))


__all__ = ["DeepseekV41Processor"]
