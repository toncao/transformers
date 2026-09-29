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
"""Faithful image preprocessing for DeepSeek-V4.1-Flash."""

import math

import numpy as np
import torch
from PIL import ImageOps

from ...image_processing_utils import BaseImageProcessor, BatchFeature
from ...image_utils import ImageInput, load_image, make_flat_list_of_images
from ...utils import auto_docstring


IMAGE_START_TOKEN_TYPE = 0
IMAGE_TOKEN_TYPE = 1
IMAGE_NEW_LINE_TOKEN_TYPE = 2
IMAGE_END_TOKEN_TYPE = 3


def deepseek_v41_llm_grid(height: int, width: int, patch_size: int, downsample_ratio: int) -> tuple[int, int]:
    return math.ceil((height // patch_size) / downsample_ratio), math.ceil((width // patch_size) / downsample_ratio)


def deepseek_v41_num_image_tokens(height: int, width: int) -> int:
    return height * (width + 1) + 2


def deepseek_v41_solve_resize(
    height: int, width: int, patch_size: int, downsample_ratio: int, max_image_tokens: int
) -> tuple[int, int]:
    ratio = height / width
    max_width = math.sqrt((max_image_tokens - 2) / ratio + 0.25) - 0.5
    max_height = max_width * ratio
    cell = patch_size * downsample_ratio
    if max_width < 1.0:
        return (max_image_tokens - 2) // 2 * cell, cell
    if max_height < 1.0:
        return cell, (max_image_tokens - 3) * cell
    scale = min(math.floor(max_width) * cell / width, math.floor(max_height) * cell / height)
    return math.floor(height * scale / patch_size) * patch_size, math.floor(width * scale / patch_size) * patch_size


def deepseek_v41_image_token_types(height: int, width: int) -> list[int]:
    return (
        [IMAGE_START_TOKEN_TYPE]
        + ([IMAGE_TOKEN_TYPE] * width + [IMAGE_NEW_LINE_TOKEN_TYPE]) * height
        + [IMAGE_END_TOKEN_TYPE]
    )


@auto_docstring
class DeepseekV41ImageProcessor(BaseImageProcessor):
    """Resize, grey-pad, normalize, and patchify images exactly as the native V4.1 processor."""

    model_input_names = ["pixel_values", "image_grid_hw"]

    def __init__(
        self,
        patch_size: int = 14,
        downsample_ratio: int = 3,
        max_image_tokens: int = 1024,
        min_pixels: int = 295936,
        max_wh_ratio: int | None = None,
        **kwargs,
    ):
        r"""
        patch_size (`int`):
            Side length in pixels of one square vision patch.
        downsample_ratio (`int`):
            Side length of the square patch block folded into one language-model token.
        max_image_tokens (`int`):
            Maximum number of language-model tokens produced for one image.
        min_pixels (`int`):
            Minimum resized image area in pixels.
        max_wh_ratio (`int`, *optional*):
            Optional upper bound on the resized width-to-height ratio.
        """
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.downsample_ratio = downsample_ratio
        self.max_image_tokens = max_image_tokens
        self.min_pixels = min_pixels
        self.max_wh_ratio = max_wh_ratio

    def _resize_plan(self, width: int, height: int) -> tuple[int, int, int, int]:
        if self.max_wh_ratio is not None and width > height * self.max_wh_ratio:
            width = int(height * self.max_wh_ratio)
        if 0 < width * height < self.min_pixels:
            scale = math.sqrt(self.min_pixels / (width * height))
            width, height = int(width * scale), int(height * scale)
        best_width = math.ceil(width / self.patch_size) * self.patch_size
        best_height = math.ceil(height / self.patch_size) * self.patch_size
        llm_h, llm_w = deepseek_v41_llm_grid(best_height, best_width, self.patch_size, self.downsample_ratio)
        if deepseek_v41_num_image_tokens(llm_h, llm_w) > self.max_image_tokens:
            best_height, best_width = deepseek_v41_solve_resize(
                height, width, self.patch_size, self.downsample_ratio, self.max_image_tokens
            )
            llm_h, llm_w = deepseek_v41_llm_grid(best_height, best_width, self.patch_size, self.downsample_ratio)
        return best_height, best_width, llm_h, llm_w

    def preprocess(self, images: ImageInput, return_tensors: str | None = "pt", **kwargs) -> BatchFeature:
        if return_tensors not in (None, "pt"):
            raise ValueError("DeepseekV41ImageProcessor currently returns PyTorch tensors only.")
        images = make_flat_list_of_images(images)
        patches, grids, token_types = [], [], []
        for image_input in images:
            image = load_image(image_input).convert("RGB")
            best_h, best_w, llm_h, llm_w = self._resize_plan(image.width, image.height)
            if self.max_wh_ratio is not None and image.width >= self.max_wh_ratio * image.height:
                image = image.resize((best_w, best_h))
            else:
                image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))
            values = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1) / 255.0
            values = ((values - 0.5) / 0.5).to(torch.bfloat16)
            vit_h, vit_w = best_h // self.patch_size, best_w // self.patch_size
            values = values.reshape(3, vit_h, self.patch_size, vit_w, self.patch_size)
            values = values.permute(1, 3, 0, 2, 4).reshape(-1, 3, self.patch_size, self.patch_size)
            patches.append(values)
            grids.append((vit_h, vit_w))
            token_types.append(deepseek_v41_image_token_types(llm_h, llm_w))
        data = {
            "pixel_values": torch.cat(patches, dim=0)
            if patches
            else torch.empty(0, 3, self.patch_size, self.patch_size),
            "image_grid_hw": torch.tensor(grids, dtype=torch.long),
            "image_token_types": token_types,
        }
        return BatchFeature(data=data)


__all__ = ["DeepseekV41ImageProcessor"]
