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
"""LLaVA-OneVision-2 multimodal processor."""

import re

import numpy as np

from ...processing_utils import _UNMARKED, ProcessorMixin
from ...utils import auto_docstring, to_numpy
from ...video_processing_utils import VideoProcessorMixin


@auto_docstring
class LlavaOnevision2Processor(ProcessorMixin):
    def __init__(self, image_processor=None, tokenizer=None, video_processor=None, chat_template=None, **kwargs):
        self.image_token = "<|image_pad|>"
        self.video_token = "<|video_pad|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        super().__init__(image_processor, tokenizer, video_processor, chat_template=chat_template)

    @staticmethod
    def get_possibly_dynamic_module(module_name):
        # The top-level export of VideoProcessorMixin is gated by torchvision.
        if module_name == "VideoProcessorMixin":
            return VideoProcessorMixin
        return ProcessorMixin.get_possibly_dynamic_module(module_name)

    def get_text_with_replacements(self, text, images_replacements=(), videos_replacements=(), audio_replacements=()):
        if not videos_replacements:
            return super().get_text_with_replacements(
                text, images_replacements, videos_replacements, audio_replacements
            )

        # Frame replacements already contain their own vision boundaries.
        wrapper = f"<|vision_start|>{self.video_token}<|vision_end|>"
        pattern = re.compile(_UNMARKED + re.escape(wrapper))
        wrapper_starts = [{match.start() for match in pattern.finditer(sample)} for sample in text]
        text = [pattern.sub(self.video_token, sample) for sample in text]
        text, batch_offsets = super().get_text_with_replacements(
            text, images_replacements, videos_replacements, audio_replacements
        )

        # Keep replacement offsets relative to the original chat template text.
        wrapper_length = len(wrapper) - len(self.video_token)
        for starts, offsets in zip(wrapper_starts, batch_offsets):
            shift = 0
            for offset in offsets:
                start, end = offset["span"]
                start += shift
                end += shift
                if start in starts:
                    end += wrapper_length
                    shift += wrapper_length
                    offset["text"] = wrapper
                offset["span"] = (start, end)
        return text, batch_offsets

    @property
    def model_input_names(self):
        return ["patch_positions_videos" if name == "patch_positions" else name for name in super().model_input_names]

    def replace_image_token(self, image_inputs, image_idx, **kwargs):
        merge_size = kwargs.get("merge_size", self.image_processor.merge_size)
        count = int(to_numpy(image_inputs["image_grid_thw"][image_idx]).prod()) // merge_size**2
        return self.image_token * count

    def _process_videos(self, videos, **kwargs):
        outputs = self.video_processor(videos, **kwargs)
        grids = to_numpy(outputs["video_grid_thw"])
        outputs["patch_positions_videos"] = outputs.pop("patch_positions")
        coordinates = to_numpy(outputs["patch_positions_videos"])
        is_codec = outputs.pop("is_codec", False)
        separator = "\n" if is_codec else ""
        replacements, offset = [], 0
        for grid, times in zip(grids, outputs.pop("frame_timestamps")):
            time, height, width = grid.tolist()
            end = offset + time * height * width
            if is_codec:
                frame_ids = coordinates[offset:end, 0]
                starts = np.flatnonzero(np.diff(frame_ids, prepend=-1))
                counts = np.diff(starts, append=frame_ids.size)
                runs = [
                    (value.item() / times, count.item() // self.video_processor.merge_size**2)
                    for value, count in zip(frame_ids[starts], counts)
                    if value >= 0
                ]
            else:
                runs = [(timestamp, height * width // self.video_processor.merge_size**2) for timestamp in times]
            replacement = separator.join(
                f"<{timestamp:.1f} seconds><|vision_start|>{self.video_token * count}<|vision_end|>"
                for timestamp, count in runs
            )
            replacements.append(replacement + separator)
            offset = end

        if not is_codec:
            # Keep sampled frames in separate attention segments.
            frame_grids = np.repeat(grids, grids[:, 0], axis=0)
            frame_grids[:, 0] = 1
            outputs["video_grid_thw"] = frame_grids
            outputs.convert_to_tensors(kwargs.get("return_tensors"))
        return outputs, replacements


__all__ = ["LlavaOnevision2Processor"]
