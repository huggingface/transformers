# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
"""Processor for the NemotronH Omni model (image + video + audio + text)."""

import math
from typing import Union

import numpy as np

from ...audio_utils import load_audio
from ...feature_extraction_utils import BatchFeature
from ...image_utils import ImageInput
from ...processing_utils import MultiModalData, ProcessingKwargs, ProcessorMixin, Unpack
from ...tokenization_utils_base import PreTokenizedInput, TextInput
from ...utils import auto_docstring, is_torch_available
from ...utils.deprecation import deprecate_attr
from ...video_utils import VideoInput


if is_torch_available():
    import torch


# Audio input type - file paths, numpy arrays, or torch tensors (or lists thereof).
AudioInput = Union[str, "np.ndarray", "torch.Tensor", list]


@auto_docstring
class NemotronH_Omni_Reasoning_V3Processor(ProcessorMixin):
    videos_kwargs = {"return_metadata": True}

    def __init__(
        self,
        image_processor=None,
        video_processor=None,
        tokenizer=None,
        feature_extractor=None,
        chat_template=None,
        audio_sampling_rate: int = 16000,
        audio_subsampling_factor: int = 8,
        audio_hop_length: int = 160,
        video_temporal_patch_dim: int = 2,
        **kwargs,
    ):
        r"""
        audio_sampling_rate (`int`, *optional*, defaults to 16000):
            Sampling rate, in Hz, the audio waveforms are expected to be at.
        audio_subsampling_factor (`int`, *optional*, defaults to 8):
            Factor by which the sound encoder subsamples the mel frames, used to size the audio
            placeholder run.
        audio_hop_length (`int`, *optional*, defaults to 160):
            Hop length, in samples, between consecutive mel frames.
        video_temporal_patch_dim (`int`, *optional*, defaults to 2):
            Number of frames collapsed into a single temporal patch by the model's video embedder.
        """
        self.video_temporal_patch_dim = video_temporal_patch_dim
        self.image_token = getattr(tokenizer, "image_token", "<image>")
        self.video_token = getattr(tokenizer, "video_token", "<video>")
        self.audio_token = getattr(tokenizer, "audio_token", "<so_embedding>")
        self.audio_start_token = "<so_start>"
        self.audio_end_token = "<so_end>"
        self.image_start_token = getattr(tokenizer, "image_start_token", "<img>")
        self.image_end_token = getattr(tokenizer, "image_end_token", "</img>")
        self.image_token_id = getattr(tokenizer, "image_token_id", tokenizer.convert_tokens_to_ids(self.image_token))
        self.video_token_id = getattr(tokenizer, "video_token_id", tokenizer.convert_tokens_to_ids(self.video_token))
        self.audio_token_id = getattr(tokenizer, "audio_token_id", tokenizer.convert_tokens_to_ids(self.audio_token))

        self.audio_sampling_rate = audio_sampling_rate
        self.audio_subsampling_factor = audio_subsampling_factor
        self.audio_hop_length = audio_hop_length

        super().__init__(image_processor, video_processor, tokenizer, feature_extractor, chat_template=chat_template)

    @auto_docstring
    def __call__(
        self,
        images: ImageInput = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | list[PreTokenizedInput] = None,
        videos: VideoInput = None,
        audio: AudioInput = None,
        **kwargs: Unpack[ProcessingKwargs],
    ) -> BatchFeature:
        output_kwargs = self._merge_kwargs(
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        image_inputs, videos_inputs, audio_inputs = {}, {}, {}

        if images is not None:
            image_inputs = self.image_processor(images=images, **output_kwargs["images_kwargs"])

        if videos is not None:
            videos_kwargs = {"temporal_patch_size": self.video_temporal_patch_dim, **output_kwargs["videos_kwargs"]}
            videos_inputs = self.video_processor(videos=videos, **videos_kwargs)

        audio_num_tokens = []
        if audio is not None:
            audio_features, audio_mask, audio_num_tokens = self._process_audio(
                audio, output_kwargs.get("audio_kwargs", {})
            )
            audio_inputs["input_features"] = audio_features
            if audio_mask is not None:
                audio_inputs["input_features_mask"] = audio_mask

        if not isinstance(text, list):
            text = [text]

        text = text.copy()  # below lines change text in-place
        images_replacements, videos_replacements, audio_replacements = [], [], []
        if images is not None:
            images_replacements = [
                self.replace_image_token(image_inputs, idx) for idx in range(len(image_inputs["image_grid_hw"]))
            ]
        if videos is not None:
            if len(text) != 1:
                raise ValueError(f"Videos are only supported with a single prompt, but got {len(text)} prompts.")
            videos_replacements = [
                self.replace_video_token(videos_inputs, idx)
                for idx in range(len(videos_inputs["pixel_values_videos"]))
            ]
        if audio is not None:
            audio_replacements = [
                self.replace_audio_token({"num_tokens": audio_num_tokens}, idx) for idx in range(len(audio_num_tokens))
            ]

        text, _ = self.get_text_with_replacements(
            text,
            images_replacements=images_replacements,
            videos_replacements=videos_replacements,
            audio_replacements=audio_replacements,
        )

        return_tensors = output_kwargs["text_kwargs"].pop("return_tensors", None)
        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        videos_inputs = {k: v for k, v in videos_inputs.items() if k in self.video_processor.model_input_names}
        output_data = {**text_inputs, **image_inputs, **videos_inputs}
        result = BatchFeature(data=output_data, tensor_type=return_tensors)

        for key, value in audio_inputs.items():
            result[key] = value

        return result

    def replace_image_token(self, image_inputs: dict, image_idx: int, **kwargs) -> str:
        grid_height, grid_width = image_inputs["image_grid_hw"][image_idx].tolist()
        merge_size = round(1 / self.image_processor.downsample_ratio)
        n_tokens = grid_height * grid_width // merge_size**2
        return self.image_start_token + self.image_token * n_tokens + self.image_end_token

    def replace_video_token(self, video_inputs: dict, video_idx: int, **kwargs) -> str:
        """Expand `<video>` into one `<img>...</img>` chunk per temporal patch (tubelet).

        Each chunk is labeled with the timestamps of the frames it packs, joined by " and "
        ("Frame" for the first frame in the tubelet, "frame" for the rest), taken from the
        `video_metadata` the video processor returns. The tokenizer has no real `<video>` token, so
        the chunks use the image token; the model tells image from video by which `pixel_values_*`
        argument was passed.

        Args:
            video_inputs (`dict`):
                A dictionary containing the processed video data, including the number of frames, metadata, and pixel
                values for all temporal groups.
            video_idx (`int`):
                The index of the specific video within the batch to process.

        Returns:
            `str`: A string containing newline-separated blocks, where each block consists of a label describing the
            frames in a temporal patch followed by the corresponding image tokens.
        """
        num_frames = int(video_inputs["num_frames"][video_idx])
        video_metadata = video_inputs["video_metadata"][video_idx]
        n_groups = video_inputs["pixel_values_videos"].shape[1]
        height, width = video_inputs["pixel_values_videos"].shape[-2:]
        patch_size, merge_size = self.video_processor.patch_size, round(1 / self.video_processor.downsample_ratio)
        tokens_per_tubelet = (height // patch_size) * (width // patch_size) // merge_size**2
        each_group = self.image_start_token + self.image_token * tokens_per_tubelet + self.image_end_token

        temporal_patch_dim = self.video_temporal_patch_dim

        source_fps = video_metadata.fps or None
        frames_indices = video_metadata.frames_indices
        if source_fps is not None:
            frame_duration_ms = int(1000.0 / source_fps)

        frame_labels = []
        for group in range(n_groups):
            parts = []
            for offset in range(temporal_patch_dim):
                frame_index = group * temporal_patch_dim + offset
                if frame_index >= num_frames:
                    break  # last group may be short
                prefix = "Frame" if offset == 0 else "frame"
                if source_fps is not None and frames_indices is not None and frame_index < len(frames_indices):
                    ts = int(frames_indices[frame_index]) * frame_duration_ms / 1000.0
                    parts.append(f"{prefix} {frame_index + 1} sampled at {ts:.2f} seconds")
                elif source_fps is not None:
                    ts = frame_index / source_fps
                    parts.append(f"{prefix} {frame_index + 1} sampled at {ts:.2f} seconds")
                else:
                    parts.append(f"{prefix} {frame_index + 1}")
            frame_labels.append(" and ".join(parts) + ": ")

        return "\n".join(label + each_group for label in frame_labels)

    def replace_audio_token(self, audio_inputs: dict, audio_idx: int, **kwargs) -> str:
        num_tokens = audio_inputs["num_tokens"]
        n_tokens = int(num_tokens[audio_idx]) if audio_idx < len(num_tokens) else 1
        return self.audio_start_token + self.audio_token * n_tokens + self.audio_end_token

    def _process_audio(self, audio: AudioInput, audio_kwargs: dict) -> tuple:
        """Extract mel features from the clip(s) and estimate the number of audio embedding tokens."""
        sampling_rate = audio_kwargs.get("sampling_rate", self.audio_sampling_rate)

        if not isinstance(audio, list):
            audio = [audio]

        audio_clips = []
        num_tokens = []
        for audio_item in audio:
            if isinstance(audio_item, str):
                waveform = load_audio(audio_item, sampling_rate=sampling_rate)
            elif is_torch_available() and isinstance(audio_item, torch.Tensor):
                waveform = audio_item.numpy() if audio_item.dim() == 1 else audio_item.squeeze().numpy()
            elif isinstance(audio_item, np.ndarray):
                waveform = audio_item.squeeze() if audio_item.ndim > 1 else audio_item
            else:
                raise ValueError(f"Unsupported audio type: {type(audio_item)}")

            audio_clips.append(waveform)
            n_tokens = self._estimate_audio_num_embeddings(len(waveform))
            num_tokens.append(max(1, n_tokens))

        features = self.feature_extractor(audio_clips, sampling_rate=sampling_rate, return_tensors="pt")
        return features.input_features, features.get("attention_mask", None), num_tokens

    def _estimate_audio_num_embeddings(self, audio_length_samples: int) -> int:
        """Predict the number of `<so_embedding>` tokens the sound encoder emits for a raw clip.

        Mirrors `ParakeetFeatureExtractor` (center-padded STFT -> ``1 + L // hop`` mel frames)
        followed by the encoder's conv-subsampling (``log2(subsampling_factor)`` stride-2 stages).
        """
        n_frames = 1 + audio_length_samples // self.audio_hop_length
        kernel_size = getattr(self, "audio_subsampling_conv_kernel_size", 3)
        stride = getattr(self, "audio_subsampling_conv_stride", 2)
        num_layers = int(math.log2(self.audio_subsampling_factor))
        all_paddings = (kernel_size - 1) // 2 * 2
        add_pad = all_paddings - kernel_size
        length = n_frames
        for _ in range(num_layers):
            length = (length + add_pad) // stride + 1
        return length

    def _get_num_multimodal_tokens(self, image_sizes=None, **kwargs):
        """
        Computes the number of placeholder tokens needed for multimodal inputs with the given sizes.

        Args:
            image_sizes (`list[list[int]]`, *optional*):
                The input sizes formatted as (height, width) per each image.

        Returns:
            `MultiModalData`: A `MultiModalData` object holding number of tokens per each of the provided
            input modalities, along with other useful data.
        """

        vision_data = {}
        if image_sizes is not None:
            images_kwargs = self.image_processor._merge_and_standardize_kwargs(
                **self._merge_kwargs(**kwargs)["images_kwargs"]
            )
            merge_size = round(1 / images_kwargs["downsample_ratio"])

            num_image_patches = [
                self.image_processor.get_number_of_image_patches(*image_size, images_kwargs, len(image_sizes))
                for image_size in image_sizes
            ]
            num_image_tokens = [num_patches // merge_size**2 for num_patches in num_image_patches]
            vision_data.update({"num_image_tokens": num_image_tokens, "num_image_patches": num_image_patches})

        return MultiModalData(**vision_data)

    def batch_decode(self, *args, **kwargs):
        """Forward to the tokenizer's [`~PreTrainedTokenizer.batch_decode`].

        Returns:
            `list[str]`: A list of decoded strings from the tokenizer's batch_decode method.
        """
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """Forward to the tokenizer's [`~PreTrainedTokenizer.decode`].

        Returns:
            `str`: The decoded text from the tokenizer, which is a string.
        """
        return self.tokenizer.decode(*args, **kwargs)

    def post_process_image_text_to_text(
        self, generated_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=False, **kwargs
    ):
        """Decode the model's generated token ids into text.

        Args:
            generated_outputs (`Union[list, BatchFeature]`):
                The generated outputs containing token ids to be decoded into text.
            skip_special_tokens (`bool`, *optional*, defaults to `True`):
                If True, special tokens are skipped during decoding.
            clean_up_tokenization_spaces (`bool`, *optional*, defaults to `False`):
                If True, extra spaces around punctuation and at the end of the string are removed.

        Returns:
            `list[str]`: A list of strings representing the decoded text from the generated token ids.
        """
        return self.tokenizer.batch_decode(
            generated_outputs,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs,
        )


__getattr__ = deprecate_attr(
    __name__, rename={"NemotronH_Omni_Reasoning_V3ProcessorKwargs": (ProcessingKwargs, "5.29.0")}
)

__all__ = ["NemotronH_Omni_Reasoning_V3Processor"]
