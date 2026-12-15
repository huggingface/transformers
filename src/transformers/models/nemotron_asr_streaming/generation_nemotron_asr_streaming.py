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

from types import GeneratorType

import torch

from ...generation import GenerationMixin
from ...models.parakeet.generation_parakeet import (
    ParakeetRNNTDecoderCache,
    ParakeetRNNTGenerateOutput,
    ParakeetRNNTGenerationMixin,
)
from ...utils.deprecation import deprecate_kwarg


class NemotronAsrStreamingRNNTDecoderCache(ParakeetRNNTDecoderCache): ...


class NemotronAsrStreamingGenerateOutput(ParakeetRNNTGenerateOutput): ...


class NemotronAsrStreamingGenerationMixin(ParakeetRNNTGenerationMixin):
    """Generation mixin for NemotronAsrStreaming RNN-T models.

    Inherits the shared transducer machinery from [`ParakeetRNNTGenerationMixin`] (encoder frame tracking,
    decoder cache preparation, encoder-exhaustion stopping, per-step durations and output-buffer sizing) and
    extends it with cache-aware ``chunked_limited`` streaming: ``input_features`` may be a generator of mel
    chunks, which are encoded incrementally and appended to the encoder frame buffer as the decoder consumes it.
    """

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, *args, **kwargs):
        model_kwargs = super()._update_model_kwargs_for_generation(outputs, model_kwargs, *args, **kwargs)

        if not getattr(self, "_streaming", False):
            return model_kwargs

        generator = model_kwargs.get("input_features_generator")
        if not self._stream_exhausted and bool(
            (model_kwargs["encoder_frame_idxs"] >= model_kwargs["encoder_valid_lengths"]).all()
        ):
            try:
                chunk = next(generator)
            except StopIteration:
                self._stream_exhausted = True
            else:
                chunk = chunk.to(device=self.device, dtype=self.dtype)
                self._validate_stream_chunk(chunk, is_first_chunk=False)
                chunk_outputs = self.get_audio_features(
                    input_features=chunk,
                    cache=model_kwargs["encoder_cache"],
                    padding_cache=model_kwargs["padding_cache"],
                    num_lookahead_tokens=self._streaming_num_lookahead_tokens,
                    use_cache=True,
                    output_attention_mask=False,
                )
                pooler = chunk_outputs.pooler_output
                encoder_outputs = model_kwargs["encoder_outputs"]
                encoder_outputs.pooler_output = torch.cat(
                    [encoder_outputs.pooler_output, pooler.to(encoder_outputs.pooler_output.device)], dim=1
                )
                model_kwargs["encoder_valid_lengths"] = model_kwargs["encoder_valid_lengths"] + pooler.shape[1]

        # Recompute exhaustion now that the buffer may have grown (drives the inherited EncoderExhaustedCriteria).
        self._encoder_finished = model_kwargs["encoder_frame_idxs"] >= model_kwargs["encoder_valid_lengths"]
        return model_kwargs

    def _prepare_generated_length(
        self,
        generation_config,
        has_default_max_length,
        has_default_min_length,
        model_input_name,
        input_ids_length,
        inputs_tensor,
    ):
        # When the user hasn't explicitly set max_length/max_new_tokens, size the output buffer. The actual
        # stopping is handled by the encoder-exhaustion stopping criteria; this just sizes the buffer generously.
        if has_default_max_length and generation_config.max_new_tokens is None:
            if getattr(self, "_streaming", False):
                # Streaming: total audio length is unknown, so the buffer can't be derived from the input.
                generation_config.max_length = int(1e9)
                has_default_max_length = False  # prevent super() from overwriting
        return super()._prepare_generated_length(
            generation_config,
            has_default_max_length,
            has_default_min_length,
            model_input_name,
            input_ids_length,
            inputs_tensor,
        )

    def _required_stream_chunk_frames(self, is_first_chunk: bool) -> int:
        """
        The exact number of mel frames a streaming chunk must carry, given the attention right context.

        For `chunked_limited` cache-aware streaming (NeMo `setup_streaming_params`, with the FastConformer
        subsampling `get_sampling_frames() == [1, subsampling_factor]`):

        - first chunk:      `1 + subsampling_factor * num_lookahead_tokens`
        - subsequent chunk: `subsampling_factor * (num_lookahead_tokens + 1)`

        e.g. for `num_lookahead_tokens == 6` and `subsampling_factor == 8`: 49 then 56 mel frames.
        """
        subsampling_factor = self.config.encoder_config.subsampling_factor
        right = self._streaming_num_lookahead_tokens
        if is_first_chunk:
            return 1 + subsampling_factor * right
        return subsampling_factor * (right + 1)

    def _validate_stream_chunk(self, chunk, is_first_chunk: bool):
        """
        Check a streaming mel chunk has exactly the size required by the attention right context.

        Cache-aware `chunked_limited` streaming consumes fixed-size chunks; a chunk of any other length
        (including a short final chunk) is an error. Pad the final chunk to the required length if needed.
        """
        required = self._required_stream_chunk_frames(is_first_chunk)
        n_frames = chunk.shape[1]
        if n_frames != required:
            which = "first" if is_first_chunk else "subsequent"
            raise ValueError(
                f"Streaming {which} chunk has {n_frames} mel frames but num_lookahead_tokens="
                f"{self._streaming_num_lookahead_tokens} requires exactly {required} "
                f"(first chunk = 1 + subsampling_factor * right, subsequent = subsampling_factor * "
                f"(right + 1)). Pad the final chunk to the required length if needed."
            )

    def _prepare_model_inputs(self, inputs=None, bos_token_id=None, model_kwargs=None):
        input_features = inputs if inputs is not None else (model_kwargs or {}).get("input_features")

        if isinstance(input_features, GeneratorType):
            model_kwargs = model_kwargs or {}
            generator = input_features
            try:
                first_chunk = next(generator)
            except StopIteration as e:
                raise ValueError("The `input_features` generator did not yield any chunk.") from e
            first_chunk = first_chunk.to(device=self.device, dtype=self.dtype)
            self._validate_stream_chunk(first_chunk, is_first_chunk=True)

            model_kwargs.pop("input_features", None)
            model_kwargs["input_features_generator"] = generator
            return first_chunk, "input_features", model_kwargs

        # Offline: encode the full mel spectrogram up front. Delegate to Parakeet's shared implementation.
        return super()._prepare_model_inputs(inputs, bos_token_id, model_kwargs)

    def _maybe_prepare_encoder_kwargs_for_generation(
        self, inputs_tensor, model_kwargs, model_input_name, generation_config
    ):
        from .modeling_nemotron_asr_streaming import NemotronAsrStreamingEncoderModelOutput

        if not getattr(self, "_streaming", False):
            return super()._maybe_prepare_encoder_kwargs_for_generation(
                inputs_tensor, model_kwargs, model_input_name, generation_config
            )

        first_chunk = inputs_tensor
        batch_size = first_chunk.shape[0]
        outputs = self(
            input_features=first_chunk,
            decoder_input_ids=first_chunk.new_full((batch_size, 1), self.config.blank_token_id, dtype=torch.long),
            num_lookahead_tokens=self._streaming_num_lookahead_tokens,
            use_cache=True,
            output_attention_mask=False,
        )

        model_kwargs["encoder_cache"] = outputs.encoder_cache
        model_kwargs["padding_cache"] = outputs.padding_cache
        model_kwargs["encoder_outputs"] = NemotronAsrStreamingEncoderModelOutput(pooler_output=outputs.pooler_output)
        model_kwargs["encoder_valid_lengths"] = torch.full(
            (batch_size,), outputs.pooler_output.shape[1], dtype=torch.long, device=self.device
        )
        model_kwargs["encoder_frame_idxs"] = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        return model_kwargs

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        model_kwargs["decoder_cache"] = NemotronAsrStreamingRNNTDecoderCache(self.config)

    def prepare_inputs_for_generation(self, input_ids, *args, **kwargs):
        from .modeling_nemotron_asr_streaming import NemotronAsrStreamingEncoderModelOutput

        # Bypass ParakeetRNNTGenerationMixin's `prepare_inputs_for_generation` (it would build a
        # `ParakeetEncoderModelOutput`, which `NemotronAsrStreamingForRNNT.forward` does not recognize via isinstance
        # and would mangle into `pooler_output=None`). Go straight to the base GenerationMixin and select the
        # current encoder frame into a `NemotronAsrStreamingEncoderModelOutput`.
        model_inputs = GenerationMixin.prepare_inputs_for_generation(self, input_ids, *args, **kwargs)
        encoder_frame_idxs = model_inputs.pop("encoder_frame_idxs").to(
            model_inputs["encoder_outputs"].pooler_output.device
        )

        pooler_output = model_inputs["encoder_outputs"].pooler_output
        batch_size, max_encoder_len = pooler_output.shape[0], pooler_output.shape[1]
        encoder_frame_idxs = encoder_frame_idxs.clamp(max=max_encoder_len - 1)
        model_inputs["encoder_outputs"] = NemotronAsrStreamingEncoderModelOutput(
            pooler_output=pooler_output[torch.arange(batch_size), encoder_frame_idxs, None],
        )

        return model_inputs

    @deprecate_kwarg("past_key_values", "6.0.0", new_name="cache")
    @deprecate_kwarg("cache_params", "6.0.0", new_name="cache")
    def generate(self, inputs=None, generation_config=None, **kwargs):
        """
        Generate transcriptions for audio input using a Nemotron Asr Streaming RNN-T model, supporting both offline
        full-spectrogram inputs and streaming mel chunk generators.

        Args:
            inputs (`Union[torch.Tensor, GeneratorType]`, *optional*):
                The audio features to process; if this is a generator of mel chunks, the method enables streaming mode
                where chunks are encoded incrementally as the decoder consumes them.
            generation_config (`GenerationConfig`, *optional*):
                Configuration settings for the generation process, such as maximum length or stopping criteria.

        Returns:
            `NemotronAsrStreamingGenerateOutput`: A `NemotronAsrStreamingGenerateOutput` object containing the
            generated token sequences and their corresponding per-step durations.
        """
        input_features = kwargs.get("input_features", inputs)
        self._streaming = isinstance(input_features, GeneratorType)
        if self._streaming:
            self._stream_exhausted = False
            num_lookahead_tokens = kwargs.pop("num_lookahead_tokens", None)
            if num_lookahead_tokens is None:
                raise ValueError(
                    "Streaming `generate` (when `input_features` is a generator of mel chunks) requires "
                    "`num_lookahead_tokens`: it must be passed explicitly. It must match the right attention context "
                    "used to size the chunks (e.g. `processor.set_num_lookahead_tokens(...)`, then pass the same "
                    "`num_lookahead_tokens=...` here)."
                )
            self._streaming_num_lookahead_tokens = num_lookahead_tokens
        try:
            # Parakeet's generate() runs the decoding loop and assembles sequences + per-step durations.
            outputs = super().generate(inputs=inputs, generation_config=generation_config, **kwargs)
        finally:
            for attr in ("_streaming", "_stream_exhausted", "_streaming_num_lookahead_tokens"):
                if hasattr(self, attr):
                    delattr(self, attr)

        if isinstance(outputs, ParakeetRNNTGenerateOutput):
            return NemotronAsrStreamingGenerateOutput(sequences=outputs.sequences, durations=outputs.durations)
        return NemotronAsrStreamingGenerateOutput(sequences=outputs)
