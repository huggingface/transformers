# Copyright 2026 The HuggingFace Inc. team.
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
from dataclasses import replace

import torch
from torch import nn

from .requests import EncodedMedia, RequestState
from .utils import logger, stream_context


class _DecoderInputs(Exception):
    """Raised by a hook on the text decoder of a model to stop the forward pass there. Holds the decoder's inputs."""

    def __init__(self, inputs: dict) -> None:
        super().__init__()
        self.inputs = inputs


class EncoderCache:
    """Keeps what was encoded, by media hash, so the same images, videos or audios in another prompt are not encoded
    again. The embeddings of at most `max_tokens` tokens are kept, the least recently used go first."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self.num_tokens = 0
        # What was encoded, the most recently used last
        self.encoded_media: dict[int, EncodedMedia] = {}
        # What is left of the ones whose embeddings were dropped. It is small, and enough for a prompt whose media
        # tokens are already prefilled
        self.dropped_media: dict[int, EncodedMedia] = {}

    def get(self, media_hash: int, tokens: list[int], media_start: int, num_prefilled: int) -> EncodedMedia | None:
        """Returns what was encoded for the images, videos or audios of a prompt, if there is something and the
        prompt has the same tokens from its first to its last media token. `num_prefilled` is the number of tokens
        of the prompt that are already prefilled, which need no embeddings."""
        encoded = self.encoded_media.get(media_hash)
        if encoded is None:
            encoded = self.dropped_media.get(media_hash)
        if encoded is None:
            return None
        media_end = media_start + len(encoded.tokens)
        if tuple(tokens[media_start:media_end]) != encoded.tokens:
            return None
        if encoded.embeds is None and num_prefilled < media_end:
            return None
        if media_hash in self.encoded_media:
            # Back at the end, as the most recently used
            self.encoded_media[media_hash] = self.encoded_media.pop(media_hash)
        return encoded

    def add(self, media_hash: int, encoded: EncodedMedia) -> None:
        """Keeps what was encoded for some images, videos or audios, and drops the embeddings of older ones if there
        are too many."""
        self.dropped_media.pop(media_hash, None)
        previous = self.encoded_media.pop(media_hash, None)
        if previous is not None:
            self.num_tokens -= len(previous.tokens)
        self.encoded_media[media_hash] = encoded
        self.num_tokens += len(encoded.tokens)
        while self.num_tokens > self.max_tokens:
            oldest_hash = next(iter(self.encoded_media))
            oldest = self.encoded_media.pop(oldest_hash)
            self.num_tokens -= len(oldest.tokens)
            self.dropped_media[oldest_hash] = replace(oldest, embeds=None, position_ids=None, layer_embeds=None)
        # Without embeddings, much more of them can be kept: 65536
        while len(self.dropped_media) > 65536:
            del self.dropped_media[next(iter(self.dropped_media))]


class MultimodalEncoder:
    """Encodes the images, videos or audios of the requests. The model does it itself: its forward pass runs on the
    whole prompts and is stopped when it reaches the text decoder, whose inputs are what the prefill needs. A model
    that gives its text decoder anything else than embeddings, positions and visual features is not supported."""

    def __init__(self, model: nn.Module, encoder_cache: EncoderCache) -> None:
        self.model = model
        self.encoder_cache = encoder_cache
        # The ids of the tokens that stand for an image, a video or an audio. Nothing tells them apart from text
        # tokens before a prompt is encoded, so they are learned from the prompts encoded so far
        self.media_token_ids: set[int] = set()

    def get_media_starts(self, tokens: list[int]) -> list[int]:
        """Returns the index of the first token of each image, video or audio of a prompt: of each run of media
        tokens."""
        is_media_token = [token in self.media_token_ids for token in tokens]
        return [
            index
            for index in range(len(tokens))
            if is_media_token[index] and (index == 0 or not is_media_token[index - 1])
        ]

    def encode(
        self, states: list[RequestState], max_tokens: int, compute_stream: torch.cuda.Stream | None
    ) -> dict[str, Exception]:
        """Encodes the images, videos or audios of the requests that were not encoded yet, in batches of at most
        `max_tokens` tokens, unless the encoder cache has them. Returns the error of each request that could not be
        encoded."""
        new_states = []
        for state in states:
            multimodal = state.multimodal
            if multimodal.encoded is not None:  # ty:ignore[unresolved-attribute]
                continue
            tokens = state.initial_tokens
            media_starts = self.get_media_starts(tokens)
            encoded = None
            if media_starts:
                encoded = self.encoder_cache.get(multimodal.media_hash, tokens, media_starts[0], state.position_offset)  # ty:ignore[unresolved-attribute]
            if encoded is None:
                new_states.append(state)
            else:
                multimodal.set_encoded(encoded, media_starts)  # ty:ignore[unresolved-attribute]

        errors: dict[str, Exception] = {}
        # The embeddings are computed on the compute stream, where they are later read: another stream would not wait
        # for them
        with stream_context(compute_stream):
            for batch in self._group(new_states, max_tokens):
                errors.update(self._encode_batch(batch))
        return errors

    @staticmethod
    def _group(states: list[RequestState], max_tokens: int) -> list[list[RequestState]]:
        """Groups the prompts that one forward pass can encode: their inputs have the same names and the same shapes
        after the first dimension, so they can be joined. An input with a value per prompt token, like
        `mm_token_type_ids`, is padded as the tokens are, so it does not keep prompts of different lengths apart. A
        group holds at most `max_tokens` tokens, padding included."""
        groups: list[list[RequestState]] = []
        open_groups: dict[tuple, list[RequestState]] = {}
        for state in states:
            inputs = state.multimodal.inputs  # ty:ignore[unresolved-attribute]
            per_token_shape = (1, len(state.initial_tokens))
            key = tuple(
                (name, inputs[name].shape == per_token_shape or inputs[name].shape[1:], inputs[name].dtype)
                for name in sorted(inputs)
            )
            group = open_groups.get(key, [])
            longest = max(len(other.initial_tokens) for other in [*group, state])
            if not group or longest * (len(group) + 1) > max_tokens:
                group = []
                open_groups[key] = group
                groups.append(group)
            group.append(state)
        return groups

    def _encode_batch(self, states: list[RequestState]) -> dict[str, Exception]:
        """Encodes a batch of prompts. If it fails, each prompt is encoded alone, so that a faulty request does not
        fail the others."""
        try:
            model_inputs = self._get_model_inputs(states)
            decoder_inputs = self._run_until_decoder(model_inputs)
            self._store(states, model_inputs["input_ids"], decoder_inputs)
        except Exception as error:
            if len(states) == 1:
                return {states[0].request_id: error}
            errors = {}
            for state in states:
                errors.update(self._encode_batch([state]))
            return errors
        return {}

    def _get_model_inputs(self, states: list[RequestState]) -> dict[str, torch.Tensor]:
        """Returns what the model takes for a batch of prompts: their tokens, padded, and their other inputs, joined."""
        device = self.model.device  # ty:ignore[unresolved-attribute]
        lengths = [len(state.initial_tokens) for state in states]
        # Prompts are padded on the right with their first token, which is never an image, video or audio token
        input_ids = [
            state.initial_tokens + state.initial_tokens[:1] * (max(lengths) - length)
            for state, length in zip(states, lengths)
        ]
        model_inputs = {"input_ids": torch.tensor(input_ids, device=device)}
        model_inputs["attention_mask"] = (
            torch.arange(max(lengths), device=device)[None] < torch.tensor(lengths, device=device)[:, None]
        )
        for name in states[0].multimodal.inputs:  # ty:ignore[unresolved-attribute]
            # Each input goes to the device before they are joined: joining them first copies them once more
            values = [state.multimodal.inputs[name].to(device) for state in states]  # ty:ignore[unresolved-attribute]
            if values[0].shape == (1, lengths[0]):
                # One value per prompt token: padded on the right with zeros, as the tokens are padded
                values = [nn.functional.pad(value, (0, max(lengths) - value.shape[1])) for value in values]
            model_inputs[name] = torch.cat(values)
        return model_inputs

    @torch.no_grad()
    def _run_until_decoder(self, model_inputs: dict[str, torch.Tensor]) -> dict:
        """Runs the forward pass of the model up to its text decoder, and returns what the decoder was given."""

        def stop_at_decoder(module: nn.Module, args: tuple, kwargs: dict) -> None:
            raise _DecoderInputs(kwargs)

        decoder_inputs = None
        hook = self.model.get_decoder().register_forward_pre_hook(stop_at_decoder, with_kwargs=True)  # ty:ignore[call-non-callable]
        try:
            self.model(**model_inputs)
        except _DecoderInputs as stop:
            decoder_inputs = stop.inputs
        finally:
            hook.remove()
        if decoder_inputs is None or decoder_inputs.get("inputs_embeds") is None:
            raise ValueError(
                f"{self.model.__class__.__name__} does not compute the embeddings of a multimodal prompt."
            )
        return decoder_inputs

    @torch.no_grad()
    def _store(self, states: list[RequestState], input_ids: torch.Tensor, decoder_inputs: dict) -> None:
        """Gives each request of a batch its part of what the text decoder was given for the batch."""
        # Visual features for the first layers of the text decoder, one tensor per layer with a row per visual token
        visual_mask = decoder_inputs.pop("visual_pos_masks", None)
        visual_layer_embeds = decoder_inputs.pop("deepstack_visual_embeds", None)
        known_inputs = ("inputs_embeds", "position_ids", "attention_mask")
        unsupported_inputs = [
            name
            for name, value in decoder_inputs.items()
            if name not in known_inputs and isinstance(value, (torch.Tensor, list, tuple))
        ]
        if unsupported_inputs:
            raise ValueError(
                f"{self.model.__class__.__name__} gives {unsupported_inputs} to its text decoder for a multimodal prompt, "
                "which continuous batching does not support."
            )
        # Continuous batching attention is causal. Some models let the tokens of an image attend to each other in both
        # directions: their masks, which may be one per layer type, allow a token to attend to a later one
        attention_masks = decoder_inputs.get("attention_mask")
        if not isinstance(attention_masks, dict):
            attention_masks = {"": attention_masks}
        for attention_mask in attention_masks.values():
            if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 4:
                continue
            is_attended = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
            if is_attended.triu(diagonal=1).any():
                logger.warning_once(
                    f"{self.model.__class__.__name__} lets the tokens of an image attend to each other in both "
                    "directions. Continuous batching uses causal attention, so its outputs can differ from `generate`."
                )

        embeds = decoder_inputs["inputs_embeds"].to(self.model.dtype)  # ty:ignore[unresolved-attribute]
        # The media tokens of each prompt are the ones whose embedding is not the one of their token id
        text_embeds = self.model.get_input_embeddings()(input_ids)  # ty:ignore[call-non-callable]
        is_media_token = (embeds != text_embeds).any(dim=-1).cpu()
        position_ids = decoder_inputs.get("position_ids")
        # One row of positions per axis, for the models where the position of an image token has several axes
        if position_ids is not None and position_ids.ndim != 3:
            position_ids = None
        layer_embeds = None
        if visual_mask is not None and visual_layer_embeds is not None:
            layer_embeds = embeds.new_zeros((len(visual_layer_embeds), *embeds.shape))
            layer_embeds[:, visual_mask.to(embeds.device)] = torch.stack(list(visual_layer_embeds)).to(embeds)
        for index, state in enumerate(states):
            tokens = state.initial_tokens
            media_tokens = is_media_token[index, : len(tokens)].nonzero()[:, 0].tolist()
            self.media_token_ids.update(tokens[media_token] for media_token in media_tokens)
            media_start = media_tokens[0] if media_tokens else len(tokens)
            media_end = media_tokens[-1] + 1 if media_tokens else len(tokens)
            encoded = EncodedMedia(tuple(tokens[media_start:media_end]))
            encoded.embeds = embeds[index, media_start:media_end].clone()
            if position_ids is not None:
                # After the media tokens, the position of a text token is the same on every axis, and grows by one
                encoded.position_delta = int(position_ids[:, index, len(tokens) - 1].max()) - (len(tokens) - 1)
                encoded.position_ids = (position_ids[:, index, media_start:media_end] - media_start).to(torch.int32)
            if layer_embeds is not None:
                encoded.layer_embeds = layer_embeds[:, index, media_start:media_end].clone()

            state.multimodal.set_encoded(encoded, self.get_media_starts(tokens))  # ty:ignore[unresolved-attribute]
            self.encoder_cache.add(state.multimodal.media_hash, encoded)  # ty:ignore[unresolved-attribute]
