# Copyright 2026 the HuggingFace Team. All rights reserved.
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

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from ...generation import GenerateDecoderOnlyOutput, GenerationConfig, GenerationMixin, GenerationMode
from ...generation.logits_process import LogitsProcessor, LogitsProcessorList
from ...utils import ModelOutput, auto_docstring


def is_patch_token(input_ids: torch.Tensor, config) -> torch.Tensor:
    """Whether each token is a patch token: `<|POINT_PATCH|>` or `<|CENTER_PATCH|>`."""
    return (input_ids == config.point_patch_id) | (input_ids == config.center_patch_id)


@dataclass
class Molmo3GroundingOutput(ModelOutput):
    r"""
    The grounding of one generated sequence.

    Args:
        point_indices (`list[torch.LongTensor]`):
            One `(pooled_patch_index, subpatch_index, location)` tensor of shape `(3,)` per generated point, with the
            same indexing as `grounding_indices`.
        mask_indices (`list[torch.LongTensor]`):
            The pooled_patch_index of the pooled patch each generated segmentation mask is anchored on, as a 0-dim
            tensor.
        mask_scores (`list[torch.Tensor]`):
            One `(num_image_tokens, num_subpatches, subpatch_location_size**2)` tensor of mask probabilities per generated
            segmentation mask (`-1` where nothing can be selected). Each image token has `num_subpatches` slots for ViT
            patches. Each subpatch contains a square grid of locations with side length `subpatch_location_size`.
        grounding_end_prob (`torch.Tensor`, *optional*):
            Softmax probability, as a 0-dim tensor, that the grounding head assigns to ending the current sequence of
            points or masks before selecting another image patch. Recorded once per generated sequence, at the first
            `<|POINT_PATCH|>`, before the patch selection rules are applied. `None` until it is processed.
    """

    point_indices: list[torch.LongTensor]
    mask_indices: list[torch.LongTensor] | None = None
    mask_scores: list[torch.Tensor] | None = None
    grounding_end_prob: torch.Tensor | None = None


@auto_docstring(
    custom_intro="""
    Outputs of [`Molmo3ForConditionalGeneration.generate`] with `return_dict_in_generate=True`.
    """
)
@dataclass
class Molmo3GenerateOutput(GenerateDecoderOnlyOutput):
    r"""
    grounding (`list[Molmo3GroundingOutput]`, *optional*):
        The grounding of each sequence, which [`Molmo3Processor.post_process_grounding`] turns into
        coordinates and masks.
    """

    grounding: list[Molmo3GroundingOutput] | None = None


@dataclass
class Molmo3GroundingImageEncoderOutput(ModelOutput):
    r"""
    Image-side tensors of the grounding head, computed once at prefill and reused by every decoding step.

    A pooled patch is the adapter output for one image token of the input sequence. A subpatch is a ViT patch before
    pooling with the adapter. A location indexes a cell in the square grid within a subpatch. Its side length is `subpatch_location_size`.

    Args:
        pooled_patch_keys (`torch.Tensor` of shape `(batch_size, num_pooled_patches, point_query_dims[0])`):
            Keys of the pooled patches of each sequence, zero for padding.
        subpatch_keys (`torch.Tensor` of shape `(batch_size, num_pooled_patches, num_subpatches, point_query_dims[1])`):
            Keys of the subpatches of each pooled patch.
        location_keys (`torch.Tensor` of shape `(batch_size, num_pooled_patches, num_subpatches, subpatch_location_size**2, point_query_dims[2])`):
            Keys of the locations within each subpatch.
        pointable_mask (`torch.Tensor` of shape `(batch_size, num_pooled_patches, num_subpatches)`):
            True for subpatches of the high-resolution pooled patches that can be pointed at.
        pooled_patch_features (`torch.Tensor` of shape `(num_image_tokens, hidden_size)`):
            Features of the pooled patches of all sequences, concatenated.
        subpatch_features (`torch.Tensor` of shape `(batch_size, num_pooled_patches, num_subpatches, subpatch_hidden_size)`):
            Features of the subpatches of each pooled patch.
        pooled_patch_offsets (`torch.Tensor` of shape `(batch_size,)`):
            Index in `pooled_patch_features` of the first pooled patch of each sequence.
        pooled_patch_position_embeddings (`tuple[torch.Tensor, torch.Tensor]`):
            Rotary cosines and sines for the pooled patches, each of shape
            `(batch_size, num_pooled_patches, point_query_dims[0])`, reused to rotate grounding queries.
        token_pooling (`torch.Tensor` of shape `(batch_size, num_pooled_patches, num_subpatches)`):
            Index into the flattened ViT patches of each subpatch, `-1` for padding.
        diffusion_weights (`torch.Tensor` of shape `(num_patch_grids, 8, grid * subpatch_location_size, grid * subpatch_location_size)`):
            Edge weights between neighboring mask locations, one grid per vision encoder input.
    """

    pooled_patch_keys: torch.Tensor | None = None
    subpatch_keys: torch.Tensor | None = None
    location_keys: torch.Tensor | None = None
    pointable_mask: torch.Tensor | None = None
    pooled_patch_features: torch.Tensor | None = None
    subpatch_features: torch.Tensor | None = None
    pooled_patch_offsets: torch.Tensor | None = None
    pooled_patch_position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None
    token_pooling: torch.Tensor | None = None
    diffusion_weights: torch.Tensor | None = None


class Molmo3GroundingState:
    r"""
    Per-generation pointing and segmentation state, created by [`Molmo3ForConditionalGeneration.generate`], reset at
    prefill with the image side of the grounding head, and updated in place by [`Molmo3GroundingState.update`] after each
    generation step. [`Molmo3GroundingLogitsProcessor`] reads it to constrain the next token.

    Args:
        image_encoder_output (`Molmo3GroundingImageEncoderOutput`, *optional*):
            The image-side tensors of the grounding head, built at prefill. `None` before it.
        pooled_patch_index (`torch.LongTensor` of shape `(batch_size,)`):
            Index of the pooled patch selected by the last patch token (`<|POINT_PATCH|>` or `<|CENTER_PATCH|>`) of
            each sequence.
        subpatch_index (`torch.LongTensor` of shape `(batch_size,)`):
            Slot of the subpatch selected at the last `<|POINT_SUBPATCH|>`, in the pooling window of
            `pooled_patch_index`.
        rotate_by (`torch.LongTensor` of shape `(batch_size,)`):
            Pooled patch to whose rotary position the next pooled patch query is rotated: the pooled patch of the
            previous point of the list (center points excluded), `0` at the start of a list.
        pooled_patch_resolved (`torch.BoolTensor` of shape `(batch_size,)`):
            Whether the last patch token selected a pooled patch, rather than ending the list. Only a resolved
            selection is fed back into the embeddings.
        point_list_started (`torch.BoolTensor` of shape `(batch_size,)`):
            Whether the current `<|POINT_PATCH|>` list of each sequence (of points, or of masks anchored by
            `<|POINT_PATCH|><|SEG_MASK|>`) has selected at least one pooled patch. A `<|POINT_PATCH|>` sets it to
            whether it selected a pooled patch, rather than ending the list. It only picks how the next
            `<|POINT_PATCH|>` can end the list: inside a list, by plain argmax, and otherwise exactly when the pooled
            patches hold at most `config.presence_threshold` of the probability mass. `<|CENTER_PATCH|>` can never end
            a list, so it neither reads nor changes this flag.
        last_patch_ids (`torch.LongTensor` of shape `(batch_size,)`):
            The id of the last patch token (`<|POINT_PATCH|>` or `<|CENTER_PATCH|>`) of each sequence, `-1` before the
            first one.
        last_input_ids (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            The last input token of each sequence processed by `update_grounding_state`. `None` before the first update.
        last_grounding_indices (`torch.LongTensor` of shape `(batch_size, 3)`, *optional*):
            The `grounding_indices` of `last_input_ids`: what it selected, which is added to the embedding of the next
            token. `None` before the first update.
        grounding (`list[Molmo3GroundingOutput]`):
            The points and masks generated so far, one [`Molmo3GroundingOutput`] per sequence.
    """

    def __init__(self):
        self.image_encoder_output: Molmo3GroundingImageEncoderOutput | None = None
        self.last_input_ids: torch.Tensor | None = None
        self.grounding: list[Molmo3GroundingOutput] = []

    def reset(self, image_encoder_output: Molmo3GroundingImageEncoderOutput):
        batch_size, device = (
            image_encoder_output.pooled_patch_keys.shape[0],
            image_encoder_output.pooled_patch_keys.device,
        )
        self.image_encoder_output = image_encoder_output
        self.pooled_patch_index = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.subpatch_index = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.rotate_by = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.pooled_patch_resolved = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.point_list_started = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.last_patch_ids = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        self.last_input_ids = None
        self.last_grounding_indices = None
        self.grounding = [Molmo3GroundingOutput([], [], []) for _ in range(batch_size)]

    def update(
        self,
        config,
        last_input_ids: torch.Tensor,
        grounding_indices: torch.Tensor,
        end_of_list_probs: torch.Tensor,
        mask_scores: torch.Tensor | None,
    ) -> None:
        """Commit this step's selections and append completed points and masks to their sequence outputs.

        `mask_scores` holds the mask probabilities of every sequence, and must be given if a sequence's current token is
        `<|SEG_MASK|>`."""
        last_input_ids_cpu = last_input_ids.tolist()

        pooled_patch_index, subpatch_index, _ = grounding_indices.unbind(-1)
        is_patch = is_patch_token(last_input_ids, config)
        is_point_patch = last_input_ids == config.point_patch_id
        is_center_patch = last_input_ids == config.center_patch_id
        is_subpatch = last_input_ids == config.point_subpatch_id
        rotates = is_patch & ~is_center_patch

        self.last_patch_ids = torch.where(is_patch, last_input_ids, self.last_patch_ids)
        self.pooled_patch_resolved = torch.where(is_patch, pooled_patch_index >= 0, self.pooled_patch_resolved)
        self.pooled_patch_index = torch.where(is_patch, pooled_patch_index.clamp(min=0), self.pooled_patch_index)
        self.rotate_by = torch.where(rotates, self.pooled_patch_index, self.rotate_by)
        self.point_list_started = torch.where(is_point_patch, self.pooled_patch_resolved, self.point_list_started)
        self.subpatch_index = torch.where(is_subpatch, subpatch_index, self.subpatch_index)
        self.last_input_ids = last_input_ids
        # A forced subpatch after end-of-list is remembered above but has no embedding.
        self.last_grounding_indices = grounding_indices.masked_fill(pooled_patch_index[:, None] < 0, -1)

        for batch_idx, token_id in enumerate(last_input_ids_cpu):
            grounding = self.grounding[batch_idx]
            if token_id == config.point_patch_id and grounding.grounding_end_prob is None:
                grounding.grounding_end_prob = end_of_list_probs[batch_idx]
            elif token_id == config.point_loc_id:
                grounding.point_indices.append(grounding_indices[batch_idx])
            elif token_id == config.seg_mask_id:
                grounding.mask_indices.append(self.pooled_patch_index[batch_idx])
                # A copy, so that the scores of the whole batch are not kept alive
                grounding.mask_scores.append(mask_scores[batch_idx].clone())


class Molmo3GroundingLogitsProcessor(LogitsProcessor):
    r"""
    [`LogitsProcessor`] that constrains the token after each grounding token of [`Molmo3ForConditionalGeneration`],
    from the selections the grounding head recorded in `grounding_state` at the latest generation step:

    - after a patch token that selected a pooled patch, only grounding tokens are allowed
    - after a patch token that ended the list, no grounding token is allowed
    - `<|POINT_SUBPATCH|>` is always followed by `<|POINT_LOC|>`
    - a center point (`<|CENTER_PATCH|>`...`<|POINT_LOC|>`) is not followed by another `<|CENTER_PATCH|>`
    - `<|SEG_MASK|>`, `<|POINT_SUBPATCH|>` and `<|POINT_LOC|>` only follow grounding tokens.

    Args:
        config (`Molmo3Config`):
            The model config, for the ids of the grounding tokens.
        grounding_state (`Molmo3GroundingState`):
            The state updated in place by the same generation. Scores are returned unchanged until
            the prefill has filled it.
        device (`str` or `torch.device`, *optional*):
            Device on which to prepare the grounding token IDs.
    """

    def __init__(self, config, grounding_state: Molmo3GroundingState, device: str | torch.device | None = None):
        self.patch_ids = torch.tensor([config.point_patch_id, config.center_patch_id], device=device)
        self.dependent_ids = torch.tensor(
            [config.seg_mask_id, config.point_subpatch_id, config.point_loc_id], device=device
        )
        self.grounding_ids = torch.cat((self.patch_ids, self.dependent_ids))
        self.center_patch_id = config.center_patch_id
        self.point_subpatch_id = config.point_subpatch_id
        self.point_loc_id = config.point_loc_id
        self.seg_mask_id = config.seg_mask_id
        self.grounding_state = grounding_state

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """
        Call this function to constrain the logits for the next token based on the grounding state and the sequence of
        tokens generated so far.

        Args:
            input_ids (`torch.LongTensor`):
                The tensor containing the input token IDs from the previous generation step, used to determine which
                constraints apply.
            scores (`torch.FloatTensor`):
                The tensor containing the unmodified logits scores for the next token position that will be modified by
                applying grounding constraints.

        Returns:
            `torch.FloatTensor`: A tensor containing the modified logits scores with specific tokens masked out or
            adjusted according to the grounding rules.
        """
        state = self.grounding_state
        if state.last_input_ids is None:
            return scores

        last_input_ids = state.last_input_ids.to(scores.device)
        is_patch = torch.isin(last_input_ids, self.patch_ids)
        pooled_patch_resolved = state.pooled_patch_resolved.to(scores.device)

        # If the model selects an image patch, the next token should be a grounding token.
        # If it ends the list of patches, block every grounding token for the next step.
        processed_scores = scores.masked_fill((is_patch & pooled_patch_resolved)[:, None], -torch.inf)
        ended = is_patch & ~pooled_patch_resolved
        processed_scores[:, self.grounding_ids] = torch.where(
            ended[:, None], -torch.inf, scores[:, self.grounding_ids]
        )

        is_subpatch = last_input_ids == self.point_subpatch_id
        is_location = last_input_ids == self.point_loc_id
        is_seg_mask = last_input_ids == self.seg_mask_id
        processed_scores.masked_fill_(is_subpatch[:, None], -torch.inf)
        processed_scores[:, self.point_loc_id].masked_fill_(is_subpatch, 0)
        follows_center = state.last_patch_ids.to(scores.device) == self.center_patch_id
        processed_scores[:, self.center_patch_id].masked_fill_(is_location & follows_center, -torch.inf)

        is_grounding = is_patch | is_subpatch | is_location | is_seg_mask
        processed_scores[:, self.dependent_ids] = torch.where(
            is_grounding[:, None], processed_scores[:, self.dependent_ids], -torch.inf
        )
        return processed_scores


class Molmo3GenerationMixin(GenerationMixin):
    def generate(self, *args, **kwargs):
        r"""
        [`~generation.GenerationMixin.generate`]. With `return_dict_in_generate=True`, the output also has `grounding`,
        one [`Molmo3GroundingOutput`] per sequence, which [`Molmo3Processor.post_process_grounding`] turns into
        coordinates and masks.

        With images or videos, the grounding head keeps a state per sequence across the decoding steps, so beam
        search, `num_return_sequences > 1`, assisted decoding and decoding without cache are not supported, and
        `inputs_embeds` must come with their `input_ids`.

        Returns:
            `Molmo3GenerateOutput`: A `Molmo3GenerateOutput` object containing the generated sequences and a list of
            `Molmo3GroundingOutput` objects per sequence if images or videos were used, otherwise the standard
            generation output.
        """
        has_images = kwargs.get("pixel_values") is not None or kwargs.get("mm_encoder_outputs") is not None
        input_ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
        if has_images and kwargs.get("inputs_embeds") is not None and input_ids is None:
            raise ValueError(
                "With images or videos, `generate` needs `input_ids` along with `inputs_embeds`: the grounding head "
                "reads the positions of the image tokens from them."
            )

        grounding_state = kwargs.pop("grounding_state", None)
        if has_images and grounding_state is None:
            grounding_state = Molmo3GroundingState()

        output = super().generate(*args, grounding_state=grounding_state, **kwargs)
        if not isinstance(output, GenerateDecoderOnlyOutput):
            return output

        grounding = grounding_state.grounding if grounding_state is not None else []
        if not grounding:
            # Nothing was grounded
            grounding = [Molmo3GroundingOutput([], [], []) for _ in range(output.sequences.shape[0])]
        return Molmo3GenerateOutput(**output, grounding=grounding)

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor | None = None,
        is_first_iteration: bool | None = False,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids, inputs_embeds=inputs_embeds, is_first_iteration=is_first_iteration, **kwargs
        )
        if is_first_iteration and model_inputs.get("inputs_embeds") is not None and input_ids.shape[1] > 0:
            # `GenerationMixin` drops `input_ids` when prefilling from `inputs_embeds`, but the grounding head reads the
            # positions of the image tokens from them
            model_inputs["input_ids"] = input_ids[:, -model_inputs["inputs_embeds"].shape[1] :]
        if is_first_iteration or not model_inputs.get("use_cache", True):
            # The block mask reads them by position, so a prefill chunk needs them from the start of the sequence
            model_inputs["mm_token_type_ids"] = kwargs.get("mm_token_type_ids")
            return model_inputs

        # Only the prompt has image tokens and grounding selections. At a decoding step, the selection of the previous
        # token comes from the grounding state and is added to the embedding of the current token.
        model_inputs["mm_token_type_ids"] = None
        for key in ("image_position_ids", "grounding_indices"):
            model_inputs.pop(key, None)

        grounding_state = kwargs.get("grounding_state")
        if grounding_state is not None and grounding_state.last_grounding_indices is not None:
            image_encoder_output = grounding_state.image_encoder_output
            model_inputs["inputs_embeds"] = self.model.grounding_embed(
                self.get_input_embeddings()(model_inputs["input_ids"]),
                grounding_state.last_grounding_indices[:, None],
                image_encoder_output.pooled_patch_features,
                image_encoder_output.subpatch_features,
                image_encoder_output.pooled_patch_offsets,
            )
        return model_inputs

    @torch.no_grad()
    def update_grounding_state(self, outputs, state: Molmo3GroundingState) -> None:
        """Resolve the last input token and record its selections before constraining the next token's logits."""
        grounding_outputs = outputs.grounding_outputs
        if grounding_outputs is None:
            return
        if grounding_outputs.image_encoder_output is not None:
            state.reset(grounding_outputs.image_encoder_output)

        last_input_ids = grounding_outputs.last_input_ids
        if state.image_encoder_output is None or last_input_ids is None:
            return

        patch_queries, subpatch_queries, location_logits, mask_queries = grounding_outputs.queries
        grounding_indices, end_of_list_probs = self.model.grounding_point_decoder(
            last_input_ids, patch_queries, subpatch_queries, location_logits, state
        )

        mask_scores = None
        if (last_input_ids == self.config.seg_mask_id).any():
            mask_scores = self.model.grounding_mask_decoder(mask_queries, state)
        state.update(self.config, last_input_ids, grounding_indices, end_of_list_probs, mask_scores)

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        if (state := model_kwargs.get("grounding_state")) is not None:
            self.update_grounding_state(outputs, state)
        return super()._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        if model_kwargs.get("grounding_state") is not None and (
            generation_mode not in (GenerationMode.GREEDY_SEARCH, GenerationMode.SAMPLE)
            or generation_config.num_return_sequences != 1
            or not generation_config.use_cache
        ):
            raise NotImplementedError(
                "Molmo3 grounding requires greedy decoding or sampling with a single return sequence and caching enabled."
            )
        return super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )

    def _get_logits_processor(
        self,
        generation_config: GenerationConfig,
        input_ids_seq_length: int | None = None,
        encoder_input_ids: torch.LongTensor | None = None,
        prefix_allowed_tokens_fn: Callable[[int, torch.Tensor], list[int]] | None = None,
        logits_processor: LogitsProcessorList | None = None,
        device: str | None = None,
        model_kwargs: dict[str, Any] | None = None,
        negative_prompt_ids: torch.Tensor | None = None,
        negative_prompt_attention_mask: torch.Tensor | None = None,
    ) -> LogitsProcessorList:
        processors = super()._get_logits_processor(
            generation_config=generation_config,
            input_ids_seq_length=input_ids_seq_length,
            encoder_input_ids=encoder_input_ids,
            prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
            logits_processor=logits_processor,
            device=device,
            model_kwargs=model_kwargs,
            negative_prompt_ids=negative_prompt_ids,
            negative_prompt_attention_mask=negative_prompt_attention_mask,
        )
        grounding_state = (model_kwargs or {}).get("grounding_state")
        if grounding_state is not None:
            # The Molmo3 processor must come first so that every other processor sees the constrained logits
            processors.insert(0, Molmo3GroundingLogitsProcessor(self.config, grounding_state, device=device))
        return processors
