# Copyright 2027 The HuggingFace Team. All rights reserved.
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

import torch
from huggingface_hub.dataclasses import strict
from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import WordPiece
from torch import nn
from torch.nn import CrossEntropyLoss

from ... import initialization as init
from ...cache_utils import EncoderDecoderCache
from ...modeling_outputs import BaseModelOutputWithPoolingAndCrossAttentions, MaskedLMOutput
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...tokenization_utils_tokenizers import TokenizersBackend
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import can_return_tuple, merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..bert.configuration_bert import BertConfig
from ..bert.modeling_bert import (
    BertCrossAttention,
    BertForMaskedLM,
    BertForPreTraining,
    BertForPreTrainingOutput,
    BertLayer,
    BertLMPredictionHead,
    BertModel,
    BertSelfAttention,
)


@auto_docstring(checkpoint="yigitbekir/Bert2D-cased-Turkish-128K-WWM-NSW2")
@strict
class Bert2DConfig(BertConfig):
    r"""
    max_word_position_embeddings (`int`, *optional*, defaults to 512):
        Number of whole-word positions. All pieces of a word share a position.
    max_intermediate_subword_position_embeddings (`int`, *optional*, defaults to 2):
        Number of intermediate piece positions, excluding the root and final piece.
    """

    model_type = "bert2d"
    vocab_size: int = 128000
    max_word_position_embeddings: int = 512
    max_intermediate_subword_position_embeddings: int = 2
    use_cache: bool = False
    classifier_dropout = AttributeError()


class Bert2DTokenizer(TokenizersBackend):
    """WordPiece tokenizer that also returns whole-word and within-word positions."""

    model_input_names = ["input_ids", "token_type_ids", "attention_mask", "word_ids", "subword_ids"]

    vocab_files_names = {"vocab_file": "vocab.txt", "tokenizer_file": "tokenizer.json"}
    model = WordPiece

    def __init__(
        self,
        vocab: str | dict[str, int] | None = None,
        do_lower_case: bool = False,
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        pad_token: str = "[PAD]",
        cls_token: str = "[CLS]",
        mask_token: str = "[MASK]",
        tokenize_chinese_chars: bool = True,
        strip_accents: bool | None = None,
        **kwargs,
    ):
        self.do_lower_case = do_lower_case
        self.tokenize_chinese_chars = tokenize_chinese_chars
        self.strip_accents = strip_accents
        if vocab is None:
            vocab = {
                str(pad_token): 0,
                str(unk_token): 1,
                str(cls_token): 2,
                str(sep_token): 3,
                str(mask_token): 4,
            }
        self._vocab = vocab
        self._tokenizer = Tokenizer(WordPiece(self._vocab, unk_token=str(unk_token)))
        self._tokenizer.normalizer = normalizers.BertNormalizer(
            clean_text=True,
            handle_chinese_chars=tokenize_chinese_chars,
            strip_accents=strip_accents,
            lowercase=do_lower_case,
        )
        self._tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        self._tokenizer.decoder = decoders.WordPiece(prefix="##")
        super().__init__(
            do_lower_case=do_lower_case,
            unk_token=unk_token,
            sep_token=sep_token,
            pad_token=pad_token,
            cls_token=cls_token,
            mask_token=mask_token,
            tokenize_chinese_chars=tokenize_chinese_chars,
            strip_accents=strip_accents,
            **kwargs,
        )

        cls_token_id = self.cls_token_id if self.cls_token_id is not None else 2
        sep_token_id = self.sep_token_id if self.sep_token_id is not None else 3

        self._tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{str(self.cls_token)}:0 $A:0 {str(self.sep_token)}:0",
            pair=f"{str(self.cls_token)}:0 $A:0 {str(self.sep_token)}:0 $B:1 {str(self.sep_token)}:1",
            special_tokens=[
                (str(self.cls_token), cls_token_id),
                (str(self.sep_token), sep_token_id),
            ],
        )

    def _convert_encoding(self, encoding, **kwargs):
        encoded, encodings = super()._convert_encoding(encoding, **kwargs)
        for item in encodings:
            # The checkpoint uses ending-first numbering: root=0, final=1, interior=2.
            words, pieces = [], []
            word = -1
            segment = None
            for token, token_type in zip(item.tokens, item.type_ids):
                if token == self.pad_token:
                    words.append(0)
                    pieces.append(0)
                    continue
                if token_type != segment:
                    word = -1
                    segment = token_type
                if token.startswith("##"):
                    if pieces and pieces[-1] == 1:
                        pieces[-1] = 2
                    word = max(word, 0)
                    pieces.append(1)
                else:
                    word += 1
                    pieces.append(0)
                words.append(word)
            encoded["word_ids"].append(words)
            encoded["subword_ids"].append(pieces)
        return encoded, encodings

    def _pad(self, encoded_inputs, padding_side=None, **kwargs):
        padded = super()._pad(encoded_inputs, padding_side=padding_side, **kwargs)
        for key in ("word_ids", "subword_ids"):
            if key in padded:
                zeros = [0] * (len(padded["input_ids"]) - len(padded[key]))
                padded[key] = (
                    zeros + padded[key] if (padding_side or self.padding_side) == "left" else padded[key] + zeros
                )
        return padded


class Bert2DEmbeddings(nn.Module):
    def __init__(self, config: Bert2DConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.whole_word_embeddings = nn.Embedding(config.max_word_position_embeddings, config.hidden_size)
        self.subword_embeddings = nn.Embedding(
            config.max_intermediate_subword_position_embeddings + 2, config.hidden_size
        )
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids=None, token_type_ids=None, word_ids=None, subword_ids=None, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        if word_ids is None:
            # With no tokenizer metadata, treat each non-padding token as a separate word.
            word_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
            if input_ids is not None and self.word_embeddings.padding_idx is not None:
                leading_pad = (
                    (input_ids == self.word_embeddings.padding_idx).long().cumprod(dim=1).sum(dim=1, keepdim=True)
                )
                word_ids = (word_ids - leading_pad).clamp(min=0)
            word_ids = word_ids.clamp(max=self.whole_word_embeddings.num_embeddings - 1)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(word_ids)
        if subword_ids is None:
            subword_ids = torch.zeros_like(word_ids)
        hidden = inputs_embeds + self.token_type_embeddings(token_type_ids)
        hidden = hidden + self.whole_word_embeddings(word_ids) + self.subword_embeddings(subword_ids)
        return self.dropout(self.LayerNorm(hidden))


class Bert2DLayer(BertLayer):
    pass


class Bert2DSelfAttention(BertSelfAttention):
    pass


class Bert2DCrossAttention(BertCrossAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: EncoderDecoderCache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return super().forward(hidden_states, encoder_hidden_states, attention_mask, cache, **kwargs)


class Bert2DLMPredictionHead(BertLMPredictionHead):
    pass


@auto_docstring
class Bert2DPreTrainedModel(PreTrainedModel):
    config: Bert2DConfig
    base_model_prefix = "bert2d"
    supports_activation_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Bert2DLayer,
        "attentions": Bert2DSelfAttention,
        "cross_attentions": Bert2DCrossAttention,
    }

    def _init_weights(self, module):
        """Initialize the weights"""
        super()._init_weights(module)
        if isinstance(module, Bert2DLMPredictionHead):
            init.zeros_(module.bias)


@auto_docstring
class Bert2DModel(BertModel):
    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        word_ids: torch.Tensor | None = None,
        subword_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPoolingAndCrossAttentions:
        r"""
        word_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Whole-word positions shared by all pieces of a word. Defaults to sequential positions.
        subword_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Within-word positions returned by [`Bert2DTokenizer`]. Defaults to zeros.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        hidden = self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            word_ids=word_ids,
            subword_ids=subword_ids,
            inputs_embeds=inputs_embeds,
        )
        attention_mask, _ = self._create_attention_masks(
            attention_mask=attention_mask,
            encoder_attention_mask=None,
            embedding_output=hidden,
            encoder_hidden_states=None,
            cache=None,
            position_ids=None,
        )
        outputs = self.encoder(hidden, attention_mask=attention_mask, **kwargs)
        sequence_output = outputs.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=self.pooler(sequence_output) if self.pooler is not None else None,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Bert2DForPreTrainingOutput(BertForPreTrainingOutput):
    pass


class Bert2DForPreTraining(BertForPreTraining):
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        word_ids: torch.Tensor | None = None,
        subword_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        next_sentence_label: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor] | Bert2DForPreTrainingOutput:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Target token IDs for masked language modeling. Tokens labeled -100 are ignored.
        next_sentence_label (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Whether the second sentence follows the first (0) or is unrelated (1).
        word_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Whole-word positions shared by all pieces of a word. Defaults to sequential positions.
        subword_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Within-word positions returned by [`Bert2DTokenizer`]. Defaults to zeros.
        """
        outputs = self.bert2d(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            word_ids=word_ids,
            subword_ids=subword_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        sequence_output, pooled_output = outputs[:2]
        prediction_scores, seq_relationship_score = self.cls(sequence_output, pooled_output)

        total_loss = None
        if labels is not None and next_sentence_label is not None:
            loss_fct = CrossEntropyLoss()
            masked_lm_loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))
            next_sentence_loss = loss_fct(seq_relationship_score.view(-1, 2), next_sentence_label.view(-1))
            total_loss = masked_lm_loss + next_sentence_loss

        return Bert2DForPreTrainingOutput(
            loss=total_loss,
            prediction_logits=prediction_scores,
            seq_relationship_logits=seq_relationship_score,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Bert2DForMaskedLM(BertForMaskedLM):
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        word_ids: torch.Tensor | None = None,
        subword_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor] | MaskedLMOutput:
        r"""
        word_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Whole-word positions shared by all pieces of a word. Defaults to sequential positions.
        subword_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Within-word positions returned by [`Bert2DTokenizer`]. Defaults to zeros.
        """
        outputs = self.bert2d(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            word_ids=word_ids,
            subword_ids=subword_ids,
            inputs_embeds=inputs_embeds,
            return_dict=True,
            **kwargs,
        )

        sequence_output = outputs[0]
        prediction_scores = self.cls(sequence_output)

        masked_lm_loss = None
        if labels is not None:
            loss_fct = CrossEntropyLoss()  # -100 index = padding token
            masked_lm_loss = loss_fct(prediction_scores.view(-1, self.config.vocab_size), labels.view(-1))

        return MaskedLMOutput(
            loss=masked_lm_loss,
            logits=prediction_scores,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "Bert2DConfig",
    "Bert2DTokenizer",
    "Bert2DPreTrainedModel",
    "Bert2DModel",
    "Bert2DForMaskedLM",
    "Bert2DForPreTraining",
]
