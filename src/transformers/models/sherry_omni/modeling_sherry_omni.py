# SPDX-License-Identifier: Apache-2.0
from copy import copy

import torch
from torch import nn
from torch.nn import functional as F

from ...generation import GenerationMixin
from ...modeling_outputs import CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel
from ..cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2Encoder
from ..qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCode2Wav,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeTalkerForConditionalGeneration,
)
from ..qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel
from .configuration_sherry_omni import SherryOmniConfig


class SherryOmniNgrams(nn.Module):
    """Gather only the requested rows from the host-resident n-gram shards."""

    def __init__(self, rows, width, count=128):
        super().__init__()
        self.stride = (rows + count - 1) // count
        for i in range(count):
            self.add_module(f"shard_{i}", nn.Embedding(self.stride, width))

    @property
    def weight(self):
        # Qwen4Exp consults the embedding device before transferring the indices.
        return self.shard_0.weight

    def forward(self, ids):
        flat = ids.flatten()
        groups = flat // self.stride
        output = self.weight.new_empty((flat.numel(), self.weight.size(1)))
        for index in groups.unique().tolist():
            mask = groups == index
            output[mask] = self.get_submodule(f"shard_{index}")(flat[mask] % self.stride)
        return output.view(*ids.shape, -1)


class SherryOmniProjection(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
        self.b = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)

    def forward(self, x):
        return self.base(x) + (2 * self.b(self.a(x.float()))).to(x.dtype)


class SherryOmniProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, output_size = config.acoustic_config.hidden_size, config.thinker_config.hidden_size
        inner = config.projector_hidden_size
        self.scale = config.projector_scale
        self.project = nn.ModuleList(
            [
                nn.RMSNorm(2 * width, eps=1e-6, dtype=torch.float32),
                nn.Linear(2 * width, 2 * inner, bias=False, dtype=torch.float32),
                nn.RMSNorm(inner, eps=1e-6, dtype=torch.float32),
                nn.Linear(inner, output_size, bias=False, dtype=torch.float32),
                nn.RMSNorm(output_size, eps=1e-6, dtype=torch.float32),
            ]
        )

    def forward(self, frames):
        # Pair only within an utterance, padding an odd final frame with zeros.
        pairs = F.pad(frames.float(), (0, 0, 0, frames.size(0) % 2)).reshape(-1, 2 * frames.size(-1))
        norm, up, mid, down, out = self.project
        gate, value = up(norm(pairs)).chunk(2, dim=-1)
        return out(down(mid(F.silu(gate) * value))) * self.scale


class SherryOmniForConditionalGeneration(PreTrainedModel, GenerationMixin):
    config_class = SherryOmniConfig
    _keep_in_fp32_modules_strict = [r"^projector\.", r"^encoder\.layers\.\d+\.self_attn\.[qkvo]_proj\.[ab]\."]

    def single_device_map(self, device):
        """Place dense and expert modules on one device, leaving PLE shards on the host."""
        mapping = {}
        tables = [name for name, module in self.named_modules() if isinstance(module, SherryOmniNgrams)]

        def place(module, prefix):
            for name, child in module.named_children():
                path = prefix + name
                if path in tables:
                    continue
                if any(table.startswith(path + ".") for table in tables):
                    place(child, path + ".")
                else:
                    mapping[path] = device
            for name, _ in module.named_parameters(recurse=False):
                mapping[prefix + name] = device
            for name, _ in module.named_buffers(recurse=False):
                mapping[prefix + name] = device

        place(self, "")
        return mapping

    def __init__(self, config):
        super().__init__(config)
        text = config.thinker_config
        # Use the composite checkpoint conversion rules: the standard Qwen4
        # loader would concatenate all PLE shards into a second host table.
        backbone = copy(text)
        backbone.model_type = config.model_type
        self.model = Qwen4ExpTextModel(backbone)
        self.lm_head = nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        for layer in self.model.layers:
            if getattr(layer, "ple", None) is not None:
                ple = layer.ple.ple_embedding
                ple.ngram_embedding = SherryOmniNgrams(*ple.ngram_embedding.weight.shape, count=text.split_ngram_parts)
        self.encoder = CohereAsrV2Encoder(config.acoustic_config)
        # Match the training-time encoder cast even when from_pretrained initializes
        # nonpersistent rotary buffers separately from the checkpoint weights.
        self.encoder.rotary_emb.to(dtype=self.encoder.dtype)
        if config.acoustic_adapter_rank:
            for layer in self.encoder.layers:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(
                        layer.self_attn,
                        name,
                        SherryOmniProjection(getattr(layer.self_attn, name), config.acoustic_adapter_rank),
                    )
        self.projector = SherryOmniProjector(config)
        if config.enable_audio_output:
            self.speech_embedding = nn.Embedding(config.speech_vocab_size, text.hidden_size)
            self.talker = Qwen3OmniMoeTalkerForConditionalGeneration._from_config(config.talker_config)
            self.code2wav = Qwen3OmniMoeCode2Wav._from_config(config.code2wav_config)
        self.post_init()

    def prepare_inputs_for_generation(self, input_ids, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, is_first_iteration=is_first_iteration, **kwargs)
        if "audio_features" not in inputs:
            return inputs
        keys = ("audio_features", "audio_mask", "audio_lengths")
        if not is_first_iteration and kwargs.get("use_cache", True):
            for key in keys:
                inputs.pop(key, None)
            return inputs
        # Generation may have sliced a cached prefix from a complete conversation.
        # Skip whole clips per row, retaining row-major order across a padded batch.
        cut = input_ids.shape[1] - inputs["input_ids"].shape[1]
        if cut > 0:
            spans = input_ids.eq(self.config.audio_token_id)
            counts = spans.sum(1).tolist()
            lengths = inputs["audio_lengths"].tolist()
            if sum(counts) == sum(lengths):
                keep = []
                index = 0
                for total, cached in zip(counts, spans[:, :cut].sum(1).tolist(), strict=True):
                    offset = 0
                    while offset < total:
                        if index >= len(lengths) or lengths[index] <= 0:
                            raise ValueError("Invalid audio lengths")
                        if offset >= cached:
                            keep.append(index)
                        elif offset + lengths[index] > cached:
                            raise ValueError("Cache ends inside an audio clip")
                        offset += lengths[index]
                        index += 1
                    if offset != total:
                        raise ValueError("Audio clip crosses a batch boundary")
                for key in keys:
                    if keep:
                        inputs[key] = inputs[key][keep]
                    else:
                        inputs.pop(key)
        return inputs

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        audio_features=None,
        audio_mask=None,
        audio_lengths=None,
        cache=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        inputs = {"input_ids": input_ids}
        if audio_features is not None:
            encoded = self.encoder(audio_features.to(self.encoder.dtype), attention_mask=audio_mask)
            clips = [
                self.projector(x[m.bool()])
                for x, m in zip(encoded.last_hidden_state, encoded.attention_mask, strict=True)
            ]
            mask = input_ids == self.config.audio_token_id
            if [x.size(0) for x in clips] != audio_lengths.tolist() or mask.sum() != audio_lengths.sum():
                raise ValueError("Audio feature lengths do not match placeholders")
            embeds = self.model.embed_tokens(input_ids)
            embeds[mask] = torch.cat(clips).to(embeds)
            inputs = {"inputs_embeds": embeds, "ple_input_ids": input_ids}
        result = self.model(**inputs, attention_mask=attention_mask, cache=cache, use_cache=use_cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        return CausalLMOutputWithPast(logits=self.lm_head(result.last_hidden_state[:, indices]), cache=result.cache)

    @torch.no_grad()
    def generate(
        self, input_ids=None, *, processor=None, return_audio=False, speaker=None, talker_max_new_tokens=4096, **kwargs
    ):
        """Generate text, optionally returning the sequences and 24 kHz waveform for one conversation."""
        if not return_audio:
            return super().generate(input_ids, **kwargs)
        if processor is None or input_ids is None or input_ids.size(0) != 1 or not self.config.enable_audio_output:
            raise ValueError("Speech requires a processor, an audio-enabled model and a single conversation")
        cfg = self.config
        voice = (speaker or cfg.sherry_speaker).strip().lower()
        if voice not in cfg.talker_config.speaker_id:
            raise ValueError(f"Unknown speaker: {voice}")
        result = super().generate(input_ids, **kwargs)
        sequences = getattr(result, "sequences", result)
        if sequences.size(0) != 1:
            raise ValueError("Speech generation requires one returned sequence")
        ids, start = processor.speech_ids(
            input_ids[0],
            sequences[0, input_ids.size(1) :],
            max_prefill=cfg.speech_context_length - talker_max_new_tokens,
        )
        if not ids:
            return sequences, torch.empty((1, 1, 0), device=input_ids.device, dtype=torch.float32)
        ids = input_ids.new_tensor([ids])
        embeds = self.speech_embedding(ids)
        controls = ids.new_tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]])
        bos, eos, pad = self.talker.text_projection(self.speech_embedding(controls)).chunk(3, dim=1)
        assistant, assistant_ids, trailing = Qwen3OmniMoeForConditionalGeneration._get_talker_assistant_parts(
            self, start, ids.size(1), cfg.talker_config.speaker_id[voice], embeds, pad, bos, eos
        )
        prompt = torch.cat((self.talker.text_projection(embeds[:, :start]), assistant), dim=1)
        prompt_ids = torch.cat((ids[:, :start], assistant_ids), dim=1)
        stop = cfg.talker_config.codec_eos_token_id
        vocab = cfg.talker_config.text_config.vocab_size
        speech = self.talker.generate(
            inputs_embeds=prompt,
            talker_input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            trailing_text_hidden=trailing,
            tts_pad_embed=pad,
            max_new_tokens=talker_max_new_tokens,
            do_sample=True,
            top_k=50,
            temperature=0.9,
            repetition_penalty=1.05,
            eos_token_id=stop,
            suppress_tokens=[i for i in range(vocab - 1024, vocab) if i != stop],
            return_dict_in_generate=True,
            output_hidden_states=True,
        )
        frames = [step[-1] for step in speech.hidden_states if step[-1] is not None]
        if not frames:
            raise ValueError("Talker produced no codec frames")
        codes = torch.stack(frames, dim=1).transpose(1, 2)
        return sequences, self.code2wav.chunked_decode(codes, chunk_size=300, left_context_size=25).float()


__all__ = ["SherryOmniForConditionalGeneration"]
