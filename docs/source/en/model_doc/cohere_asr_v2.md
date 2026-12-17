<!--Copyright 2026 Cohere and the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-07.*

# Cohere ASR v2

<div class="flex flex-wrap space-x-1">
<img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

## Overview

Cohere ASR v2 is a Conformer encoder-decoder speech recognition model by Cohere and the successor to
[Cohere ASR](cohere_asr). It comes in two sizes:

|            | Cohere ASR           | Cohere ASR v2        | Cohere ASR v2 nano  |
| ---------- | -------------------- | -------------------- | ------------------- |
| Parameters | 2.07B                | 2.15B                | 0.45B               |
| Encoder    | 48 layers, 1280 wide | 48 layers, 1280 wide | 24 layers, 768 wide |
| Decoder    | 8 layers, 1024 wide  | 8 layers, 1024 wide  | 4 layers, 1024 wide |

Checkpoints: [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(Cohere ASR v2) and [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Cohere ASR v2 nano).

### What changed from Cohere ASR

Both versions pair a Conformer encoder with a Transformer decoder that writes the transcript. Cohere ASR v2 changes the
attention, feed-forward and normalization layers of both; the encoder's convolution module and subsampling are
unchanged apart from a SiLU activation in the subsampling.

In the encoder:

- Rotary position embeddings replace relative positional attention, so attention no longer computes a separate
relative-position score in every layer.
- Queries and keys are RMS-normalized per head before the rotary embedding (QK normalization).
- The feed-forward modules are SwiGLU.
- RMSNorm replaces LayerNorm, and a single RMSNorm after the last block replaces the norm at the end of every block.

In the decoder:

- Rotary position embeddings replace the learned position table, which limited Cohere ASR to 1024 positions.
- Self-attention uses grouped-query attention: 8 query heads share 4 key/value heads, which halves the self-attention
cache kept during generation.
- Self-attention and cross-attention both use QK normalization.
- The feed-forward modules are SwiGLU, normalization is RMSNorm, and the output projection is tied to the token
embeddings.

## Usage

### Transcription

The simplest way to transcribe audio is with [`~CohereAsrV2Processor.apply_transcription_request`], which builds the
decoder prompt with the checkpoint's chat template (it is a convenience wrapper for `apply_chat_template`). The audio
can be a URL, a local path or an array sampled at 16 kHz. Decoding is greedy unless you pass `num_beams` to
`generate`.

The `automatic-speech-recognition` pipeline builds this prompt automatically. Pass `language` to select a language
or omit it for automatic detection. Set `transcript_mode="clean"` to remove fillers and repetitions. The default
is `transcript_mode="verbatim"`.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

inputs = processor.apply_transcription_request(
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav",
    language="en",
).to(model.device, dtype=model.dtype)
outputs = model.generate(**inputs)
print(processor.decode(outputs, skip_special_tokens=True)[0])
# mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel.
```

### Language

`language` is one of the 14 supported language codes (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`,
`pt`, `vi`, `zh`), or `None` to let the model detect the language. The model doesn't report the language it detected.
Pass the language when you know it: detection is slightly less accurate, mostly on clips shorter than 3 seconds.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/mandarin_voxcpm_zh.wav"
for language in ("zh", None):
    inputs = processor.apply_transcription_request(audio, language=language).to(model.device, dtype=model.dtype)
    outputs = model.generate(**inputs)
    print(f"{language}: {processor.decode(outputs, skip_special_tokens=True)[0]}")
# zh: 你好世界人工智能正在改变我们的生活方式。
# None: 你好世界人工智能正在改变我们的生活方式。
```

### Verbatim or clean transcripts

`transcript_mode="verbatim"`, the default, keeps disfluencies such as fillers and repetitions. `"clean"` removes them.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/bcn_weather.mp3"
for transcript_mode in ("verbatim", "clean"):
    inputs = processor.apply_transcription_request(audio, language="en", transcript_mode=transcript_mode)
    outputs = model.generate(**inputs.to(model.device, dtype=model.dtype))
    print(f"{transcript_mode}: {processor.decode(outputs, skip_special_tokens=True)[0]}")
# verbatim: Yesterday it was, uh, 35 degrees in Barcelona, but today the temperature will go go down to minus, uh, 20 degrees.
# clean: Yesterday it was 35 degrees in Barcelona, but today the temperature will go down to minus 20 degrees.
```

### Batch inference

Pass a list of audio. `language` and `transcript_mode` take one value for all of them, or a list with one per
audio.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = [
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav",
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/mandarin_voxcpm_zh.wav",
]
inputs = processor.apply_transcription_request(audio, language=["en", "zh"]).to(model.device, dtype=model.dtype)
outputs = model.generate(**inputs)
for text in processor.decode(outputs, skip_special_tokens=True):
    print(text)
# mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel.
# 你好世界人工智能正在改变我们的生活方式。
```

### Long audio

Audio longer than 35 seconds is split into chunks, one batch row each. Pass `inputs["audio_chunk_index"]` to
[`~CohereAsrV2Processor.decode`] to join the chunks into one transcript per audio.

> [!NOTE]
> The feature extractor is the same as in [Cohere ASR](./cohere_asr), see [`CohereAsrFeatureExtractor`]. It cuts each
> long audio at a quiet point between 30 and 35 seconds from the start of the chunk, and `max_audio_clip_s` and
> `overlap_chunk_second` adjust this.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/obama_first_45_secs.mp3"
inputs = processor.apply_transcription_request(audio, language="en").to(model.device, dtype=model.dtype)
print(inputs["audio_chunk_index"])  # (audio, chunk) of each row
outputs = model.generate(**inputs)
print(processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0])
# [(0, 0), (0, 1)]
# This week, I traveled to Chicago to deliver my final farewell address to the nation, following in the tradition of ...
```

### Word timestamps

Requires `torchaudio` (`pip install transformers[audio]`).

The model has two alignment heads:
1. A word timestamp (CTC) head which timestamps each word's start and end at a resolution of 80 ms frames.
2. A word boundary head which refines those start and end times to the 10 ms spectrogram frames. The word boundary head scores how likely a word starts or ends at each spectrogram frame, and a dynamic program moves each boundary, keeping the words in order, to where it scores highest near the CTC alignment's.

Both logits can be computed from the same encoder pass as the transcription, and returned as a [`CohereAsrV2AlignmentLogits`] object, which has the attributes `word_timestamp_logits` and `word_boundary_logits`. [`~CohereAsrV2Processor.align_word_timestamps`] uses the word boundary logits when they are present, for 10 ms timestamps, and otherwise gives the 80 ms times of the CTC head alone.

Additional considerations:
- Chinese and Japanese get token-level timestamps: with `language="zh"` or `language="ja"`, and with `language=None` when most of the transcript is Chinese characters or kana. Other languages get word-level timestamps.
- For long audio, pass one transcript per chunk (or one per audio, as in the reference transcript example below) and `inputs["audio_chunk_index"]`. The aligner joins the chunks of each audio and shifts their timestamps by their start times.

#### 10 ms resolution (CTC + boundary head)

The example below gets the 10 ms timestamps by passing `return_alignment_logits=True` to `generate`, which needs greedy or sampled decoding with one sequence per input:

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav"
inputs = processor.apply_transcription_request(audio, language="en").to(model.device, dtype=model.dtype)
outputs = model.generate(**inputs, return_alignment_logits=True)
texts = processor.decode(outputs.sequences, skip_special_tokens=True)
timestamps = processor.align_word_timestamps(
    texts,
    outputs.alignment_logits,
    inputs.attention_mask,
    language="en",
    audio_chunk_index=inputs.audio_chunk_index,
)
for word in timestamps[0]["chunks"][:4]:
    print(word)
# {'text': 'mister', 'timestamp': (0.54, 0.79)}
# {'text': 'Quilter', 'timestamp': (0.79, 1.26)}
# {'text': 'is', 'timestamp': (1.26, 1.43)}
# {'text': 'the', 'timestamp': (1.43, 1.53)}
```

To align a reference transcript, compute the logits from the encoder's outputs with [`~CohereAsrV2ForConditionalGeneration.get_alignment_logits`],
and pass one transcript per audio with `inputs.audio_chunk_index`.
An audio split into chunks is aligned across them as one sequence, at any length, a few chunks at a time.
The transcript should cover all of the speech: if it leaves out more than about a minute of speech in one place, the words around that stretch can be misplaced without an error.
To align a partial transcript, cut the audio to the parts it covers. Words that can't be aligned, such as the end of a transcript that runs past the audio,
are left out of `chunks` and listed in `unaligned_words`, with their position among the words, and `alignment_error` says why.

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav"
inputs = processor.apply_transcription_request(audio, language="en").to(model.device, dtype=model.dtype)
with torch.inference_mode():
    encoder_outputs = model.model.encoder(
        inputs.input_features, attention_mask=inputs.attention_mask, output_hidden_states=True
    )
    alignment_logits = model.get_alignment_logits(encoder_outputs, inputs.input_features, inputs.attention_mask)

text = "Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."
timestamps = processor.align_word_timestamps(
    text,
    alignment_logits,
    inputs.attention_mask,
    language="en",
    audio_chunk_index=inputs.audio_chunk_index,
)
for word in timestamps["chunks"][:4]:
    print(word)
# {'text': 'Mister', 'timestamp': (0.54, 0.79)}
# {'text': 'Quilter', 'timestamp': (0.79, 1.26)}
# {'text': 'is', 'timestamp': (1.26, 1.43)}
# {'text': 'the', 'timestamp': (1.43, 1.53)}
```

#### 80 ms resolution (CTC-only head)

To use only the word timestamp (CTC) head, such as vLLM, pass `return_word_timestamp_logits=True` to `generate` (instead of `return_alignment_logits=True`), or compute its logits from the encoder's outputs with [`~CohereAsrV2ForConditionalGeneration.get_word_timestamp_logits`].
This will return a [`CohereAsrV2AlignmentLogits`] object with `word_boundary_logits=None`, such that [`~CohereAsrV2Processor.align_word_timestamps`] gives the times of the CTC alignment's 80 ms frames.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav"
inputs = processor.apply_transcription_request(audio, language="en").to(model.device, dtype=model.dtype)
outputs = model.generate(**inputs, return_word_timestamp_logits=True)
texts = processor.decode(outputs.sequences, skip_special_tokens=True)
timestamps = processor.align_word_timestamps(
    texts,
    outputs.alignment_logits,
    inputs.attention_mask,
    language="en",
    audio_chunk_index=inputs.audio_chunk_index,
)
```

To align a reference transcript with the CTC head only, compute the logits from the encoder's outputs:

```python
import torch

with torch.inference_mode():
    encoder_outputs = model.model.encoder(
        inputs.input_features, attention_mask=inputs.attention_mask, output_hidden_states=True
    )
    alignment_logits = model.get_word_timestamp_logits(encoder_outputs)

text = "Mister Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."
timestamps = processor.align_word_timestamps(
    text,
    alignment_logits,
    inputs.attention_mask,
    language="en",
    audio_chunk_index=inputs.audio_chunk_index,
)
```

### Torch compile

On a supported accelerator, `generate` can compile its per-token decoding steps when you use a static cache and a
[`CompileConfig`]. The example uses a single accelerator. The warm-up calls trigger compilation,
and subsequent calls with the same input shapes can reuse the compiled code.

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, CompileConfig

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
device = torch.accelerator.current_accelerator()
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id).to(device).eval()

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav"
inputs = processor.apply_transcription_request([audio] * 4, language="en").to(model.device, dtype=model.dtype)
compile_config = CompileConfig()

# Warm up the compiled decoder.
for _ in range(3):
    model.generate(**inputs, cache_implementation="static", compile_config=compile_config)

outputs = model.generate(**inputs, cache_implementation="static", compile_config=compile_config)
print(processor.decode(outputs, skip_special_tokens=True)[0])
# mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel.
```

### Training

The model returns a loss when the inputs have `labels`. Put the transcript in the assistant turn of a conversation and
pass `output_labels=True` to the processor. The labels cover the transcript and its end-of-text token. Training the
word timestamp and word boundary heads isn't supported: the loss only covers the transcript. With the default feature
extractor settings, use audio of 30 seconds or less for training. The processor rejects any training audio
that enters the chunking path, including audio between 30 and 35 seconds that yield one chunk.

```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "CohereLabs/cohere-transcribe-2.0"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="auto")
model.train()

conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "path": "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav",
            },
            {"type": "text", "language": "en", "transcript_mode": "verbatim"},
        ],
    },
    {"role": "assistant", "content": "Mr. Quilter is the apostle of the middle classes, and we are glad to welcome his gospel."},
]
inputs = processor.apply_chat_template(
    conversation, tokenize=True, return_dict=True, processor_kwargs={"output_labels": True}
).to(model.device, dtype=model.dtype)
loss = model(**inputs).loss
loss.backward()
```

### Pipeline

The [`pipeline`] API wraps the processor and the model. Pass `language` and `transcript_mode` when you call it, and
`return_timestamps="word"` to get word timestamps in `chunks`. The pipeline splits long audio with the processor, so
`chunk_length_s` and `stride_length_s` are ignored.

```python
from transformers import pipeline

pipe = pipeline("automatic-speech-recognition", model="CohereLabs/cohere-transcribe-2.0", device_map="auto")

audio = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/librispeech_mr_quilter.wav"
output = pipe(audio, language="en", transcript_mode="verbatim", return_timestamps="word")
print(output["text"])
# mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel.
print(output["chunks"][:2])
# [{'text': 'mister', 'timestamp': (0.54, 0.79)}, {'text': 'Quilter', 'timestamp': (0.79, 1.26)}]
```

## CohereAsrV2Config

[[autodoc]] CohereAsrV2Config

## CohereAsrV2EncoderConfig

[[autodoc]] CohereAsrV2EncoderConfig

## CohereAsrV2DecoderConfig

[[autodoc]] CohereAsrV2DecoderConfig

## CohereAsrV2AlignmentHeadConfig

[[autodoc]] CohereAsrV2AlignmentHeadConfig

## CohereAsrV2Processor

[[autodoc]] CohereAsrV2Processor
    - __call__
    - apply_transcription_request
    - align_word_timestamps
    - decode

## CohereAsrV2PreTrainedModel

[[autodoc]] CohereAsrV2PreTrainedModel

## CohereAsrV2Encoder

[[autodoc]] CohereAsrV2Encoder
    - forward

## CohereAsrV2Model

[[autodoc]] CohereAsrV2Model
    - forward

## CohereAsrV2AlignmentLogits

[[autodoc]] CohereAsrV2AlignmentLogits

## CohereAsrV2ForConditionalGeneration

[[autodoc]] CohereAsrV2ForConditionalGeneration
    - forward
    - generate
    - get_alignment_logits
    - get_word_timestamp_logits
