<!--Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was published in HF papers on 2026-01-22 and contributed to Hugging Face Transformers on 2026-12-22.*

# Qwen3-TTS

## Overview

Qwen3-TTS is a series of text-to-speech models proposed in [Qwen3-TTS Technical Report](https://huggingface.co/papers/2601.15621) by the Qwen team, Alibaba Group.

The abstract from the paper is the following:

*We release Qwen3-TTS, a series of powerful speech generation models offering comprehensive support for voice clone, voice design, ultra-high-quality human-like speech generation, and natural language-based voice control. Powered by the self-developed Qwen3-TTS-Tokenizer-12Hz, it achieves efficient acoustic compression and high-dimensional semantic modeling of speech signals. Utilizing a discrete multi-codebook LM architecture, it realizes full-information end-to-end speech modeling that completely bypasses the information bottlenecks and cascading errors inherent in traditional LM+DiT schemes. It covers 10 major languages (Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, and Italian) and supports streaming generation with end-to-end latency as low as 97ms.*

The converted checkpoints are [Base](https://huggingface.co/shahvandit/qwen3-tts-base-hf) (voice cloning),
[CustomVoice](https://huggingface.co/shahvandit/qwen3-tts-customvoice-hf) (built-in speakers) and
[VoiceDesign](https://huggingface.co/shahvandit/qwen3-tts-voicedesign-hf) (voice descriptions).

<!-- TODO: contact Qwen to add checkpoints to their org! -->

Qwen3-TTS generates codes for a separate audio codec, which decodes them to a waveform. That codec is its own model,
documented in [Qwen3-TTS Tokenizer](./qwen3_tts_tokenizer). The processor loads it alongside the text tokenizer and
speaker feature extractor, so [`~Qwen3TTSProcessor.decode`] works without setting it up yourself. The codec weights
remain separate from the TTS model weights.

[`Qwen3TTSForConditionalGeneration`] is a [`Qwen3TTSModel`] base model plus two heads. The base model holds the
language model (a [`Qwen3Model`] built from `config.text_config`), the text embedding and its projection, and, for the
Base checkpoints, the speaker encoder. `lm_head` predicts the first codebook of each audio frame from the language
model's hidden state, and `code_predictor` then predicts the remaining `num_code_groups - 1` codebooks.

This model was contributed by [Vandit Shah](https://huggingface.co/shahvandit).

## Usage Tips

The processor renders a conversation with the checkpoint's chat template and builds two aligned input streams: text
tokens and codec tokens. Pass its output to `generate`, then decode the returned audio codes with their mask.

With the Base checkpoints, as in the original's voice cloning, the prompt holds only the first token of the text to
speak, and the model reads the rest while it generates. The CustomVoice and VoiceDesign checkpoints put the whole text
in the prompt instead, as the original's modes do. To change it, load the processor with
`AutoProcessor.from_pretrained(model_id, non_streaming_mode=...)`.

### Text-to-Speech

```python
import torch
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "shahvandit/qwen3-tts-base-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, device_map="auto")

conversation = [{"role": "user", "content": "Hello, how are you doing today?"}]
inputs = processor.apply_chat_template(
    conversation, tokenize=True, return_dict=True, add_generation_prompt=True
).to(model.device)
with torch.no_grad():
    outputs = model.generate(**inputs)
audio = processor.decode(outputs.audio_codes, outputs.audio_codes_mask)
processor.save_audio(audio, "output.wav")
```

Conversations can also go through the text-to-speech pipeline:

```python
from transformers import pipeline

pipe = pipeline("text-to-speech", model="shahvandit/qwen3-tts-customvoice-hf", device_map="auto")
conversation = [{"role": "user", "content": "Hello from the pipeline."}]
result = pipe(conversation, processor_kwargs={"speaker": "Ryan", "language": "English"})
waveform, sampling_rate = result["audio"], result["sampling_rate"]
```

### Built-in Voices and Language

CustomVoice checkpoints include named speakers. Pass the speaker and the language through `processor_kwargs`: the
processor writes them into the prompt.

```python
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "shahvandit/qwen3-tts-customvoice-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, device_map="auto")

conversation = [{"role": "user", "content": "Welcome to the future of voice technology."}]
inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    add_generation_prompt=True,
    processor_kwargs={"speaker": "Ryan", "language": "English"},
).to(model.device)
outputs = model.generate(**inputs, do_sample=True, top_p=0.9, subtalker_top_p=0.9)
audio = processor.decode(outputs.audio_codes, outputs.audio_codes_mask)
processor.save_audio(audio, "output_ryan.wav")
```

### Voice Design

VoiceDesign checkpoints take a natural-language description in a `system` message.

```python
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "shahvandit/qwen3-tts-voicedesign-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, device_map="auto")

conversation = [
    {"role": "system", "content": "A warm, friendly female voice speaking at a calm pace."},
    {"role": "user", "content": "Good morning! Today is a beautiful day."},
]
inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    add_generation_prompt=True,
).to(model.device)
outputs = model.generate(**inputs)
audio = processor.decode(outputs.audio_codes, outputs.audio_codes_mask)
processor.save_audio(audio, "output_voice_design.wav")
```

### Voice Cloning

For speaker-embedding cloning, include a reference recording in the user message. Pass mono audio sampled at 24 kHz.

```python
from datasets import Audio, load_dataset
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "shahvandit/qwen3-tts-base-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, device_map="auto")

dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
dataset = dataset.cast_column("audio", Audio(sampling_rate=24000))
reference_audio = dataset[0]["audio"]["array"]

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Speak this in the reference voice."},
            {"type": "audio", "audio": reference_audio},
        ],
    }
]
inputs = processor.apply_chat_template(
    conversation, tokenize=True, return_dict=True, add_generation_prompt=True
).to(model.device)
outputs = model.generate(**inputs)
audio = processor.decode(outputs.audio_codes, outputs.audio_codes_mask)
processor.save_audio(audio, "output_cloned.wav")
```

For in-context cloning, the original's default cloning mode, put the reference transcript and recording in earlier
turns, followed by the text to speak:

```python
from datasets import Audio, load_dataset
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "shahvandit/qwen3-tts-base-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, device_map="auto")

dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
dataset = dataset.cast_column("audio", Audio(sampling_rate=24000))
reference = dataset[0]

conversation = [
    {"role": "user", "content": reference["text"]},
    {"role": "assistant", "content": [{"type": "audio", "audio": reference["audio"]["array"]}]},
    {"role": "user", "content": "Text to speak in that voice."},
]
inputs = processor.apply_chat_template(
    conversation, tokenize=True, return_dict=True, add_generation_prompt=True
).to(model.device)
outputs = model.generate(**inputs)
audio = processor.decode(outputs.audio_codes, outputs.audio_codes_mask)
processor.save_audio(audio, "output_in_context.wav")
```

### Training

For supervised fine-tuning, add the target recording as an `assistant` audio turn after its transcript, with a
reference recording of the voice. The processor encodes the target into codec labels and extracts the speaker
features; the model returns the combined first-codebook and residual-codebook loss.

```python
from datasets import Audio, load_dataset
from transformers import AutoModelForTextToWaveform, AutoProcessor

model_id = "shahvandit/qwen3-tts-base-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, device_map="auto")
model.train()

dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
dataset = dataset.cast_column("audio", Audio(sampling_rate=24000))
reference_audio = dataset[0]["audio"]["array"]
target = dataset[1]

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": target["text"]},
            {"type": "audio", "audio": reference_audio},
        ],
    },
    {"role": "assistant", "content": [{"type": "audio", "audio": target["audio"]["array"]}]},
]
inputs = processor.apply_chat_template(conversation, tokenize=True, return_dict=True).to(model.device)
outputs = model(**inputs)
outputs.loss.backward()
```

Train in float32 or bfloat16: some MLP activations of the code predictor exceed the range of float16. For larger
datasets, pass precomputed `audio_codes` and `speaker_embeddings` to the processor instead of re-encoding the recordings
at every step.

Generation options are passed to `generate` or saved in `generation_config.json`; call-time options take precedence.
Residual-codebook sampling has separate `subtalker_dosample`, `subtalker_top_k`, `subtalker_top_p`, and
`subtalker_temperature` settings.

### Torch compile

With a static cache, `generate` compiles the language model's decoding step with `torch.compile`. The first calls
compile it, so run a few warmup calls before measuring.

```python
import torch
from transformers import AutoModelForTextToWaveform, AutoProcessor, CompileConfig

model_id = "shahvandit/qwen3-tts-customvoice-hf"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForTextToWaveform.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

conversation = [{"role": "user", "content": "Compiled generation sounds the same, only faster."}]
inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    add_generation_prompt=True,
    processor_kwargs={"speaker": "Ryan", "language": "English"},
).to(model.device)
generate_kwargs = dict(
    **inputs,
    max_new_tokens=256,
    cache_implementation="static",
    compile_config=CompileConfig(mode="default", dynamic=False),
)

with torch.inference_mode():
    for _ in range(3):  # warmup
        model.generate(**generate_kwargs)
    outputs = model.generate(**generate_kwargs)
audio = processor.decode(outputs.audio_codes, outputs.audio_codes_mask)
processor.save_audio(audio, "output_compiled.wav")
```

## Qwen3TTSConfig

[[autodoc]] Qwen3TTSConfig

## Qwen3TTSSpeakerEncoderConfig

[[autodoc]] Qwen3TTSSpeakerEncoderConfig

## Qwen3TTSCodePredictorConfig

[[autodoc]] Qwen3TTSCodePredictorConfig

## Qwen3TTSCodePredictorModel

[[autodoc]] Qwen3TTSCodePredictorModel

## Qwen3TTSCodePredictorForConditionalGeneration

[[autodoc]] Qwen3TTSCodePredictorForConditionalGeneration


## Qwen3TTSProcessor

[[autodoc]] Qwen3TTSProcessor
    - __call__
    - apply_chat_template
    - decode
    - save_audio

## Qwen3TTSModel

[[autodoc]] Qwen3TTSModel
    - forward
    - embed_text
    - embed_audio_frames
    - get_audio_features
    - get_inputs_embeds

## Qwen3TTSForConditionalGeneration

[[autodoc]] Qwen3TTSForConditionalGeneration
    - forward
    - generate


## Qwen3TTSFeatureExtractor

[[autodoc]] Qwen3TTSFeatureExtractor
