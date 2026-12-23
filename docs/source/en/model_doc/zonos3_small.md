<!--Copyright 2026 Zyphra and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-17.*

# ZONOS3-Small

## Overview

ZONOS3-Small is an audio-language model by [Zyphra](https://huggingface.co/Zyphra): the [ZONOS3-Mini](./zonos3_mini) language model with an audio encoder in place of the speaker encoder and a text head next to the audio one, so the same model reads text and audio and writes either, for speech synthesis, speech recognition, audio captioning, chat about audio, and sound generation.

## Architecture

ZONOS3-Small scales the [ZONOS3-Mini](./zonos3_mini) architecture ([technical report](https://huggingface.co/papers/2611.16525)) and makes it read audio and write text.

- **Backbone**: 48 layers of width 2560 in the same pattern, three [Gated DeltaNet](https://huggingface.co/papers/2412.06464) layers then one attention layer, with 256-expert feed-forwards (eight per token).
- **Wave encoder**: transformer stages over patches of the 44.1 kHz waveform, with attention limited to a sliding window, give one latent per 2940 samples of the audio the model listens to.
- **Audio encoder**: a 16-layer bidirectional transformer over these latents replaces Mini's speaker encoder; the same encoder reads a voice reference, a recording to transcribe or a sound to describe.
- **Two heads**: a text head next to the per-codebook audio heads.
- **Block [attention residuals](https://huggingface.co/papers/2603.15031)**: sublayers mix blocks of four layers instead of every earlier output.

## Usage

### Text-to-speech

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Hello! This is ZONOS3-Small running in Transformers."}
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    task="tts",
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output.wav")
```

### Voice cloning

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "[speaker:1]"},
            {
                "type": "audio",
                "url": "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
            },
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "This voice was cloned from a short clip."}
        ],
    },
]

inputs = processor.apply_chat_template(
    conversation,
    task="tts",
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_voice_cloning.wav")
```

### Voice design

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "Create a voice: a calm, low-pitched male narrator."}
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Good evening. Tonight we look at the stars above the quiet desert."}
        ],
    },
]

inputs = processor.apply_chat_template(
    conversation,
    task="tts",
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_voice_design.wav")
```

### Dialogue

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "[speaker:1] A cheerful young woman. [speaker:2] A calm older man with a deep voice."}
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "[speaker:1] Did you hear the news? [speaker:2] No, what happened? [speaker:1] We won the first prize!"}
        ],
    },
]

inputs = processor.apply_chat_template(
    conversation,
    task="tts",
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_dialogue.wav")
```

### Prompting

Control the speech from the text and the system message:

- `[laughs]`, `[sighs]` or any short description in square brackets in the text adds a sound or changes the delivery.
- `[pause:1.5]` in the text pauses for 1.5 seconds. Pass `pauses=True` to `apply_chat_template` with it.
- A system message such as `"Whispering, close to the microphone."` sets the delivery or the recording conditions.

### Speech recognition

Pass `prompt` to change the output, for example `prompt="Translate the speech into French."` for a translation.

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

inputs = processor.apply_transcription_request(
    audio="https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False)
text = processor.decode_text(outputs[:, inputs["input_ids"].shape[1] :])
print(text)
```

### Audio captioning

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "url": "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
            }
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    task="caption",
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False)
text = processor.decode_text(outputs[:, inputs["input_ids"].shape[1] :])
print(text)
```

### Audio chat

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "url": "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
            },
            {"type": "text", "text": "What is the speaker saying, and how do they sound?"},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False)
text = processor.decode_text(outputs[:, inputs["input_ids"].shape[1] :])
print(text)
```

### Sound generation

State the length of the clip in the prompt, as in the prompts the model was trained on.

```python
from transformers import AutoProcessor, Zonos3SmallForConditionalGeneration


model_id = "Zyphra/ZONOS3-Small"
revision = "refs/pr/4"  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map="auto")
model = Zonos3SmallForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "system",
        "content": [
            {"type": "text", "text": "A man laughing out loud.\nDuration: 5 s."}
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    task="generate",
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=150, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_sound.wav")
```

## Zonos3SmallConfig

[[autodoc]] Zonos3SmallConfig

## Zonos3SmallAudioEncoderConfig

[[autodoc]] Zonos3SmallAudioEncoderConfig

## Zonos3SmallWaveEncoderConfig

[[autodoc]] Zonos3SmallWaveEncoderConfig

## Zonos3SmallProcessor

[[autodoc]] Zonos3SmallProcessor
    - __call__
    - apply_transcription_request
    - build_delay_pattern
    - revert_delay_pattern
    - decode
    - decode_text
    - save_audio

## Zonos3SmallPreTrainedModel

[[autodoc]] Zonos3SmallPreTrainedModel

## Zonos3SmallAudioEncoder

[[autodoc]] Zonos3SmallAudioEncoder
    - forward

## Zonos3SmallModel

[[autodoc]] Zonos3SmallModel
    - forward
    - get_audio_features

## Zonos3SmallForConditionalGeneration

[[autodoc]] Zonos3SmallForConditionalGeneration
    - forward
    - get_audio_features
    - generate
