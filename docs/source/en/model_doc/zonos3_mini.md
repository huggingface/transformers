<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-18.*

# ZONOS3-Mini

## Overview

ZONOS3-Mini is a multilingual text-to-speech model by [Zyphra](https://huggingface.co/Zyphra): a decoder-only language model that mixes attention and gated DeltaNet layers and predicts the ten delayed [ZAC-1](./zac) codebooks frame by frame, to synthesize speech from text and clone a voice from a short clip or a speaker embedding.

## Architecture

ZONOS3-Mini is described in the [ZONOS3-Mini technical report](https://huggingface.co/papers/2611.16525): 886M parameters, 100M active per token. It is a decoder-only model that predicts the ten [ZAC-1](./zac) codebooks of each frame in parallel, with a delay of one frame per codebook.

- **Backbone**: 11 layers of width 1024. Nine are [Gated DeltaNet](https://huggingface.co/papers/2412.06464) mixers; layers 4 and 8 are causal attention with grouped queries, query-key normalization, RoPE and a [gated output](https://huggingface.co/papers/2505.06708). The layout is the one of [Qwen3-Next](./qwen3_next), which the implementation builds on.
- **Feed-forward**: a mixture of 64 experts, two per token, working in a 256-dimension latent space.
- **[Attention residuals](https://huggingface.co/papers/2603.15031)**: each sublayer reads a learned mix of all earlier sublayer outputs instead of the last one.
- **Voice**: either a 192-dimension embedding from an [MECT](https://huggingface.co/papers/2609.24061) speaker encoder (convolutions, a mixture-of-experts transformer, attentive statistics pooling), or the codec codes of a reference clip placed before the text.
- **Text**: an 8192-entry [SuperBPE](https://huggingface.co/papers/2503.13423) tokenizer.

## Usage

The model reads normalized text, where numbers, dates, currencies and units are written out as words: "The meeting is on 12/03/2024 and costs $45.50." is read as "The meeting is on december third twenty twenty four and costs forty five dollars fifty cents.". This goes beyond what a tokenizer's normalizer usually does (it depends on the language and rewrites whole expressions), so the processor does it with Zyphra's library, [`zyphra_textnorm`](https://pypi.org/project/zyphra-textnorm/), when given the `language` of the text. For text already in spoken form, pass `text_normalization=False` instead.

```bash
pip install zyphra-textnorm
```

### Text-to-speech

```python
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Hello! This is ZONOS3-Mini running in Transformers."}
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en"},
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output.wav")
```

### Voice

The checkpoint ships 27 voices (`voices/<Name>.safetensors`, listed in [voices/voices.json](https://huggingface.co/Zyphra/ZONOS3-Mini/blob/main/voices/voices.json)), each holding the codes of a reference clip.

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

voice = load_file(hf_hub_download(model_id, "voices/Savannah.safetensors", revision=revision))
# an empty `audio` item marks the voice
conversation = [
    {
        "role": "user",
        "content": [
            {"type": "audio"},
            {"type": "text", "text": "Hello! This is one of the voices of ZONOS3-Mini."},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en", "speaker_audio_codes": [voice["codes"]]},
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_voice.wav")
```

A voice file also holds a speaker `embedding`. Passed as `speaker_embeddings`, the voice takes a single token of the prompt:

```python
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

voice = load_file(hf_hub_download(model_id, "voices/Savannah.safetensors", revision=revision))
# an empty `audio` item marks the voice
conversation = [
    {
        "role": "user",
        "content": [
            {"type": "audio"},
            {"type": "text", "text": "The same voice, from its speaker embedding."},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en", "speaker_embeddings": voice["embedding"][None]},
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_voice_embedding.wav")
```

To get the speaker embedding of your own clip, run the speaker encoder on it:

```python
import torch
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration
from transformers.audio_utils import load_audio


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

sampling_rate = processor.feature_extractor.sampling_rate
audio = load_audio(
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
    sampling_rate=sampling_rate,
)
features = processor.feature_extractor(audio, sampling_rate=sampling_rate, return_tensors="pt").to(model.device)
with torch.no_grad():
    speaker_embeddings = model.get_speaker_embeddings(
        features.input_features, features.input_features_mask
    ).speaker_embeddings

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "audio"},
            {"type": "text", "text": "This voice comes from the speaker embedding of a clip."},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en", "speaker_embeddings": speaker_embeddings},
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_speaker_embedding.wav")
```

### Voice cloning

```python
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "url": "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
            },
            {"type": "text", "text": "This voice was cloned from a short clip."},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en"},
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_voice_cloning.wav")
```

### Speaker guidance

```python
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {
                "type": "audio",
                "url": "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/en-Carter_man.wav",
            },
            {"type": "text", "text": "Speaker guidance strengthens the cloned voice."},
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en"},
).to(model.device)

outputs = model.generate(**inputs, guidance_scale=1.5, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_speaker_guidance.wav")
```

### Speaking rate, loudness and bandwidth

Three properties of the speech can be requested with `condition_values`. Each value is mapped to the closest bucket the model was trained with; a property that is not given is left for the model to choose.

| Name | Unit | Range of the buckets |
|---|---|---|
| `speaking_rate` | UTF-8 bytes of text per second | 6.5 to 29.3 (30 buckets) |
| `loudness` | LUFS | -29.8 to -16.0 (10 buckets) |
| `fmax` | highest frequency of the audio, in Hz | 8,400 to 19,900 (10 buckets) |

```python
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversation = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "A little faster, please."}
        ],
    }
]

inputs = processor.apply_chat_template(
    conversation,
    tokenize=True,
    return_dict=True,
    processor_kwargs={
        "language": "en",
        "condition_values": {"speaking_rate": 20.0, "loudness": -20.0, "fmax": 20000.0},
    },
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, "output_conditions.wav")
```

### Batched inference

```python
from transformers import AutoModel, AutoProcessor, Zonos3MiniForConditionalGeneration


model_id = "Zyphra/ZONOS3-Mini"
revision = "refs/pr/7"  # TODO: drop at release
codec = AutoModel.from_pretrained("Zyphra/ZAC-1", revision="refs/pr/1", device_map="auto")  # TODO: drop at release
processor = AutoProcessor.from_pretrained(model_id, revision=revision, audio_tokenizer=codec, device_map="auto")
model = Zonos3MiniForConditionalGeneration.from_pretrained(model_id, revision=revision, device_map="auto")

conversations = [
    [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "The first sentence."}
            ],
        }
    ],
    [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "A second, somewhat longer sentence."}
            ],
        }
    ],
]

inputs = processor.apply_chat_template(
    conversations,
    tokenize=True,
    return_dict=True,
    processor_kwargs={"language": "en"},
).to(model.device)

outputs = model.generate(**inputs, return_dict_in_generate=True)
audio = processor.decode(outputs.audio_sequences, outputs.sequences)
processor.save_audio(audio, ["output_0.wav", "output_1.wav"])
```

## Zonos3MiniConfig

[[autodoc]] Zonos3MiniConfig

## Zonos3MiniSpeakerEncoderConfig

[[autodoc]] Zonos3MiniSpeakerEncoderConfig

## Zonos3MiniFeatureExtractor

[[autodoc]] Zonos3MiniFeatureExtractor
    - __call__

## Zonos3MiniProcessor

[[autodoc]] Zonos3MiniProcessor
    - __call__
    - decode
    - save_audio

## Zonos3MiniSpeakerEncoderModel

[[autodoc]] Zonos3MiniSpeakerEncoderModel
    - forward

## Zonos3MiniModel

[[autodoc]] Zonos3MiniModel
    - forward

## Zonos3MiniForConditionalGeneration

[[autodoc]] Zonos3MiniForConditionalGeneration
    - forward
    - generate
