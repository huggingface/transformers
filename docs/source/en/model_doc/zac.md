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

# ZAC-1

## Overview

ZAC-1 is a neural audio codec by [Zyphra](https://huggingface.co/Zyphra): a causal transformer encoder and decoder around residual vector quantization, with one semantic codebook distilled from Wav2Vec2-BERT and nine acoustic ones, that turns 44.1 kHz speech into 15 frames per second of discrete codes and back, and serves as the audio tokenizer of the ZONOS3 models.

## Architecture

ZAC-1 is the codec introduced in the [ZONOS3-Mini technical report](https://huggingface.co/papers/2611.16525). It represents 44.1 kHz audio as 10 codes of 4096 entries per frame at 15 frames per second (1.8 kbit/s).

- **Dual encoding**, following [DualCodec](https://huggingface.co/papers/2505.13000): the first codebook is semantic, quantizing layer-16 features of a frozen [w2v-BERT 2.0](https://huggingface.co/papers/2308.11596) passed through ConvNeXt blocks; the other nine are residual codebooks over what the acoustic encoder adds.
- **Encoder and decoder** are a symmetric cascade of causal, local-attention transformer stages at 240, 120, 60, 30 and 15 Hz, with a convolutional stem of [DAC](https://huggingface.co/papers/2306.06546)-like residual units.
- **Synthesis** uses two [Vocos](https://huggingface.co/papers/2306.00814)-style iSTFT heads at different resolutions, so the decoder is causal and can stream.

The checkpoint in Transformers uses the pruned "keep-2" decoder (144M parameters).

> [!TIP]
> The original implementation runs on GPU with [torch.autocast](https://pytorch.org/docs/stable/amp.html#torch.autocast) in bfloat16. Wrap the `encode` and `decode` calls in an autocast context to reproduce its outputs. Under autocast, a clip can get slightly different codes alone and in a padded batch (numerical precision).
>
> ```python
> with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
>     encoded = model.encode(**inputs)
> ```

## Usage

```python
import torch
from datasets import Audio, load_dataset
from transformers import AutoFeatureExtractor, AutoModel


model_id = "Zyphra/ZAC-1"
revision = "refs/pr/1"  # TODO: drop at release
feature_extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=revision)
model = AutoModel.from_pretrained(model_id, revision=revision, device_map="auto")

dataset = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
dataset = dataset.cast_column("audio", Audio(sampling_rate=feature_extractor.sampling_rate))
audio = [dataset[i]["audio"]["array"] for i in range(3)]

inputs = feature_extractor(
    audio,
    sampling_rate=feature_extractor.sampling_rate,
    return_tensors="pt",
).to(model.device)

with torch.no_grad():
    encoded = model.encode(**inputs)
    decoded = model.decode(encoded.audio_codes, encoded.audio_codes_mask)

audio_values = [values[mask] for values, mask in zip(decoded.audio_values, decoded.audio_values_mask)]
```

## ZacConfig

[[autodoc]] ZacConfig

## ZacEncoderConfig

[[autodoc]] ZacEncoderConfig

## ZacDecoderConfig

[[autodoc]] ZacDecoderConfig

## ZacFeatureExtractor

[[autodoc]] ZacFeatureExtractor
    - __call__

## ZacModel

[[autodoc]] ZacModel
    - encode
    - decode
    - forward

## ZacEncoderModel

[[autodoc]] ZacEncoderModel
    - forward

## ZacDecoderModel

[[autodoc]] ZacDecoderModel
    - forward
