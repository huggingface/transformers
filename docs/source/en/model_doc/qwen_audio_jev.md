# Qwen-Audio-Jev

*This model was contributed to Hugging Face Transformers on 2026-12-14.*

Qwen-Audio-Jev makes decisions about audio, not transcripts. Base uses a
mixture-of-experts text decoder; Tiny uses a dense decoder. Both support choice
among named options, a binary probability (Noul), and ordered scores. Only Tiny
has the trained 160 ms streaming decision marker. Neither uses a generative LM head.
See the [reference implementation and sample audio](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/d8b50fd5b5f68356b8e96b9e5b4386071ae21f39/examples).
The published checkpoints are [Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny)
and [Jev](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev). Start with Tiny: its
BF16 weights occupy about 1.85 GB on disk, versus about 69.7 GB for the full model.
Allow additional device memory for activations; disk size is not a VRAM guarantee.

Use a complete local checkpoint with its aligned tokenizer, mel_filters.npz and
safetensors. Install the optional PyAV audio decoder (`pip install av`).
The processor decodes the first audio stream in a local file to 16 kHz mono;
it does not launch a subprocess or open playlists, remote links, or secondary files.
PCM WAV is a suitable first input. The following example requires a BF16-capable CUDA GPU,
an absolute JEV_CHECKPOINT directory, and JEV_AUDIO pointing to a readable local
clip. It does not fetch weights or execute checkpoint-provided Python code.

```python
import os
import torch
from transformers import AutoModelForDecision, AutoProcessor

root = os.environ["JEV_CHECKPOINT"]
processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
model = AutoModelForDecision.from_pretrained(
    root, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
    device_map={"": "cuda:0"}, attn_implementation="sdpa",
).eval()
options = ["speech", "music"]
inputs = processor({"task": "choice", "audio": os.environ["JEV_AUDIO"],
                    "question": "Which sound is present?", "criteria": options})
with torch.inference_mode():
    logits = model(**inputs.to("cuda:0")).choice_logits[0, :len(options)]
    print(dict(zip(options, logits.float().softmax(-1).tolist())))
```

The two values sum to approximately one. They are probabilities over the supplied
options, not confidence that the recording is in-domain. Use sigmoid on noul_logits,
and softmax on the active score levels of score_logits. For Tiny streaming use
streaming_inputs from the model's streaming_jev module; it returns packed inputs
and the original sample count. Each step covers 2560 mono samples at 16 kHz;
the final partial step is rejected unless padding is explicitly enabled.

## Decision pipeline

Use the same local checkpoint and processor with the [decision pipeline](../main_classes/pipelines#transformers.DecisionPipeline).
Name the clip in `state` and put its local path in `assets`. Each question gets its own audio prompt.
The pipeline returns answers keyed by question name.

```python
from transformers import pipeline

decide = pipeline("decision", model=model, processor=processor, tokenizer=processor.tokenizer)
answers = decide({
    "state": "clip",
    "assets": {"clip": os.environ["JEV_AUDIO"]},
    "questions": {
        "sound": {"type": "choice", "instructions": "Which sound is present?",
                  "criteria": {"speech": "speech", "music": "music"}},
        "speech": {"type": "noul", "instructions": "Is speech present?"},
    },
})
print(answers["sound"]["probabilities"])
print(answers["speech"]["noul"])
```

For two recordings, supply both paths in `assets` and set `state` to
`{"audio": [{"id": "first", "role": "reference"}, {"id": "second", "role": "comparison"}]}`.
The prompt refers to the clips as `audio_0` and `audio_1` in this order.

## QwenAudioJevConfig

[[autodoc]] QwenAudioJevConfig

## QwenAudioJevProcessor

[[autodoc]] QwenAudioJevProcessor
    - __call__

## QwenAudioJevForAudioDecision

[[autodoc]] QwenAudioJevForAudioDecision
    - forward
