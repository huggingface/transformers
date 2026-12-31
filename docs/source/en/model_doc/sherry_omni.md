# SherryOmni 1.0

SherryOmni combines a Qwen4Exp language model with a continuous FastConformer
audio encoder and a speech decoder. There is no transcription step between
the encoder and the language model. The acoustic projector pairs adjacent
frames within each clip. The language model uses the original token IDs
for its n-gram lookup, including at the projected audio positions.

## Local inference

Use the Transformers build containing SherryOmni and a compatible local SherryOmni 1.0 snapshot.
The example constructs a metadata-only model to plan placement before
loading the weights. The n-gram shards stay in host memory. Moving the whole
model to CUDA would also move that table.

The checkpoint determines the acoustic layout. A configuration with
`acoustic_adapter_rank=0` stores dense attention projections. Earlier
snapshots include the residual projections in the same weight index.
Keep the configuration and weights together; changing the rank does not
convert a checkpoint.

```python
import torch
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

path = "./sherryomni-1.0"
processor = AutoProcessor.from_pretrained(path)
config = AutoConfig.from_pretrained(path)
with torch.device("meta"):
    skeleton = AutoModelForMultimodalLM.from_config(config, dtype=torch.bfloat16)
model = AutoModelForMultimodalLM.from_pretrained(
    path, dtype=torch.bfloat16, device_map=skeleton.single_device_map("cuda:0")
)

messages = [{"role": "user", "content": "Say good morning in Spanish."}]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, reasoning_effort="off"
)
inputs = processor(text=prompt, return_tensors="pt").to("cuda:0")
ids, waveform = model.generate(
    **inputs, max_new_tokens=64, return_audio=True, processor=processor, speaker="alba"
)
print(processor.tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

For audio input, put `{"type": "audio"}` in the message's content list
and pass `audio=[waveform_16khz]` when calling the processor. Supply one
finite mono array per marker, in conversation order, 20 ms to 30 seconds each.
The output waveform is sampled at 24 kHz. Speech output supports one
conversation at a time and uses Dave by default. Other speakers are Alba,
Bruno, Clara, Mateo and Piper. Omit `return_audio` for text generation.

The development checkpoint validation run used one 96 GB GPU (about 76.2 GiB allocated for
the loaded model) and 128 host n-gram shards (about 38.2 GiB before runtime
overhead). Install PyTorch, Accelerate and the audio dependencies of this
Transformers build. For offline use, set `HF_HUB_OFFLINE=1` and point
`path` to the extracted snapshot, including `speech_tokenizer/`.
`processor.save_pretrained()` saves both tokenizers.

For cached turns, pass a cache for an exact prefix ending outside an audio
clip, plus the complete processed conversation and its attention mask.
Only uncached clips are encoded. Alternatively, pass just the suffix with
its new clips and an attention mask covering the full sequence.

The speech prompt uses only the last user turn and the visible answer.
It retains the end of long user messages to leave room for speech generation.
If generation stops inside reasoning or emits a tool call, `return_audio=True`
returns an empty waveform. The returned token sequence still contains the
original model output. The application is responsible for parsing and
validating calls, executing tools and passing results back to the model.

For example, after validating a weather call, append both messages to
the original conversation. Pass decoded arguments as a dictionary and
use the same ID for the call and its result. The temperature here is a
test fixture.

```python
messages = [
    {"role": "user", "content": "What is the temperature in Madrid?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": {"city": "Madrid"}}}
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": '{"temperature_c": 17}'},
]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, reasoning_effort="low", tool_choice="none"
)
```

Use the resulting prompt for the next generation. For audio history,
pass the original clips again in marker order.

## SherryOmniConfig

[[autodoc]] SherryOmniConfig

## SherryOmniProcessor

[[autodoc]] SherryOmniProcessor
    - __call__

## SherryOmniForConditionalGeneration

[[autodoc]] SherryOmniForConditionalGeneration
    - forward
    - generate
