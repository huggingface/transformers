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
*This model was contributed to Hugging Face Transformers on 2026-12-16.*

# Praxis-1

[Praxis-1](https://github.com/runwayml/praxis-1-oss) is a world action model from Runway. It predicts the next video frames and robot actions together using flow matching. The video encoder processes a text instruction, an anchor frame and a window of video latents. The video decoder predicts the velocity of the latents. An action expert reads eight intermediate encoder layers and predicts the velocity of the action tokens.

Use [LeRobot](https://huggingface.co/docs/lerobot/praxis) for camera preprocessing, robot state normalization and conversion from normalized actions to commands. The Transformers model accepts encoded inputs. It has no tokenizer or image processor of its own.

## Sample a chunk

The following example runs on CPU with a small random model. It shows the shapes for a single DROID chunk. The sampled values have no physical meaning.

```python
import torch
from transformers import PraxisConfig, PraxisForConditionalGeneration

video = dict(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    first_k_dense_replace=1, num_local_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
)
config = PraxisConfig(
    encoder_config={**video, "tap_layers": [0, 1]},
    decoder_config=video,
    action_expert_config=dict(
        encoder_hidden_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=4, head_dim=8,
    ),
)
model = PraxisForConditionalGeneration(config).eval()
result = model.sample_actions(
    text_embeds=torch.randn(1, 8, 2048),
    anchor_latents=torch.randn(1, 48, 1, 4, 6),
    proprio=torch.randn(1, 1, 10),
    return_video=True,
)
print(result.actions.shape)  # torch.Size([1, 6, 40])
print(result.video_latents.shape)  # torch.Size([1, 48, 6, 4, 6])
```

By default, sampling skips the final video decoding step. Set `return_video=True` to get the predicted video latents too. To condition on previous chunks, pass their latents in temporal order as `clean_latents` and provide one `proprio` vector per chunk, including the current chunk. The sampler returns only the newest chunk.

## Use the DROID checkpoint

Request access to the [DROID checkpoint](https://huggingface.co/runwayml/praxis-1-droid-lerobot) and sign in with `hf auth login`. The 27B model requires about 54 GB for the weights alone in bfloat16. The following example uses synthetic inputs with the spatial dimensions of the DROID camera pair.

```python
import torch
from transformers import PraxisForConditionalGeneration

model = PraxisForConditionalGeneration.from_pretrained(
    "runwayml/praxis-1-droid-lerobot", dtype=torch.bfloat16, device_map="cuda"
).eval()
options = {"device": model.device, "dtype": model.dtype}
result = model.sample_actions(
    text_embeds=torch.randn(1, 8, 2048, **options),
    negative_text_embeds=torch.randn(1, 1, 2048, **options),
    anchor_latents=torch.randn(1, 48, 1, 14, 52, **options),
    proprio=torch.randn(1, 1, 10, **options),
)
print(result.actions.shape)  # torch.Size([1, 6, 40])
```

For real observations, replace the random tensors with the following inputs on the model device.

- `text_embeds` contains the instruction's Qwen3.5-2B hidden states from layer `-3`. Pass the encoded blank instruction as `negative_text_embeds` to enable classifier-free guidance.
- `anchor_latents` contains one normalized Wan2.2 VAE frame with 48 channels. The model applies its own 2×2 patching. If your LeRobot encoder returns a 192-channel policy latent, convert it with `from_policy_latent` from `lerobot.policies.praxis.praxis_core.vae` before calling the model. The same conversion applies to `clean_latents`.
- `proprio` contains the normalized robot state at each chunk boundary. DROID uses 10 values per state. Its six output tokens each pack four 10-dimensional actions.

## Run the LeRobot policy

With a version of LeRobot that includes Praxis, use the policy to turn camera images and a seven-value DROID state into a single command. Run this example separately from the previous one to avoid loading the weights twice.

```python
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.praxis.modeling_praxis import PraxisPolicy

policy = PraxisPolicy.from_pretrained("runwayml/praxis-1-droid-lerobot").eval()
preprocess, postprocess = make_pre_post_processors(policy.config, None)
policy.reset()
observation = {
    "observation.images.exterior": torch.rand(1, 3, 288, 512),
    "observation.images.wrist": torch.rand(1, 3, 288, 512),
    "observation.state": torch.tensor([[0.5, 0.0, 0.4, torch.pi, 0.1, 0.2, 0.0]]),
    "task": ["Pick up the red cube."],
}
command = postprocess(policy.select_action(preprocess(observation)))
print(command.shape)  # torch.Size([1, 7])
```

Call `select_action` with each new observation. The policy manages the action queue and context window. Call `reset()` at the start of each episode.

## PraxisConfig

[[autodoc]] PraxisConfig

## PraxisVideoConfig

[[autodoc]] PraxisVideoConfig

## PraxisActionExpertConfig

[[autodoc]] PraxisActionExpertConfig

## PraxisModel

[[autodoc]] PraxisModel
    - forward

## PraxisActionExpertModel

[[autodoc]] PraxisActionExpertModel
    - forward

## PraxisForConditionalGeneration

[[autodoc]] PraxisForConditionalGeneration
    - forward
    - sample_actions
