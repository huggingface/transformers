# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

import copy
import functools
import importlib.util
import inspect
import itertools
import re
import tempfile

import pytest
import torch
from parameterized import parameterized

from transformers import GenerationConfig, set_seed
from transformers.exporters.base import ExportedModel
from transformers.exporters.decompose import (
    _MODALITY_SPECS,
    decode_graph_name,
    decompose_for_generation,
    decompose_multimodal,
    is_multimodal,
)
from transformers.exporters.exporter_dynamo import DynamoConfig, DynamoExporter
from transformers.exporters.exporter_executorch import ExecutorchConfig, ExecutorchExporter
from transformers.exporters.exporter_mlx import MLXConfig, MLXExporter
from transformers.exporters.exporter_onnx import OnnxConfig, OnnxExporter
from transformers.exporters.exporter_openvino import OpenVINOConfig, OpenVINOExporter
from transformers.exporters.multimodal import ExportedMultimodalModel
from transformers.exporters.utils import (
    cast_leaf_tensors,
    get_leaf_tensors,
    module_device,
    module_dtype,
    openvino_feed,
)
from transformers.testing_utils import (
    require_executorch,
    require_mlx,
    require_onnxruntime,
    require_onnxscript,
    require_openvino,
    require_torch_greater_or_equal,
    set_config_for_less_flaky_test,
    set_model_for_less_flaky_test,
    slow,
    torch_device,
)
from transformers.utils import is_executorch_available


# ──────────────────────────── skip lists ────────────────────────────
#
# A single mapping ``EXPORT_SKIPS[scope][model_class_name] = reason`` drives every skip.
# ``scope`` is a dotted path that narrows from broad (``"all"`` — every backend, every variant)
# to specific (``"onnx.generate"``, ``"onnx.dynamic"``, ``"openvino"``, …). At test time
# ``_should_skip`` walks the scopes that match the current ``(backend, generate, dynamic)``
# triple and returns ``True`` as soon as the model is found in any of them. Reasons live next
# to the model name so the "why" travels with the entry.
#
# A scope may also carry an ``.exactness`` suffix (``"exactness"``, ``"openvino.exactness"``, …).
# Those entries do not skip the test: the model is still exported and run, only the comparison
# against eager is dropped. Use them when the comparison itself is meaningless — a forward that
# draws its own randomness does not even agree with itself between two eager calls — so that a real
# export break still fails instead of hiding behind a full skip.
#
# Adding a new skip: pick the most specific scope that applies and add a ``"Name": "reason"``
# entry. Add a new scope key if the existing ones don't fit.


EXPORT_SKIPS: dict[str, dict[str, str]] = {
    # Every backend, every variant.
    "all": {
        "Llama4Model": ("Not supported for an old model, too much work if we refactor it like qwen."),
        "Llama4ForConditionalGeneration": (
            "Not supported for an old model, too much work if we refactor it like qwen."
        ),
        "VideoMAEForPreTraining": (
            "Computes loss even when `return_loss=False`, hitting a data-dependent guard in "
            "`mse_loss`. TODO: skip loss when labels aren't provided."
        ),
        "OpenAIPrivacyFilterModel": (
            "`get_correct_experts_implementation` defaults to `eager` because the model is "
            "sensitive to accumulation order. Eager experts forward iterates over "
            "`expert_hit.nonzero()` (data-dependent shape). Users can opt into "
            "`set_experts_implementation('batched_mm')` to export."
        ),
        "OpenAIPrivacyFilterForTokenClassification": (
            "Same root cause as `OpenAIPrivacyFilterModel` — eager experts implementation."
        ),
    },
    # Exported and run as usual, but not compared against eager (see the ``.exactness`` note above).
    "exactness": {
        "VibeVoiceAsrModel": (
            "Its acoustic tokenizer is a VAE that samples inside the forward — `vae_std=0.625` of noise "
            "over latents whose mean magnitude is 1.7e-06 — so two eager runs on the same inputs differ "
            "by 0.037, more than the export gap itself. The exported graph returns the distribution's "
            "mean, since the RNG traces as zeros."
        ),
        "VibeVoiceAsrForConditionalGeneration": "Same VAE sampling as `VibeVoiceAsrModel`.",
        "LwDetrModel": "Same tied-`topk` selection as `DFineModel`.",
        "LwDetrForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "RfDetrModel": "Same tied-`topk` selection as `DFineModel`.",
        "RfDetrForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "RfDetrForInstanceSegmentation": "Same tied-`topk` selection as `DFineModel`.",
    },
    # Every backend, generate path only.
    "generate": {
        "Blip2ForConditionalGeneration": (
            "`generate()` delegates to the inner language model without calling top-level "
            "`forward()`, so `decompose_prefill_decode` can't capture inputs. "
            "TODO: route generate through top-level `forward()`."
        ),
        "InstructBlipForConditionalGeneration": "Same `generate()`-delegation as Blip2.",
        "InstructBlipVideoForConditionalGeneration": "Same `generate()`-delegation as Blip2.",
        "Kosmos2ForConditionalGeneration": "Same `generate()`-delegation as Blip2.",
        "RecurrentGemmaForCausalLM": (
            "Stores recurrent/conv state as module attributes (not a `Cache` object); "
            "`torch.export` can't carry that state between calls. "
            "TODO: refactor to a cache-based SSM pattern (like Mamba/Mamba2)."
        ),
        "MoshiForConditionalGeneration": (
            "`generate()` creates `blank_user_audio_codes` outside the traced forward and "
            "passes it as a kwarg; the resulting ONNX input has mismatched rank (scalar vs 3D). "
            "TODO: make `blank_user_audio_codes` part of the model state."
        ),
        "UdopForConditionalGeneration": (
            "Exported decoder output is missing `attention_mask` vs eager — encoder-decoder "
            "cross-attention mask doesn't flow through the generate decomposition correctly."
        ),
        "VoxtralRealtimeForConditionalGeneration": (
            "Exported prefill drops `cache.*.{keys,values,_sliding_window_tensor}` "
            "tensors that eager returns. Plain forward exports work. "
            "TODO: align generate-decomposition path with the realtime KV-cache shape."
        ),
        "Gemma3nForConditionalGeneration": (
            "KV-shared layers (`num_kv_shared_layers`) reuse cache entries from earlier layers; "
            "exported prefill returns only `logits` while eager surfaces the populated KV cache. "
            "Same shape as Voxtral. TODO: align the generate-decomposition path."
        ),
        "UnlimitedOcrForConditionalGeneration": (
            "The reference sliding window cache writes into `prefill_keys`/`keys`, which are views of a "
            "single contiguous buffer. The test exports models with grad enabled, so the first in-place write "
            "of grad-carrying states turns that buffer into a leaf requiring grad and the next write "
            "raises `a leaf Variable that requires grad is being used in an in-place operation`. Exporting in "
            "a `torch.no_grad` context works correctly. Alternatively, kv values have to be detached before "
            "updating the cache."
        ),
        "VibeVoiceForConditionalGeneration": (
            "Generation uses two forward calls with different input shapes (prefill + noise scheduler); "
            "`decompose_prefill_decode` can't capture the full generate path reliably, causing flaky "
            "CUDAGraphs / export failures. TODO: handle in a follow-up PR."
        ),
        # Refused by `decompose_for_generation`: the prefill step would need a graph of its own, a second copy of
        # the weights.
        "CohereAsrForConditionalGeneration": (
            "The decoder projects the cross-attention keys/values from the encoder output inside its forward, and "
            "neither the encoder graph nor the decode graph can write that cache. TODO: compute it in the encoder."
        ),
        "FSMTForConditionalGeneration": "Same cross-attention cache as `CohereAsrForConditionalGeneration`.",
        "Pix2StructForConditionalGeneration": "Same cross-attention cache as `CohereAsrForConditionalGeneration`.",
        "PPFormulaNetForConditionalGeneration": "Same cross-attention cache as `CohereAsrForConditionalGeneration`.",
        "IdeficsForVisionText2Text": (
            "Its gated cross-attention re-reads the image features on every step instead of caching their K/V. "
            "TODO: cache them, then compute them in the vision encoder graph."
        ),
        "GitForCausalLM": (
            "Its image encoder runs inside the forward on the prefill step only. TODO: expose the image features as "
            "an embedding prefix, so the image becomes a component of its own."
        ),
        "Kosmos2_5ForConditionalGeneration": "Same image encoder inside the forward as `GitForCausalLM`.",
        "PerceptionLMForConditionalGeneration": "Same as `GitForCausalLM`, for its video input.",
        "HiggsAudioV2ForConditionalGeneration": "Same as `GitForCausalLM`, for its audio input.",
    },
    # Every backend, dynamic-shape only.
    "dynamic": {
        "HieraForPreTraining": (
            "With `bool_masked_pos` set, `HieraEncoder.reroll` reshapes on the mask's unbacked token count, so "
            "dynamic shapes raise `GuardOnDataDependentSymNode` on `416*((u0//416)) < 2`. The other Hiera heads "
            "export fine under dynamic shapes, and every one of them exports under static shapes."
        ),
        "Sam2Model": (
            "`torch.export` of the Hiera vision backbone under dynamic shapes exceeds the 10-minute "
            "test timeout (12 attention blocks × 3 Q-pool stage transitions on symbolic H/W). Backend-"
            "agnostic — the torch.export step itself overruns, so every backend hits it."
        ),
        "Sam2VisionModel": (
            "torch 2.13's constraint solver raises `NotImplementedError` from `solve_univariate_inequality` "
            "on the Hiera window-partition guard `Eq(s/32 - (s/4)//8, 0)` (a `FloorDiv` in a rational "
            "equation); tracing itself succeeds. ONNX + ORT also overrun the 1000s timeout at ~7.5 min."
        ),
        "SeamlessM4TForSpeechToSpeech": (
            "The Conformer speech encoder is non-causal, so `sdpa_attention_forward` evaluates "
            "`q_length > 1 and attention_mask is None and is_causal`; under dynamic shapes `q_length > 1` "
            "is a `SymBool` and Python's `and` returns it as the first falsy operand, so SDPA raises "
            "`argument 'is_causal' must be bool, not SymBool`. Static shapes work. TODO: handle on the "
            "exporter side, see https://github.com/huggingface/transformers/pull/46196#discussion_r3717333141"
        ),
        "SeamlessM4TForSpeechToText": "Same `SymBool` `is_causal` as `SeamlessM4TForSpeechToSpeech`.",
        "SeamlessM4Tv2ForSpeechToSpeech": "Same `SymBool` `is_causal` as `SeamlessM4TForSpeechToSpeech`.",
        "SeamlessM4Tv2ForSpeechToText": "Same `SymBool` `is_causal` as `SeamlessM4TForSpeechToSpeech`.",
    },
    # torch.export, dynamic shapes: vision towers looping over images in Python, so the export only takes the traced
    # image count and fails on new inputs with another one
    "dynamo.dynamic": {
        "Lfm2VlModel": "The getter and the SigLIP2 tower loop over images until #50734 and #50736.",
        "Lfm2VlForConditionalGeneration": "Same per-image loops as `Lfm2VlModel`.",
        "Mistral3Model": (
            "`image_sizes` becomes a list of ints for Pixtral's per-image crops, so the image count is in the "
            "export's input structure."
        ),
        "Mistral3ForConditionalGeneration": "Same `image_sizes` list as `Mistral3Model`.",
        "Siglip2VisionModel": "The position embeddings are resized in a loop over images until #50736.",
    },
    # Generate path, dynamic-shape only — the multi-token decode (`_merge_decode_calls`) that keeps the
    # query axis symbolic. Backend-agnostic (it's in the shared decomposition). Static generate, which
    # captures a single-token decode with no merge, still runs.
    "generate.dynamic": {
        "T5Gemma2ForConditionalGeneration": (
            "The runtime builds the cross-attention cache from the decoder config, whose sliding layers it copies; "
            "the model's own `_prepare_cache_for_generation` makes it full, so the traced cache doesn't match."
        ),
        # The multi-token decode graph also serves the prefill step, and these can't take that call.
        "NemotronH_Omni_Reasoning_V3": (
            "The Mamba2 chunked scan fixes the query axis to one chunk (`Guard failed: 8 >= inputs_embeds.size()[1] "
            "+ ...`), so a prompt longer than `chunk_size` can't take the decode graph."
        ),
        "ZayaForCausalLM": (
            "The router slices `router_hidden_states[:, -seq_len + 1 :]`, fixing the query axis to the traced length "
            "(`Guard failed: -1 + input_ids.size()[1] == 1`)."
        ),
        "ProphetNetForConditionalGeneration": (
            "Its ngram decoder bakes the traced cache length (`Guard failed: 1 + past_key_values[0].size()[2] == 4`)."
        ),
        "ClvpForCausalLM": "Its position handling bakes the traced length (`attention_mask.size()[1] >= 4`).",
        "DiaForConditionalGeneration": "Its decoder mask bakes the traced length (`decoder_attention_mask >= 3`).",
        "KyutaiSpeechToTextForConditionalGeneration": (
            "Encodes audio window by window inside `prepare_inputs_for_generation`, and the graph bakes a one-token "
            "cache (`Guard failed: past_key_values[0].size()[2] == 1`)."
        ),
        "Ernie4_5_VLMoeForConditionalGeneration": (
            "The MoE takes its vision experts only when `moe_mm_token_type_ids.any()`, a data-dependent branch, so the "
            "decode graph runs the prefill step's image tokens through the text experts."
        ),
        "PocketTTSForConditionalGeneration": (
            "Feeds each step's generated audio latents back in, which the merged decode capture doesn't concatenate "
            "and the prefill step doesn't take. TODO: carry per-step model inputs through the decomposition."
        ),
        "GradiumPhononTTSForConditionalGeneration": "Same fed-back audio latents as `PocketTTSForConditionalGeneration`.",
        "MiniMaxForCausalLM": (
            "`MiniMaxCache` keeps its lightning-attention state in a separate `linear_cache` list the prefill call "
            "can't materialize. TODO: move it into `LinearAttentionLayer`s."
        ),
        "xLSTMForCausalLM": "Carries its state under `cache_params`, an `xLSTMCache` without the `Cache` API.",
        "RwkvForCausalLM": "Carries its state under its own `state` kwarg rather than a `Cache`.",
        "XLNetLMHeadModel": (
            "`prepare_inputs_for_generation` builds `perm_mask` / `target_mapping` and a three-token step over `mems` "
            "every step."
        ),
        "XLMWithLMHeadModel": (
            "`prepare_inputs_for_generation` appends a mask token and builds `langs` every step, so its calls don't "
            "share one input structure."
        ),
        "OpenAIGPTLMHeadModel": (
            "Uses no KV cache: each step re-runs the whole sequence, branching on `next_sequence_length`."
        ),
        "BltForCausalLM": "Expects an `EncoderDecoderCache` pair, which the prefill call's plain cache doesn't match.",
        "DeepseekV4ForCausalLM": (
            "Its compressor cache state is `None` until the compressor first fires, so the prefill call has fewer "
            "cache leaves than the traced decode step."
        ),
        "MiniMaxM3SparseForConditionalGeneration": (
            "Its sparse layers keep indexer keys (`idx_keys`) outside the shared indexer-cache API, so the prefill "
            "call can't materialize them. TODO: use the shared indexer cache layer."
        ),
        "Glm5NextForConditionalGeneration": (
            "With a static cache, the text model's sparse indexer reads the local padding mask (`[B, S]`) of the "
            "captured call, which the multi-token merge doesn't grow with the query axis (`size 2 vs 1` in "
            "`torch.cat`). Fails in the eager reference already. TODO: grow it in `_merge_decode_calls`."
        ),
        "MllamaForConditionalGeneration": (
            "Cross-attention decode indexes `cross_attention_mask[:, :, arange(seq) + past_seen_tokens]`; "
            "the multi-token merge grows the query axis but not the captured cross-attention mask, so the "
            "index runs past it (out of bounds → CUDA device-side assert). Single-token static generate is fine. "
            "TODO: grow `cross_attention_mask` in `_merge_decode_calls`."
        ),
        "ReformerModelWithLMHead": (
            "Chunked local attention assumes a chunk-aligned query length; the merged multi-token query "
            "(seq 2) mismatches the chunked key axis (`size 2 vs 6`). Single-token static generate is fine. "
            "Same chunked-attention limitation as the `onnx.generate` skip."
        ),
        "VibeVoiceForConditionalGeneration": (
            "Classifier-free guidance runs `forward()` twice per generated token — the conditional branch "
            "and the unconditional one, each with its own cache of a different length — so the captured "
            "calls interleave the two branches. `_merge_decode_calls` then merges a conditional decode step "
            "with an unconditional call, mismatching the query and cache axes (`size 5 vs 3` in attention). "
            "Single-token static generate is fine (it captures a conditional decode step). "
            "TODO: make the capture branch-aware."
        ),
    },
    # Generate with a static cache, every backend.
    "static-cache": {
        "T5Gemma2ForConditionalGeneration": (
            "Its decoder merges self- and cross-attention, so with a static cache neither the encoder graph nor the "
            "decode graph can write the cross-attention cache. The dynamic cache works."
        ),
    },
    # ONNX, every variant.
    "onnx": {
        "CHMv2ForDepthEstimation": (
            "`run_decompositions` retraces through aot_autograd which emits a `detach_(alias(...))` "
            "pair the functional-graph assertion rejects (independent of any source `.detach()` — "
            "verified). Torch export works. TODO: file upstream `torch.export` issue."
        ),
        "PixioModel": ("Lowering exceeds the 10-minute test timeout."),
        "PixioBackbone": "Same `timeout` failure as `PixioModel`.",
        "UnlimitedOcrModel": (
            "The vision component hits `DispatchError: No ONNX function found for aten.mul.Scalar` "
            "(no decompositions registered for the real-valued input). Torch export works."
        ),
        "UnlimitedOcrForConditionalGeneration": "Same `aten.mul.Scalar` dispatch failure as `UnlimitedOcrModel`.",
    },
    # ONNX, generate path only.
    # Exported and run as usual, but not compared against eager (see the ``.exactness`` note above).
    "onnx.static-cache": {
        "WhisperForConditionalGeneration": (
            "ORT's CUDA-graph replay of the static export crashes (CUDA error 700) on a second prompt's encoder-decoder "
            "static cache. Follow-up."
        ),
        "WhisperForCausalLM": "Same CUDA-graph replay crash as `WhisperForConditionalGeneration`.",
    },
    "onnx.exactness": {
        "Wav2Vec2ForPreTraining": (
            "The quantizer picks codes with `argmax`; on near-tied logits ORT's rounding can pick another "
            "code, and `codevector_perplexity` jumps far over the tolerance. See PR #50575."
        ),
        "UniSpeechForPreTraining": "Same `argmax` near-tie as `Wav2Vec2ForPreTraining`.",
        "UniSpeechSatForPreTraining": "Same `argmax` near-tie as `Wav2Vec2ForPreTraining`.",
        "Wav2Vec2ConformerForPreTraining": "Same `argmax` near-tie as `Wav2Vec2ForPreTraining`.",
        "PatchTSTForPretraining": (
            "The tiny config sets `random_mask_ratio=0.0`, so nothing is masked and the pretraining loss is "
            "`0 / (0 + 1e-10)`: eager reports a clean `0.0` while ORT lands on `NaN`. The reconstruction it "
            "is computed from matches. TODO: revisit if the tiny config ever masks anything."
        ),
        "BitModel": (
            "ONNX Runtime's fp32 accumulation through this conv stack drifts ~0.0018 from torch, over the "
            "1e-3 tolerance but far from structural."
        ),
        "BitBackbone": "Same ORT accumulation as `BitModel` (~0.0048 across the feature maps).",
        "BitForImageClassification": "Same ORT accumulation as `BitModel` (~0.0013 on the logits).",
        "ClapModel": "Same ORT accumulation as `BitModel` (~0.0033 on the contrastive logits).",
        "CLIPSegForImageSegmentation": "Same ORT accumulation as `BitModel` (~0.0059 on the decoder logits).",
        "FlavaForPreTraining": "Same ORT accumulation as `BitModel` (~0.0039 on the contrastive logits).",
        "Tipsv2DptForDensePrediction": "Same ORT accumulation as `BitModel` (~0.0052 across the dense heads).",
        "Tipsv2DptForDepthEstimation": "Same ORT accumulation as `BitModel` (~0.0034).",
        "Tipsv2DptForNormalEstimation": "Same ORT accumulation as `BitModel` (~0.0048).",
        "Tipsv2DptForSemanticSegmentation": "Same ORT accumulation as `BitModel` (~0.0041).",
        "DepthProForDepthEstimation": (
            "`predicted_depth` differs by ~0.036 — the same ORT accumulation as `BitModel`, amplified by the "
            "multi-scale depth head's upsampling and fusion."
        ),
        "OneFormerModel": (
            "`task_token` differs by ~0.029. Everything else matches; the task MLP runs on a constant task "
            "input, so ORT's accumulation shows up undamped there."
        ),
        "OneFormerForUniversalSegmentation": "Same `task_token` divergence as `OneFormerModel`.",
        "TapasForQuestionAnswering": (
            "It selects one column with an `argmax` over `column_logits`, and in the tiny config those are "
            "tied: several rows have two columns at the maximum and one has all 32 (every column reads as "
            "padding, so they all sit at `CLOSE_ENOUGH_TO_LOG_ZERO`). ONNX Runtime breaks the tie "
            "differently from torch, so a different column is selected and the -10000 mask lands on "
            "different cells — the same arbitrary-but-valid choice as the detection models above."
        ),
        "FlaubertForQuestionAnswering": (
            "`end_top_index` is an index output chosen by `topk` over tied scores in the tiny test config, "
            "so ONNX Runtime breaks the tie differently — an equally valid choice, the same way OpenVINO "
            "does. `torch.export` still resolves it exactly as eager, so it stays compared there."
        ),
        "XLMForQuestionAnswering": "Same tied-`end_top_index` selection as `FlaubertForQuestionAnswering`.",
        "DFineModel": (
            "The tiny test config's classification head emits a constant, so the encoder's `topk` over "
            "`enc_outputs_class` picks among *tied* scores and ONNX Runtime breaks the tie differently: "
            "`enc_topk_bboxes` / `encoder_pred_boxes` hold the same boxes in another order."
        ),
        "DFineForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "Deimv2Model": "Same tied-`topk` selection as `DFineModel`.",
        "Deimv2ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrModel": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrV2Model": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrV2ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "PPDocLayoutV2ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "PPDocLayoutV3ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "PPDocLayoutV4ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "MMGroundingDinoModel": "Same tied-`topk` box selection as `DFineModel`.",
        "MMGroundingDinoForObjectDetection": "Same tied-`topk` box selection as `DFineModel`.",
    },
    "onnx.generate": {
        "ReformerModelWithLMHead": (
            "Chunked local attention exports a Constant idx that exceeds the cached-keys axis "
            "length under static decode (prefill+1 token, seq=17 vs chunked axis of 16). The same "
            "computation stays symbolic under dynamic so ORT can't pre-validate it. The other "
            "three Reformer-local-attn ONNX variants pass."
        ),
        "MiniCPM5MoeForCausalLM": (
            "ONNX Runtime rejects the exported `com.microsoft.GroupQueryAttention` "
            "node with `InvalidGraph` under static-shape generation, "
            "with both dynamic and static KV caches."
        ),
    },
    # ONNX, dynamic-shape only.
    "onnx.dynamic": {
        "GroundingDinoModel": (
            "Same `detach_(alias(...))` retrace bug as CHMv2, but only triggered under dynamic "
            "shapes — `aot_autograd`'s decomposition pipeline emits the detach itself (verified "
            "by guarding all three modeling-side detaches with `if self.training`). Static works."
        ),
        "GroundingDinoForObjectDetection": "Same as `GroundingDinoModel`.",
        "MMGroundingDinoModel": "Same as `GroundingDinoModel`.",
        "MMGroundingDinoForObjectDetection": "Same as `GroundingDinoModel`.",
        "BigBirdModel": ("Lowering exceeds the 10-minute test timeout under dynamic shapes."),
        "BigBirdForCausalLM": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForMaskedLM": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForMultipleChoice": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForPreTraining": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForQuestionAnswering": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForSequenceClassification": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForTokenClassification": "Same `timeout` failure as `BigBirdModel`.",
        "DonutSwinModel": "Same `timeout` failure as `BigBirdModel`.",
        "DonutSwinForImageClassification": "Same `timeout` failure as `BigBirdModel`.",
        "MaskFormerSwinModel": "Same `timeout` failure as `BigBirdModel`.",
        "MaskFormerSwinBackbone": "Same `timeout` failure as `BigBirdModel`.",
        "Mask2FormerModel": "Same `timeout` failure as `BigBirdModel`.",
        "Mask2FormerForUniversalSegmentation": "Same `timeout` failure as `BigBirdModel`.",
        "SwinModel": "Same `timeout` failure as `BigBirdModel`.",
        "SwinBackbone": "Same `timeout` failure as `BigBirdModel`.",
        "SwinForImageClassification": "Same `timeout` failure as `BigBirdModel`.",
        "SwinForMaskedImageModeling": "Same `timeout` failure as `BigBirdModel`.",
        "Swinv2Model": "Same `timeout` failure as `BigBirdModel`.",
        "Swinv2Backbone": "Same `timeout` failure as `BigBirdModel`.",
        "Swinv2ForImageClassification": "Same `timeout` failure as `BigBirdModel`.",
        "Swinv2ForMaskedImageModeling": "Same `timeout` failure as `BigBirdModel`.",
    },
    # ExecuTorch — lowering failures grouped by root cause; see the first entry of each
    # `Same ... as` chain for the full description.
    "executorch": {
        "JetMoeModel": (
            "MoE and mixture-of-attention route tokens with a data-dependent `inputs.split(expert_size)` "
            "(per-expert token counts), which ExecuTorch's ahead-of-time memory planner can't size "
            "(`GuardOnDataDependentSymNode`). A static rewrite exists (per-token weight gather) but "
            "duplicates expert weights per token, so it's only viable for low-batch decode — not as the "
            "eager default — and the framework's `@use_experts_implementation` is MLP-only, so it can't "
            "host the mixture-of-attention experts. Exports fine on torch.export/ONNX (dynamic dim at runtime)."
        ),
        "JetMoeForCausalLM": "Same data-dependent MoE/MoA routing as `JetMoeModel`.",
        "JetMoeForSequenceClassification": "Same data-dependent MoE/MoA routing as `JetMoeModel`.",
        "FastVlmForConditionalGeneration": (
            "ExecuTorch lowering of the vision stack crashes the process (native segfault/OOM) — the "
            "failure is uncatchable in-process, so the pytest worker dies rather than raising."
        ),
        "FastVlmModel": "Same native ExecuTorch crash as `FastVlmForConditionalGeneration`.",
        "LlavaOnevisionForConditionalGeneration": "Same native ExecuTorch vision-stack crash as `FastVlmForConditionalGeneration`.",
        "LlavaOnevisionModel": "Same native ExecuTorch crash as `LlavaOnevisionForConditionalGeneration`.",
        "PaddleOCRVLForConditionalGeneration": "Same native ExecuTorch vision-stack crash as `FastVlmForConditionalGeneration`.",
        "PaddleOCRVLModel": "Same native ExecuTorch crash as `PaddleOCRVLForConditionalGeneration`.",
        "Qwen3ASRForConditionalGeneration": (
            "Audio encoder packs valid frames with a data-dependent `.nonzero()`; the unbacked "
            "packed length can't be sized by ExecuTorch's ahead-of-time memory planner "
            "(`GuardOnDataDependentSymNode`). Exports fine on torch.export/ONNX, which carry the "
            "dynamic dim at runtime."
        ),
        "Qwen3ASRModel": "Same data-dependent audio-encoder `.nonzero()` as `Qwen3ASRForConditionalGeneration`.",
        "Qwen3ASRForTokenClassification": (
            "Same data-dependent audio-encoder `.nonzero()` as `Qwen3ASRForConditionalGeneration`."
        ),
        "FlavaModel": (
            "The interleaved text/image/multimodal encoder streams make XNNPACK's disjoint-set partitioner "
            "emit partitions that form a dependency cycle once fused (`Invalid partition, found dependency "
            "cycles`). The single-stream sub-models (image/text/multimodal/codebook) export fine."
        ),
        "FlavaForPreTraining": "Same fused-partition dependency cycle as `FlavaModel` (wraps it).",
        "PPDocLayoutV3ForObjectDetection": (
            "A single detection head applied at every decoder layer and tied to the encoder head is "
            "duplicated by the constant-dedup pass; `_unsafe_adjust_original_program` then deletes the "
            "shared target once and raises `KeyError` on the next copy while stripping delegated params."
        ),
        "EfficientNetModel": (
            "ExecuTorch export exceeds the 1000s test timeout under both static and dynamic shapes "
            "(dynamic ~1400s); the depthwise-conv / SiLU stack lowers slowly."
        ),
        "EfficientNetForImageClassification": "Same `timeout` as `EfficientNetModel`.",
    },
    "executorch.generate": {},
    "executorch.beams": {
        "Qwen3_5ForCausalLM": "ExecuTorch's runtime refuses the beam-expanded batch's inputs (`set_inputs`: 0x10).",
        "OlmoHybridForCausalLM": "Same beam-expanded inputs as `Qwen3_5ForCausalLM`.",
    },
    "executorch.dynamic": {
        "Mask2FormerModel": ("Lowering exceeds the 10-minute test timeout under dynamic shapes."),
        "Mask2FormerForUniversalSegmentation": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdModel": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForPreTraining": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForMaskedLM": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForCausalLM": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForMultipleChoice": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForQuestionAnswering": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForSequenceClassification": "Same `timeout` failure as `Mask2FormerModel`.",
        "BigBirdForTokenClassification": "Same `timeout` failure as `Mask2FormerModel`.",
        "GroundingDinoModel": "Same `timeout` failure as `Mask2FormerModel`.",
        "GroundingDinoForObjectDetection": "Same `timeout` failure as `Mask2FormerModel`.",
        "MMGroundingDinoModel": "Same `timeout` failure as `Mask2FormerModel`.",
        "MMGroundingDinoForObjectDetection": "Same `timeout` failure as `Mask2FormerModel`.",
        "Swinv2Model": "Same `timeout` failure as `Mask2FormerModel`.",
        "Swinv2ForImageClassification": "Same `timeout` failure as `Mask2FormerModel`.",
        "Swinv2ForMaskedImageModeling": "Same `timeout` failure as `Mask2FormerModel`.",
        "Swinv2Backbone": "Same `timeout` failure as `Mask2FormerModel`.",
        "TimesformerModel": "Same `timeout` failure as `Mask2FormerModel`.",
        "TimesformerForVideoClassification": "Same `timeout` failure as `Mask2FormerModel`.",
    },
    "executorch.static": {
        "Wav2Vec2BertModel": (
            "ExecuTorch *runtime* execution of the Conformer encoder exceeds the 15-min test timeout "
            "under static shapes (~1350s in the runtime, not lowering). Dynamic shapes stay under budget."
        ),
        "Wav2Vec2BertForCTC": "Same Conformer-encoder runtime `timeout` as `Wav2Vec2BertModel`.",
        "Wav2Vec2BertForSequenceClassification": "Same Conformer-encoder runtime `timeout` as `Wav2Vec2BertModel`.",
        "Wav2Vec2BertForAudioFrameClassification": "Same Conformer-encoder runtime `timeout` as `Wav2Vec2BertModel`.",
        "Wav2Vec2BertForXVector": "Same Conformer-encoder runtime `timeout` as `Wav2Vec2BertModel`.",
        "GroundingDinoModel": (
            "Static-shape export raises `KeyError: 'bbox_embed.1.layers.0.weight'`: the per-decoder-layer "
            "bbox-embed head is shared/tied, so the constant-dedup pass duplicates it and "
            "`_unsafe_adjust_original_program` deletes the shared target once then KeyErrors on the next "
            "copy (same shared-detection-head issue as `PPDocLayoutV3ForObjectDetection`). The dynamic "
            "variant is skipped for `timeout` above."
        ),
        "GroundingDinoForObjectDetection": "Same `bbox_embed` shared-head `KeyError` as `GroundingDinoModel`.",
        "MMGroundingDinoModel": "Same `bbox_embed` shared-head `KeyError` as `GroundingDinoModel`.",
        "MMGroundingDinoForObjectDetection": "Same `bbox_embed` shared-head `KeyError` as `GroundingDinoModel`.",
    },
    "openvino.exactness": {
        "FlaubertForQuestionAnswering": (
            "`end_top_index` is an index output chosen by `topk` over tied scores in the tiny test config, so "
            "OpenVINO's tie-break picks different — equally valid — indices."
        ),
        "XLMForQuestionAnswering": "Same tied-`end_top_index` selection as `FlaubertForQuestionAnswering`.",
        "DFineModel": (
            "The tiny test config's classification head emits a constant, so the encoder's `topk` over "
            "`enc_outputs_class` picks 30 of 84 *tied* scores — an arbitrary choice that OpenVINO breaks "
            "differently from torch. The selected boxes are the same set in a different order, and "
            "`enc_topk_logits` matches exactly; a trained checkpoint has no such ties."
        ),
        "DFineForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "Deimv2Model": "Same tied-`topk` selection as `DFineModel`.",
        "Deimv2ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrModel": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrV2Model": "Same tied-`topk` selection as `DFineModel`.",
        "RTDetrV2ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "PPDocLayoutV2ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "PPDocLayoutV3ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "PPDocLayoutV4ForObjectDetection": "Same tied-`topk` selection as `DFineModel`.",
        "MMGroundingDinoModel": "Same tied-`topk` box selection as `DFineModel`.",
        "MMGroundingDinoForObjectDetection": "Same tied-`topk` box selection as `DFineModel`.",
        "TimesFmModelForPrediction": (
            "The left-padding patches attend to no key: OpenVINO gives them the uniform average, torch's fused "
            "kernels zeros. The real patches and the predictions match."
        ),
    },
    # OpenVINO, generate path only.
    "openvino.generate": {},
    # OpenVINO, dynamic-shape only.
    "openvino.dynamic": {
        "BigBirdModel": "OpenVINO conversion exceeds the 1000s test timeout under dynamic shapes.",
        "BigBirdForPreTraining": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForMaskedLM": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForCausalLM": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForMultipleChoice": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForQuestionAnswering": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForSequenceClassification": "Same `timeout` failure as `BigBirdModel`.",
        "BigBirdForTokenClassification": "Same `timeout` failure as `BigBirdModel`.",
        "MaskFormerModel": "Shifted-window (Swin) backbone exceeds the 1000s test timeout under dynamic shapes.",
        "MaskFormerForInstanceSegmentation": "Same `timeout` as `MaskFormerModel`.",
        "SwinModel": "Shifted-window attention exceeds the 1000s test timeout under dynamic shapes.",
        "SwinBackbone": "Same `timeout` as `SwinModel`.",
        "SwinForImageClassification": "Same `timeout` as `SwinModel`.",
        "SwinForMaskedImageModeling": "Same `timeout` as `SwinModel`.",
        "Swinv2Model": "Same `timeout` as `SwinModel`.",
        "Swinv2Backbone": "Same `timeout` as `SwinModel`.",
        "Swinv2ForImageClassification": "Same `timeout` as `SwinModel`.",
        "Swinv2ForMaskedImageModeling": "Same `timeout` as `SwinModel`.",
        "Mask2FormerModel": "Deformable-attention pixel decoder exceeds the 1000s test timeout under dynamic shapes.",
        "Mask2FormerForUniversalSegmentation": "Same `timeout` as `Mask2FormerModel`.",
        "GroundingDinoModel": "Deformable-attention encoder exceeds the 1000s test timeout under dynamic shapes.",
        "GroundingDinoForObjectDetection": "Same `timeout` as `GroundingDinoModel`.",
        "MMGroundingDinoModel": "Same `timeout` as `GroundingDinoModel`.",
        "MMGroundingDinoForObjectDetection": "Same `timeout` as `GroundingDinoModel`.",
        "Xcodec2Model": (
            "OpenVINO can't convert a rank-0 `aten.slice.Tensor` in the codec's dynamic-shape path "
            "(`input_rank.get_length() > 0` fails in slice shape inference). Static export converts fine."
        ),
        "HieraModel": (
            "OpenVINO export marks every input axis dynamic (`Dim.AUTO`), driving the Hiera mask-unit "
            "backbone's data-dependent unroll into `GuardOnDataDependentSymNode` (`416*(u0//416) < 2`). "
            "Pure `torch.export`/dynamo dynamic export passes (verified), so this is OpenVINO-specific. "
            "Static export works."
        ),
        "HieraBackbone": "Same OpenVINO all-dynamic-axes Hiera-backbone guard as `HieraModel`.",
        "HieraForImageClassification": "Same OpenVINO all-dynamic-axes Hiera-backbone guard as `HieraModel`.",
        "HieraForPreTraining": "Same OpenVINO all-dynamic-axes Hiera-backbone guard as `HieraModel`.",
    },
    # OpenVINO, static-cache generate variants only (a `generation_config` requesting a static cache).
    "openvino.static-cache": {
        "MiniMaxM3SparseForConditionalGeneration": (
            "Exports fine, but OpenVINO inference of the language-model component fails at runtime "
            "(`Eltwise 'add_31' shape mismatch`): the sparse-MoE static cache (`MiniMaxM3VLSparseStaticCacheLayer`, "
            "an `idx_keys` state of shape `[2,1,9,16]`) doesn't broadcast against the decode inputs. Its "
            "non-static-cache generate variants pass."
        ),
    },
}


# ──────────────────────────── ONNX optimization toggles ────────────────────────────
# Not "skips" — these select whether `onnxscript` optimisation runs for a given model.
# Same scope-keyed shape as ``EXPORT_SKIPS`` for symmetry.


ONNX_DISABLE_OPTIMIZE: dict[str, dict[str, str]] = {
    # Disable for every variant.
    "all": {
        "LayoutLMv2Model": (
            "Detectron2 FPN backbone — onnxscript optimizer drops initializers still referenced by nodes, "
            "producing an invalid graph for ORT."
        ),
        "LayoutLMv2ForSequenceClassification": "Same as `LayoutLMv2Model`.",
        "LayoutLMv2ForTokenClassification": "Same as `LayoutLMv2Model`.",
        "LayoutLMv2ForQuestionAnswering": "Same as `LayoutLMv2Model`.",
        "YolosModel": (
            "Optimizer takes >6 min on the YOLOS detection graph (many small Concat/Slice nodes). "
            "`optimize=False` exports in 2s. TODO: revisit when onnxscript's optimizer improves."
        ),
        "YolosForObjectDetection": "Same as `YolosModel`.",
        "PixioModel": "Same dense-small-node optimizer slowdown as YOLOS (~100–290s).",
        "SegGptModel": "Same dense-small-node optimizer slowdown as YOLOS.",
        "SegGptForImageSegmentation": "Same dense-small-node optimizer slowdown as YOLOS.",
    },
    # Disable for dynamic-shape only — static benefits from optimisation.
    "dynamic": {
        "Wav2Vec2Model": (
            "The optimizer mis-folds the symbolic conv-length chain that sizes the feature-vector "
            "attention mask: the `zeros` it builds comes out `{batch, -2}` and ORT fails the `Expand` with "
            "`right operand cannot broadcast on dim 1`. `optimize=False` exports and matches eager to 2e-4."
        ),
        "Wav2Vec2ForCTC": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ForSequenceClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "WavLMModel": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "WavLMForCTC": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "WavLMForSequenceClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "WavLMForAudioFrameClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "HubertModel": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "HubertForCTC": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "HubertForSequenceClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Data2VecAudioModel": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Data2VecAudioForCTC": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Data2VecAudioForSequenceClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Data2VecAudioForAudioFrameClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "UniSpeechSatModel": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "UniSpeechSatForCTC": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "UniSpeechSatForPreTraining": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "UniSpeechSatForSequenceClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "UniSpeechSatForAudioFrameClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ConformerModel": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ConformerForCTC": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ConformerForPreTraining": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ConformerForSequenceClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ConformerForAudioFrameClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ConformerForXVector": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ForAudioFrameClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ForXVector": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "Wav2Vec2ForPreTraining": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "WavLMForXVector": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "HubertForAudioFrameClassification": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "HubertForXVector": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "UniSpeechSatForXVector": "Same mis-folded conv-length chain as `Wav2Vec2Model`.",
        "ProphetNetModel": (
            "Onnxscript's `SplitToSequence` constant-folding trips `'NoneType' object has no attribute 'ndim'` "
            "under dynamic shapes. Static works after the vectorized `ngram_attention_bias` rewrite."
        ),
        "ProphetNetForConditionalGeneration": "Same `SplitToSequence` issue as `ProphetNetModel`.",
        "ProphetNetDecoder": "Same `SplitToSequence` issue as `ProphetNetModel`.",
        "ProphetNetForCausalLM": "Same `SplitToSequence` issue as `ProphetNetModel`.",
        "ZoeDepthForDepthEstimation": "Same `SplitToSequence` issue as `ProphetNetModel`.",
    },
}


# Parameterization for export tests: runs once with dynamic=True and once with dynamic=False.
DYNAMIC_EXPORT_PARAMS = parameterized.expand(
    [(False,), (True,)],
    name_func=lambda f, _, p: f"{f.__name__}_{'dynamic' if p.args[0] else 'static'}",
)

# Generation export tests run the cartesian product of two axes: dynamic vs static shapes, and the
# generation config used for the capture. `generation_config=None` is the model's own config (growing
# `DynamicCache`); `cache_implementation="static"` exports against a `StaticCache`. Every cache runs
# under both shape modes — under dynamic shapes a static cache still keeps a symbolic (resizable) size,
# it just writes at fixed positions. A dynamic-shape export also captures the `decode` stage multi-token
# (a symbolic query axis — continuation-from-past, or a plain prefill on an empty cache) rather than the
# single-token step, since a single-token axis can't stay symbolic.
_EXPORT_SHAPE_MODES = [False, True]  # dynamic=False (static shapes) / dynamic=True
_EXPORT_GENERATION_CONFIGS = [None, GenerationConfig(cache_implementation="static"), GenerationConfig(num_beams=2)]


def _generation_config_name(generation_config) -> str:
    if generation_config is None:
        return ""
    if generation_config.cache_implementation is not None:
        return f"_{generation_config.cache_implementation}_cache"
    return f"_{generation_config.num_beams}_beams"


GENERATE_EXPORT_PARAMS = parameterized.expand(
    list(itertools.product(_EXPORT_SHAPE_MODES, _EXPORT_GENERATION_CONFIGS)),
    name_func=lambda f, _, p: (
        f"{f.__name__}_{'dynamic' if p.args[0] else 'static'}" + _generation_config_name(p.args[1])
    ),
)


_EXECUTORCH_BACKENDS = ("xnnpack",)
if is_executorch_available() and importlib.util.find_spec("executorch.backends.mlx") is not None:
    try:
        from executorch.runtime import Runtime

        if "MLXBackend" in Runtime.get().backend_registry.registered_backend_names:
            _EXECUTORCH_BACKENDS += ("mlx",)
    except ImportError:
        pass  # The Python backend can be installed without the native runtime.

EXECUTORCH_EXPORT_PARAMS = parameterized.expand(
    list(itertools.product(_EXECUTORCH_BACKENDS, _EXPORT_SHAPE_MODES)),
    name_func=lambda f, _, p: f"{f.__name__}_{'dynamic' if p.args[1] else 'static'}_{p.args[0]}",
)
EXECUTORCH_GENERATE_EXPORT_PARAMS = parameterized.expand(
    [
        (backend, dynamic, generation_config)
        for backend, dynamic, generation_config in itertools.product(
            _EXECUTORCH_BACKENDS, _EXPORT_SHAPE_MODES, _EXPORT_GENERATION_CONFIGS
        )
        if not (
            backend == "mlx" and generation_config is not None and generation_config.cache_implementation == "static"
        )
    ],
    name_func=lambda f, _, p: (
        f"{f.__name__}_{'dynamic' if p.args[1] else 'static'}" + _generation_config_name(p.args[2]) + f"_{p.args[0]}"
    ),
)


def _needs_static_cache(generation_config) -> bool:
    """True if `generation_config` requests a cache the model must explicitly support (a static impl).
    Such variants only run on models that can (see the `_can_compile_fullgraph` gate in the tests)."""
    return generation_config is not None and generation_config.cache_implementation is not None


# Maximum time (in seconds) for a single export test before it is killed.
EXPORT_TEST_TIMEOUT = 1000

# Minimum torch version the exporters target — older releases lack `torch.export` features the
# exporters rely on, so the export sweep is skipped (not failed) below this. Sourced from the
# exporter itself so the test and the runtime check can't drift apart.
MIN_EXPORT_TORCH_VERSION = DynamoExporter.min_versions["torch"]


# ──────────────────────────── helpers ────────────────────────────


def disable_hub_kernels(test_fn):
    """Force `is_kernels_available()` to `False` for the duration of an export test.

    Export must trace the pure-PyTorch path, never a Hub kernel (`mamba-ssm`, `causal-conv1d`, …): those
    need optional deps (`einops`, triton, …) and aren't exportable anyway. Kernels load lazily on the first
    (eager) forward — outside the exporter's own trace-time patch — so the whole test is wrapped. With
    `is_kernels_available()` False, `lazy_load_kernel` short-circuits to `None` and the fallback runs.
    """

    @functools.wraps(test_fn)
    def wrapper(*args, **kwargs):
        from transformers.integrations import hub_kernels
        from transformers.utils import import_utils

        # `lazy_load_kernel` gates on `hub_kernels`'s own binding; patch the canonical def too.
        targets = [(hub_kernels, "is_kernels_available"), (import_utils, "is_kernels_available")]
        saved = [(obj, name, getattr(obj, name)) for obj, name in targets]
        for obj, name in targets:
            setattr(obj, name, lambda *args, **kwargs: False)
        try:
            return test_fn(*args, **kwargs)
        finally:
            for obj, name, original in saved:
                setattr(obj, name, original)

    return wrapper


def _clean_inputs_for_export(inputs_dict, config):
    """Strip None values and export-incompatible keys from an inputs dict. Mutates config in-place."""
    inputs_dict = {k: v for k, v in inputs_dict.items() if v is not None}
    for key in ("labels", "future_values", "return_loss"):
        inputs_dict.pop(key, None)
    config.return_loss = False
    return inputs_dict


def _run_openvino_program(program, inputs) -> dict:
    """Run an OpenVINO export, or a bare `openvino.Model`, and return its outputs as a `{name: torch.Tensor}` dict. An
    export runs compiled by its runner, with the precision it records.

    Feeds the tensor leaves that survived as input ports (stateful folding removes cache
    inputs), seeds folded state variables from the sample cache leaves so outputs correspond
    to the same inputs eager saw, supplies the identity `beam_idx`, and passes scalar kwargs
    through under their FX placeholder names.
    """
    import openvino

    set_seed(1234)
    if isinstance(program, ExportedModel):
        ov_model, compiled = program.program, program.runners["model"].compiled_model
    else:
        ov_model, compiled = program, openvino.compile_model(program, "AUTO")
    request = compiled.create_infer_request()
    leaves = {path: tensor.cpu() for path, tensor in get_leaf_tensors(inputs).items()}
    feed = openvino_feed(ov_model, inputs)

    # Folded state variables read zeros on the first infer — seed them from the sample leaves
    # (cast to the variable's dtype: the exporter may retype state, e.g. i64 lengths to i32).
    # The variable id is ``input.<path>output.<path>``.
    def _state_path(state):
        return state.name[len("input.") : (len(state.name) - len("input.output.")) // 2 + len("input.")]

    for state in request.query_state():
        path = _state_path(state)
        if path in leaves:
            state.state = openvino.Tensor(leaves[path].numpy().astype(state.state.data.dtype, copy=False))

    results = request.infer(feed)
    outputs = {}
    declared = {name for output in ov_model.outputs for name in output.get_names()}
    for port in compiled.outputs:
        # Compilation may merge an output's tensor names with the ones of the intermediates it fused (a numeric id,
        # `add_4:0`): take the name the exported model gave it.
        names = sorted(port.get_names())
        name = next((n for n in names if n in declared), names[0])
        outputs[re.sub(r"^output\.", "", name)] = torch.as_tensor(results[port])

    # Folded state tensors are outputs too — read them back so the returned dict covers the
    # same leaves eager returns.
    for state in request.query_state():
        outputs[_state_path(state)] = torch.as_tensor(state.state.data.copy())

    return outputs


def _run_executorch_program(exported, inputs):
    """Run an ExecuTorch export through its runner, returning its outputs as `{name: tensor}`, or `None` when
    ExecuTorch's own runtime can't service it (a missing portable kernel, an oversized arena, a portable-kernel or
    XNNPACK-delegate failure): a runtime limitation, not a transformers export defect."""
    set_seed(1234)
    try:
        return get_leaf_tensors(exported(**inputs))
    except (RuntimeError, MemoryError) as e:
        if _is_executorch_runtime_limit(e):
            return None
        raise


# ExecuTorch runtime error codes that mean "the export is valid (it produced a loadable program) but
# ExecuTorch's own portable runtime / XNNPACK backend can't service it" — a runtime limitation, not a
# transformers export defect (which surfaces earlier as a `torch.export` error or later as an output
# mismatch). Load: 0x14 missing portable kernel, 0x21 arena can't be allocated, 0x1 XNNPACK partition
# won't compile (`xnn_status_unsupported_parameter`). Execute: 0x12 portable-kernel InvalidArgument
# (constant_pad_nd/convolution/upsample_aa out-tensor sizing), 0x1 XNNPACK delegate failure, 0x10
# XNNPACK delegate can't resize a static tensor to the runtime shape. The execute-phase codes surface
# from either `execute()` or `set_inputs()` (binding the runtime inputs is part of `Method.execute`).
_ET_LOAD_LIMIT_CODES = {"0x1", "0x14", "0x21"}
_ET_EXECUTE_LIMIT_CODES = {"0x1", "0x10", "0x12"}


def _is_executorch_runtime_limit(exc):
    """True if ``exc`` is a known ExecuTorch runtime limitation (missing kernel / arena / kernel bug)."""
    msg = str(exc)
    if isinstance(exc, MemoryError) or "bad_alloc" in msg:
        return True
    load = re.search(r"Failed to load method forward, error: 0x:?([0-9a-fA-F]+)", msg)
    if load and f"0x{load.group(1)}" in _ET_LOAD_LIMIT_CODES:
        return True
    execute = re.search(r"(?:execute\(\)|set_inputs\(\) for method '\w+') failed with error 0x([0-9a-fA-F]+)", msg)
    return bool(execute and f"0x{execute.group(1)}" in _ET_EXECUTE_LIMIT_CODES)


def _onnx_optimize_enabled(model_class, dynamic: bool) -> bool:
    """Return whether onnxscript optimisation should run for this model under this shape mode.

    Mirrors ``_should_skip``'s scope walk on ``ONNX_DISABLE_OPTIMIZE`` — ``"all"`` always
    applies; ``"dynamic"`` adds the dynamic-only entries.
    """
    name = model_class.__name__
    scopes = ["all"] + (["dynamic"] if dynamic else [])
    return not any(name in ONNX_DISABLE_OPTIMIZE.get(scope, {}) for scope in scopes)


# ──────────────────────────── mixins ────────────────────────────


def _zero_padded_positions(outputs, attention_mask):
    """Zero every output position that `attention_mask` masks out, for outputs shaped like the mask."""
    keep = attention_mask.bool()
    zeroed = {}
    for key, value in outputs.items():
        if torch.is_tensor(value) and value.dim() >= 2 and tuple(value.shape[:2]) == tuple(keep.shape):
            mask = keep.reshape(keep.shape + (1,) * (value.dim() - 2)).to(value.device)
            value = value * mask.to(value.dtype)
        zeroed[key] = value
    return zeroed


class ExportTesterMixin:
    """Mixin providing non-generative export tests for Dynamo, ONNX, and ExecuTorch backends.

    Mixed into [`ModelTesterMixin`] so every model test class that inherits from it
    automatically runs these export tests against all entries in `all_model_classes`.

    Expected attributes provided by [`ModelTesterMixin`]:
    - `all_model_classes` — iterable of model class objects to test.
    - `model_tester` — object with `prepare_config_and_inputs_for_common()` (and optionally
      `prepare_config_and_inputs_for_model_class()`).
    - `test_torch_exportable` — bool; set to `False` to skip all export tests for the model.
    - `export_dynamic_sizes` — the model tester's sizes a dynamic export is checked on, grown by one.
    - `_prepare_for_class(inputs_dict, model_class)` — adjusts inputs per model class.

    Tests are parameterised over `dynamic=True` / `dynamic=False` via `DYNAMIC_EXPORT_PARAMS`.
    Multi-modal models (detected by `is_multimodal`) are automatically decomposed and each
    submodule is tested independently.
    """

    export_dynamic_sizes = ("batch_size", "seq_length")

    def _skip_if_not_exportable(self):
        """Skip the test if the model architecture is not exportable."""
        if not self.test_torch_exportable:
            self.skipTest(reason="Model architecture is not Dynamo exportable/traceable")

        with open(inspect.getfile(self.all_model_classes[0]), "r", encoding="utf-8") as f:
            source_code = f.read()
            # TODO: add use_experts_implementation support to remaining MoE models
            if "for expert" in source_code and "use_experts_implementation" not in source_code:
                self.skipTest(reason="Model architecture uses eager MoE implementation which is not torch exportable")

    def _export_scopes(
        self, generate=False, dynamic=False, backend=None, static_cache=False, beams=False
    ) -> list[str]:
        """The ``EXPORT_SKIPS`` scopes matching the current test, broad to specific.

        ``"all"`` always applies, ``"generate"`` only for generate tests, ``"dynamic"`` / ``"static"``
        for that shape variant on every backend, ``"generate.dynamic"`` for the multi-token decode path,
        ``"static-cache"`` for a variant whose ``generation_config`` requests a static cache, ``"beams"`` for one
        searching several beams,
        ``"<backend>"`` for that backend, and ``"<backend>.<variant>"`` (including
        ``"<backend>.static-cache"``) for the more-specific intersections. ``backend`` can be several, broad to
        specific (ExecuTorch and its delegate).
        """
        scopes = ["all"]
        if generate:
            scopes.append("generate")
            if dynamic:
                scopes.append("generate.dynamic")
        scopes.append("dynamic" if dynamic else "static")
        if static_cache:
            scopes.append("static-cache")
        if beams:
            scopes.append("beams")
        for backend in [backend] if isinstance(backend, str) else backend or []:
            scopes.append(backend)
            if generate:
                scopes.append(f"{backend}.generate")
            scopes.append(f"{backend}.dynamic" if dynamic else f"{backend}.static")
            if static_cache:
                scopes.append(f"{backend}.static-cache")
            if beams:
                scopes.append(f"{backend}.beams")
        return scopes

    def _should_skip(self, model_class, generate=False, dynamic=False, backend=None, generation_config=None):
        """Return True if this model class should be skipped for export tests.

        Walks the scopes from :meth:`_export_scopes` and returns ``True`` as soon as the model is
        listed in any of them. Also skips static-cache variants on models that can't compile
        fullgraph — they don't support a static cache at all.
        """
        name = model_class.__name__
        static_cache = _needs_static_cache(generation_config)
        if static_cache and not model_class._can_compile_fullgraph:
            return True
        beams = generation_config is not None and (generation_config.num_beams or 1) > 1
        scopes = self._export_scopes(
            generate=generate, dynamic=dynamic, backend=backend, static_cache=static_cache, beams=beams
        )
        return any(name in EXPORT_SKIPS.get(scope, {}) for scope in scopes)

    def _should_skip_exactness(self, model_class, generate=False, dynamic=False, backend=None, generation_config=None):
        """Return True if this model exports and runs but its outputs can't be compared to eager.

        Same scope walk as :meth:`_should_skip`, against the ``.exactness`` variant of each scope.
        """
        name = model_class.__name__
        static_cache = _needs_static_cache(generation_config)
        scopes = self._export_scopes(generate=generate, dynamic=dynamic, backend=backend, static_cache=static_cache)
        # ``"all"`` narrows to a bare ``"exactness"``, the way ``"generate"`` and ``"dynamic"`` are spelled
        scopes = ["exactness" if scope == "all" else f"{scope}.exactness" for scope in scopes]
        return any(name in EXPORT_SKIPS.get(scope, {}) for scope in scopes)

    def _prepare_export_model_and_inputs(self, model_class, dynamic=False, device=torch_device, return_model=False):
        """Create the model and the inputs to export and check it on.

        ``device`` defaults to ``torch_device``; the ExecuTorch tests pass ``"cpu"`` since that
        backend targets CPU anyway, keeping any pre-trace forward off the GPU (a device-side
        assert during tracing would otherwise poison the whole xdist worker's CUDA context).

        Returns:
            `{name: (model, inputs, new_inputs)}`: one entry per component (a whole model, or decomposed submodels for
            a multimodal model), with the inputs to trace it on and new ones it never saw (`_new_inputs_model_tester`).
            With ``return_model``, also the whole model and its inputs: `(components, model, inputs)`.
        """
        config, inputs_dict = self._model_tester_inputs(model_class, self.model_tester)

        set_config_for_less_flaky_test(config)
        model = model_class(config).eval().to(device)
        set_model_for_less_flaky_test(model)

        _, new_inputs_dict = self._model_tester_inputs(model_class, self._new_inputs_model_tester(dynamic=dynamic))

        inputs_dict = cast_leaf_tensors(inputs_dict, dtype=module_dtype(model), device=module_device(model))
        components = self._split_for_export(model, inputs_dict)
        new_inputs = self._split_for_export(model, new_inputs_dict)
        components = {
            name: (component, inputs, new_inputs[name][1]) for name, (component, inputs) in components.items()
        }
        return (components, model, inputs_dict) if return_model else components

    def _model_tester_inputs(self, model_class, model_tester):
        """`model_tester`'s config and forward inputs for `model_class`, cleaned for export."""
        if hasattr(model_tester, "prepare_config_and_inputs_for_model_class"):
            config, inputs_dict = model_tester.prepare_config_and_inputs_for_model_class(model_class)
        else:
            config, inputs_dict = model_tester.prepare_config_and_inputs_for_common()
        inputs_dict = self._prepare_for_class(inputs_dict, model_class)
        return config, _clean_inputs_for_export(inputs_dict, config)

    def _new_inputs_model_tester(self, dynamic):
        """The model tester drawing new inputs: the same sizes, or each of `export_dynamic_sizes` grown by one when
        `dynamic`."""
        model_tester = copy.copy(self.model_tester)
        if dynamic:
            for size in self.export_dynamic_sizes:
                if isinstance(vars(model_tester).get(size), int):
                    setattr(model_tester, size, getattr(model_tester, size) + 1)
        return model_tester

    def _split_for_export(self, model, inputs_dict):
        """`{name: (model, inputs)}`: `model` on `inputs_dict`, decomposed into its components when multimodal, with
        what it computes with data-dependent ops (`get_data_dependent_inputs`) passed in, so each component takes them
        as inputs."""
        inputs_dict = cast_leaf_tensors(inputs_dict, dtype=module_dtype(model), device=module_device(model))
        # The caller's job, until a runtime computes them on each call from the raw inputs: an export traced on them
        # takes them as inputs, computed for the inputs it runs on
        if (get_data_dependent_inputs := getattr(model, "get_data_dependent_inputs", None)) is not None:
            with torch.no_grad():
                inputs_dict = {**get_data_dependent_inputs(**inputs_dict), **inputs_dict}
        if is_multimodal(model):
            components = decompose_multimodal(model, inputs_dict)
            return {name: (component.module, component.inputs) for name, component in components.items()}
        return {"model": (model, inputs_dict)}

    def _check_export(
        self,
        exporter,
        config,
        model,
        inputs,
        new_inputs,
        atol=None,
        rtol=None,
        check_exactness=True,
        check_device=True,
        run=None,
        served=None,
    ):
        """Export `model` on `inputs`, run the export on them and on `new_inputs`, and assert it returns what eager does:
        the same output class and outputs, and with `check_exactness`, values close to eager's. Eager runs first: the
        export must not change what the model computes.

        `run(exported, inputs)` runs the export (through its runner by default): it returns the outputs, a dict of
        their leaves, or `None` when the backend's runtime can't run the program, which skips the checks. `served`,
        `{call: inputs}`, are other calls the export takes too (a decode graph's prefill step)."""
        checks = [(inputs, "on traced inputs"), (new_inputs, "on new inputs")]
        checks += [(call_inputs, f"on {call}") for call, call_inputs in (served or {}).items()]
        expected = []
        for checked, _ in checks:
            with torch.no_grad():
                set_seed(1234)
                expected.append(model(**copy.deepcopy(checked)))
        exported = exporter.export(model, inputs, config=config)
        for (checked, msg), eager_outputs in zip(checks, expected):
            set_seed(1234)
            outputs = exported(**copy.deepcopy(checked)) if run is None else run(exported, copy.deepcopy(checked))
            if outputs is None:
                return None
            if type(outputs) is not dict:
                self.assertIs(type(outputs), type(eager_outputs), msg)
            # A component may return a dict of nested outputs (Qwen3-VL's deepstack features): flattened like eager's
            actual, eager = get_leaf_tensors(outputs), get_leaf_tensors(eager_outputs)
            self.assertTrue(actual, f"The export returns no outputs {msg}.")
            self.assertEqual(set(actual), set(eager), msg)
            if check_exactness:
                self._check_outputs_close(
                    actual, eager, atol=atol, rtol=rtol, check_device=check_device, inputs=checked, msg=msg
                )
        return exported

    def _check_mlxfn(self, exported, model, inputs, atol, rtol):
        """`exported` saved with its `.mlxfn`, traced at the shapes it was exported at, and loaded back to run it in
        place of its graph, returns what eager does on its traced inputs. A graph that reads values on the host can't
        be traced, so it has none."""
        if not exported.program.graph["compiled"]:
            return
        with torch.no_grad():
            set_seed(1234)
            expected = model(**copy.deepcopy(inputs))
        with tempfile.TemporaryDirectory() as directory:
            exported.save_pretrained(directory)
            MLXExporter.save_mlxfn(exported, directory)
            loaded = ExportedModel.from_pretrained(directory, mlxfn=True)
            set_seed(1234)
            outputs = loaded(**copy.deepcopy(inputs))
        self._check_outputs_close(
            get_leaf_tensors(outputs),
            get_leaf_tensors(expected),
            atol=atol,
            rtol=rtol,
            check_device=False,
            inputs=inputs,
            msg="as .mlxfn",
        )

    def _check_multimodal_runtime(self, exporter, exported, model, inputs, atol, rtol, check_exactness, check_device):
        """The components of a multimodal model, exported one by one, run end to end through the runtime like the
        whole model: its modality features scattered into placeholder tokens, which a dual encoder (CLIP) has none of.
        A modality's encoder outputs come back as its features alone (`pooler_output`): the export keeps no other
        state of the encoder."""
        # A component the backend's runtime couldn't run leaves nothing to assemble
        if "text_embeddings_model" not in exported or "language_model" not in exported or None in exported.values():
            return
        if all(getattr(model.config, spec.token_field, None) is None for spec in _MODALITY_SPECS):
            return
        # Image features turned into VQ token ids (GLM-Image), which the runtime refuses to assemble
        if getattr(model.config, "vq_config", None) is not None:
            return
        # A modality encoded inside the model's forward (Qwen2-Audio's audio) has no component to feed it
        if any(
            spec.component not in exported and any(inputs.get(key) is not None for key in spec.feature_keys)
            for spec in _MODALITY_SPECS
        ):
            return
        multimodal = ExportedMultimodalModel(
            {name: component.components["model"] for name, component in exported.items()},
            exporter.export_format,
            model.config,
        )
        with torch.no_grad():
            set_seed(1234)
            expected = model(**copy.deepcopy(inputs))
        set_seed(1234)
        outputs = multimodal(**copy.deepcopy(inputs))
        self.assertIs(type(outputs), type(expected))
        if check_exactness:
            encoder_state = tuple(f"{spec.modality}_outputs." for spec in _MODALITY_SPECS)
            expected = get_leaf_tensors(expected)
            expected = {
                key: value
                for key, value in expected.items()
                if not key.startswith(encoder_state) or key.endswith(".pooler_output")
            }
            # BLIP-2's vision tower and Q-Former outputs, under the features it scatters: no component returns them
            internals = ("vision_outputs.", "qformer_outputs.")
            expected = {key: value for key, value in expected.items() if not key.startswith(internals)}
            self._check_outputs_close(
                get_leaf_tensors(outputs),
                expected,
                atol=atol,
                rtol=rtol,
                check_device=check_device,
                inputs=inputs,
            )

    def _check_outputs_close(self, actual, expected, atol, rtol, check_device=True, inputs=None, msg=None):
        """Assert outputs are close, allowing up to 5% element-level mismatch. `msg` prefixes the failure.

        When `inputs` carries an `attention_mask`, the positions it masks out are zeroed on both sides
        first. A fully-masked row has no defined value -- attention over it is a softmax with nothing to
        attend to -- so each runtime fills it differently and no caller reads it; comparing those
        positions measures nothing.
        """
        # exports keep a full cache on sliding-window layers, eager only the window: skip them
        sliding = tuple(
            key.removesuffix("_sliding_window_tensor") for key in expected if key.endswith("._sliding_window_tensor")
        )
        actual = {key: value for key, value in actual.items() if not key.startswith(sliding)}
        expected = {key: value for key, value in expected.items() if not key.startswith(sliding)}
        # a model with per-layer masks passes a `dict` here, and a flex-attention one a `BlockMask`;
        # only a plain 2D `(batch, seq)` tensor maps onto output positions. NaViT-style vision models
        # (siglip2) mark their valid patches with `pixel_attention_mask` instead.
        inputs = inputs or {}
        attention_mask = inputs.get("attention_mask")
        if not torch.is_tensor(attention_mask):
            attention_mask = inputs.get("pixel_attention_mask")
        if torch.is_tensor(attention_mask) and attention_mask.dim() == 2:
            actual = _zero_padded_positions(actual, attention_mask)
            expected = _zero_padded_positions(expected, attention_mask)
        try:
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, check_device=check_device)
        except AssertionError as e:
            mismatched_percentage = re.findall(r"Mismatched elements: (\d+) / (\d+)", str(e))
            if mismatched_percentage:
                mismatched, total = map(int, mismatched_percentage[0])
                if mismatched / total < 0.05:
                    return  # allow up to 5%
            if msg is None:
                raise e
            raise AssertionError(f"{msg}: {e}") from e

    # ──────────────────── torch.export tests ─────────────────────

    @DYNAMIC_EXPORT_PARAMS
    @slow
    @pytest.mark.torch_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_torch_export(self, dynamic, atol=1e-4, rtol=1e-4):
        """Export each model class with ``torch.export`` and check it against eager, on its traced inputs and on new ones."""
        self._skip_if_not_exportable()

        exporter = DynamoExporter()
        config = DynamoConfig(dynamic=dynamic)

        for model_class in self.all_model_classes:
            if self._should_skip(model_class, dynamic=dynamic, backend="dynamo"):
                continue

            check_exactness = not self._should_skip_exactness(model_class, dynamic=dynamic, backend="dynamo")
            components, full_model, full_inputs = self._prepare_export_model_and_inputs(
                model_class, dynamic=dynamic, return_model=True
            )
            exported = {}
            for name, (model, inputs, new_inputs) in components.items():
                with self.subTest(f"{model_class.__name__}/{name}"):
                    exported[name] = self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                    )

            if len(components) > 1:
                with self.subTest(f"{model_class.__name__}/end to end"):
                    self._check_multimodal_runtime(
                        exporter, exported, full_model, full_inputs, atol, rtol, check_exactness, check_device=True
                    )

    # ──────────────────────── ONNX tests ─────────────────────────

    @DYNAMIC_EXPORT_PARAMS
    @slow
    @require_onnxscript
    @require_onnxruntime
    @pytest.mark.onnx_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_onnx_export(self, dynamic, atol=1e-3, rtol=1e-3):
        """Export each model class to ONNX and check it against eager, on its traced inputs and on new ones."""
        self._skip_if_not_exportable()
        exporter = OnnxExporter()

        for model_class in self.all_model_classes:
            if self._should_skip(model_class, dynamic=dynamic, backend="onnx"):
                continue

            optimize = _onnx_optimize_enabled(model_class, dynamic)
            # The fusions need the onnxscript optimization, and target the CPU and CUDA providers only.
            ort_fusions = torch_device if optimize and torch_device in ("cpu", "cuda") else None
            config = OnnxConfig(dynamic=dynamic, optimize=optimize, ort_fusions=ort_fusions)

            check_exactness = not self._should_skip_exactness(model_class, dynamic=dynamic, backend="onnx")
            components, full_model, full_inputs = self._prepare_export_model_and_inputs(
                model_class, dynamic=dynamic, return_model=True
            )
            exported = {}
            for name, (model, inputs, new_inputs) in components.items():
                with self.subTest(f"{model_class.__name__}/{name}"):
                    exported[name] = self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        check_device=False,
                    )

            if len(components) > 1:
                with self.subTest(f"{model_class.__name__}/end to end"):
                    self._check_multimodal_runtime(
                        exporter, exported, full_model, full_inputs, atol, rtol, check_exactness, check_device=False
                    )

    # ──────────────────── OpenVINO tests ─────────────────────────

    @slow
    @DYNAMIC_EXPORT_PARAMS
    @require_openvino
    @pytest.mark.openvino_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @disable_hub_kernels
    def test_openvino_export(self, dynamic, atol=1e-3, rtol=1e-3):
        """Export each model class to OpenVINO and check it against eager, on its traced inputs and on new ones."""
        self._skip_if_not_exportable()
        exporter = OpenVINOExporter()
        config = OpenVINOConfig(dynamic=dynamic)

        for model_class in self.all_model_classes:
            if self._should_skip(model_class, dynamic=dynamic, backend="openvino"):
                continue

            check_exactness = not self._should_skip_exactness(model_class, dynamic=dynamic, backend="openvino")
            components, full_model, full_inputs = self._prepare_export_model_and_inputs(
                model_class, dynamic=dynamic, return_model=True
            )
            exported = {}
            for name, (model, inputs, new_inputs) in components.items():
                with self.subTest(f"{model_class.__name__}/{name}"):
                    exported[name] = self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        check_device=False,
                        run=_run_openvino_program,
                    )

            if len(components) > 1:
                with self.subTest(f"{model_class.__name__}/end to end"):
                    self._check_multimodal_runtime(
                        exporter, exported, full_model, full_inputs, atol, rtol, check_exactness, check_device=False
                    )

    # ──────────────────────── MLX tests ──────────────────────────

    @DYNAMIC_EXPORT_PARAMS
    @slow
    @require_mlx
    @pytest.mark.mlx_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_mlx_export(self, dynamic, atol=1e-3, rtol=1e-3):
        """Export each model class to MLX and check it against eager, on its traced inputs and on new ones."""
        self._skip_if_not_exportable()

        exporter = MLXExporter()
        config = MLXConfig(dynamic=dynamic)

        for model_class in self.all_model_classes:
            if self._should_skip(model_class, dynamic=dynamic, backend="mlx"):
                continue

            check_exactness = not self._should_skip_exactness(model_class, dynamic=dynamic, backend="mlx")
            components, full_model, full_inputs = self._prepare_export_model_and_inputs(
                model_class, dynamic=dynamic, return_model=True
            )
            exported = {}
            for name, (model, inputs, new_inputs) in components.items():
                with self.subTest(f"{model_class.__name__}/{name}"):
                    exported[name] = self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        check_device=False,
                    )
                if exported.get(name) is not None and check_exactness:
                    with self.subTest(f"{model_class.__name__}/{name} as .mlxfn"):
                        self._check_mlxfn(exported[name], model, inputs, atol, rtol)

            if len(components) > 1:
                with self.subTest(f"{model_class.__name__}/end to end"):
                    self._check_multimodal_runtime(
                        exporter, exported, full_model, full_inputs, atol, rtol, check_exactness, check_device=False
                    )

    # ──────────────────── ExecuTorch tests ───────────────────────

    @EXECUTORCH_EXPORT_PARAMS
    @slow
    @require_executorch
    @pytest.mark.executorch_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_executorch_export(self, backend, dynamic, atol=1e-3, rtol=1e-3):
        """Export each model class to ExecuTorch and check it against eager, on its traced inputs and on new ones."""

        self._skip_if_not_exportable()
        exporter = ExecutorchExporter()
        config = ExecutorchConfig(backend=backend, dynamic=dynamic)

        for model_class in self.all_model_classes:
            if self._should_skip(model_class, dynamic=dynamic, backend=("executorch", backend)):
                continue
            # Trace on CPU: XNNPACK targets CPU, and CPU tracing yields device-consistent graphs.
            # Tracing on CUDA surfaces per-model device bugs — models create in-`forward` tensors
            # (arange/zeros/sinusoids) without `device=`, which default to CPU and then mismatch a
            # CUDA model (`FakeTensor Device Propagation ... cuda:0, cpu`). The exporter *can* take a
            # CUDA model, but the suite exercises the canonical CPU-traced path.
            check_exactness = not self._should_skip_exactness(
                model_class, dynamic=dynamic, backend=("executorch", backend)
            )
            components = self._prepare_export_model_and_inputs(model_class, dynamic=dynamic, device="cpu")
            for name, (model, inputs, new_inputs) in components.items():
                with self.subTest(f"{model_class.__name__}/{name}"):
                    self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        check_device=False,
                        run=_run_executorch_program,
                    )


class ExportGenerateTesterMixin(ExportTesterMixin):
    """Mixin providing generation-aware export tests for torch.export, ONNX, and ExecuTorch backends.

    Inherits ``ExportTesterMixin`` for the shared exportability gate / skip logic / input prep, and
    is mixed into a model test class alongside ``GenerationTesterMixin``.

    Required attributes on the host class (in addition to those from ``ExportTesterMixin``):
    - ``all_generative_model_classes`` — iterable of generative model class objects to test.
    - ``prepare_config_and_inputs_for_generate()`` — returns ``(config, inputs_dict)`` suitable
      for ``model.generate()``.

    Each generative model is decomposed into prefill and decode components via
    :func:`decompose_prefill_decode`.  Multi-modal models additionally decompose the prefill
    stage into individual submodules via :func:`decompose_multimodal`.
    """

    def _prepare_export_generate_model_and_inputs(
        self,
        model_class,
        dynamic=False,
        device=torch_device,
        generation_config=None,
        multi_token_decode=False,
        return_model=False,
    ):
        """Decompose a generative model into exportable components, captured from `generate` on the model tester's
        prompt, and again on a new one (`_new_inputs_model_tester`).

        ``device`` defaults to ``torch_device``; the ExecuTorch tests pass ``"cpu"`` so the ``generate()`` call
        inside :func:`decompose_for_generation` runs on CPU — a device-side assert there (e.g. a VLM
        ``masked_scatter`` size mismatch) would otherwise poison the xdist worker's CUDA context.

        ``generation_config`` is forwarded to the ``generate()`` capture (default: the model's own). Pass one with
        ``cache_implementation="static"`` to export against a fixed-size ``StaticCache``.

        Returns:
            `{name: (model, inputs, new_inputs)}`: as `_prepare_export_model_and_inputs`, plus `"prefill"` with
            `multi_token_decode`: the decode graph's call on the prefill step, not a graph of its own (see `_calls_served`).
            With ``return_model``, also the model and the traced prompt's generate inputs: `(components, model, inputs)`.
        """
        config, inputs_dict = self.prepare_config_and_inputs_for_generate()
        # A prefill allocates an empty static cache in its graph, at the capacity it was traced with: one capacity for
        # both prompts, and an encoder-decoder's source length kept, its cross-attention cache's capacity
        static_cache = generation_config is not None and generation_config.cache_implementation == "static"
        model_tester = self.model_tester
        try:
            self.model_tester = self._new_inputs_model_tester(
                dynamic=dynamic and not (static_cache and config.is_encoder_decoder)
            )
            # `prepare_config_and_inputs_for_generate` sets the batch: grown with the rest when it's a dynamic size
            batch_size = 3 if dynamic and "batch_size" in self.export_dynamic_sizes else 2
            _, new_inputs_dict = self.prepare_config_and_inputs_for_generate(batch_size=batch_size)
        finally:
            self.model_tester = model_tester

        set_config_for_less_flaky_test(config)
        model = model_class(config).eval().to(device)
        set_model_for_less_flaky_test(model)

        if static_cache:
            generation_config = copy.deepcopy(generation_config)
            prompt_lengths = [p["input_ids"].shape[-1] for p in (inputs_dict, new_inputs_dict) if "input_ids" in p]
            generation_config.max_cache_len = max(prompt_lengths, default=0) + 8

        captures, prompts = [], []
        for prompt in (inputs_dict, new_inputs_dict):
            prompt = _clean_inputs_for_export(prompt, config)
            # `generate` drops a mask of all ones and infers one from pad tokens when given none, so a prompt drawn with
            # padding (or holding the pad token) and one without would trace graphs taking different inputs: neither pads
            if isinstance(prompt.get("attention_mask"), torch.Tensor):
                prompt["attention_mask"] = torch.ones_like(prompt["attention_mask"])
            elif "attention_mask" in inspect.signature(model.forward).parameters and "input_ids" in prompt:
                prompt["attention_mask"] = torch.ones_like(prompt["input_ids"])
            prompt = cast_leaf_tensors(prompt, dtype=module_dtype(model), device=module_device(model))
            prompts.append(prompt)
            components = decompose_for_generation(
                model, prompt, generation_config=generation_config, multi_token_decode=multi_token_decode
            )
            if not multi_token_decode:
                components.pop("prefill")
            # On the model's device, as the export moves its traced inputs: a fresh cache keeps some of its own on the CPU
            components = {
                name: (
                    component.module,
                    cast_leaf_tensors(component.inputs, module_dtype(model), module_device(model)),
                )
                for name, component in components.items()
            }
            captures.append(components)
        components, new_components = captures
        components = {
            name: (component, inputs, new_components[name][1]) for name, (component, inputs) in components.items()
        }
        return (components, model, prompts[0]) if return_model else components

    def _check_generate(self, exporter, config, model, inputs, generation_config, dynamic, check_tokens):
        """The whole generation export, run through its runtime, generates the model's tokens through
        `generate`: ids step by step while both runs share a prefix (scores too in half precision), stopping at the
        first step where they part, which only a near-tie in eager's scores excuses.

        A static export bakes its cache's length, so it runs only on a static cache; a multi-modal one also bakes
        the prompt's length into its embedding graphs, so it doesn't run.
        """
        static_cache = generation_config is not None and generation_config.cache_implementation == "static"
        if not (dynamic or static_cache) or (not dynamic and is_multimodal(model)):
            return
        # Image features turned into VQ token ids (GLM-Image), which the runtime refuses to assemble
        if getattr(model.config, "vq_config", None) is not None:
            return
        # Tensors only: the eager side's own `generate` may take more (whisper's `force_unique_generate_call`).
        inputs = {key: value for key, value in inputs.items() if isinstance(value, torch.Tensor) and key != "labels"}
        generation_config = copy.deepcopy(generation_config) if generation_config is not None else GenerationConfig()
        # `eos_token_id=-1` keeps both sides running every step, so the ids compare directly.
        generation_config.update(
            max_new_tokens=4,
            min_new_tokens=4,
            do_sample=False,
            eos_token_id=-1,
            output_scores=True,
            return_dict_in_generate=True,
        )
        if static_cache:
            text = next(inputs[key] for key in ("input_ids", "inputs_embeds", "input_features") if key in inputs)
            generation_config.max_cache_len = text.shape[1] + 8
        exported = exporter.export_for_generation(
            model, copy.deepcopy(inputs), config, generation_config=generation_config, multi_token_decode=dynamic
        )
        # A single-token decode graph (a static export's) leaves the prompt to a graph of its own.
        self.assertEqual("prefill_model" in exported.components, not dynamic)
        with torch.no_grad():
            expected = model.generate(**copy.deepcopy(inputs), generation_config=generation_config)
        # The fresh export: saving and loading it back is `test_runtime.py`'s.
        generated = exported.generate(**copy.deepcopy(inputs), generation_config=generation_config)
        self.assertEqual(
            len(generated.scores), len(expected.scores), "the export generated a different number of steps"
        )
        if not check_tokens:
            return
        half = module_dtype(model) in (torch.float16, torch.bfloat16)
        start = expected.sequences.shape[1] - len(expected.scores)
        for step, (expected_scores, generated_scores) in enumerate(zip(expected.scores, generated.scores)):
            if half:
                torch.testing.assert_close(generated_scores.cpu(), expected_scores.cpu(), atol=1.6e-2, rtol=1.6e-2)
            expected_ids = expected.sequences[:, start + step].tolist()
            generated_ids = generated.sequences[:, start + step].tolist()
            if generated_ids == expected_ids:
                continue
            # The runs now carry different prefixes; only eager being on a coin flip excuses the split.
            top2 = expected_scores.float().topk(2, dim=-1).values
            self.assertLess(
                (top2[:, 0] - top2[:, 1]).min().item(),
                3.2e-2 if half else 5e-3,
                f"the export picked {generated_ids} where eager picked {expected_ids} at step {step}, and eager was "
                "confident about it",
            )
            break

    @staticmethod
    def _calls_served(components: dict, name: str) -> dict:
        """`{call: (inputs, new_inputs)}` an exported component also runs on: the prefill calls, for a decode graph
        that serves the prefill step too."""
        if name != decode_graph_name(components) or "prefill" not in components:
            return {}
        _, inputs, new_inputs = components["prefill"]
        return {"the prefill step": inputs, "the new prompt's prefill step": new_inputs}

    # ──────────────────── torch.export tests ─────────────────────

    @GENERATE_EXPORT_PARAMS
    @slow
    @pytest.mark.torch_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_torch_export_generate(self, dynamic, generation_config, atol=1e-4, rtol=1e-4):
        """Export each generation component with ``torch.export`` and check it against eager, on its traced inputs and on new
        ones."""
        self._skip_if_not_exportable()
        exporter = DynamoExporter()
        config = DynamoConfig(dynamic=dynamic)

        for model_class in self.all_generative_model_classes:
            if self._should_skip(
                model_class, generate=True, dynamic=dynamic, backend="dynamo", generation_config=generation_config
            ):
                continue
            check_exactness = not self._should_skip_exactness(
                model_class, generate=True, dynamic=dynamic, backend="dynamo", generation_config=generation_config
            )
            components, full_model, full_inputs = self._prepare_export_generate_model_and_inputs(
                model_class,
                dynamic=dynamic,
                generation_config=generation_config,
                multi_token_decode=dynamic,
                return_model=True,
                device=torch_device,
            )
            for name, (model, inputs, new_inputs) in components.items():
                if name == "prefill":
                    continue
                # A cache whose shared layers stay uninitialized keeps their `cumulative_length` on the CPU.
                cache = inputs.get("cache")
                check_device = not any(
                    hasattr(layer, "is_initialized")
                    and not layer.is_initialized
                    and hasattr(layer, "cumulative_length")
                    for layer in getattr(cache, "layers", [])
                )
                with self.subTest(f"{model_class.__name__}/{name}"):
                    self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        check_device=check_device,
                        served=self._calls_served(components, name),
                    )

            with self.subTest(f"{model_class.__name__}/generate"):
                self._check_generate(
                    exporter, config, full_model, full_inputs, generation_config, dynamic, check_exactness
                )

    # ──────────────────────── ONNX tests ─────────────────────────

    @GENERATE_EXPORT_PARAMS
    @slow
    @require_onnxscript
    @require_onnxruntime
    @pytest.mark.onnx_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_onnx_export_generate(self, dynamic, generation_config, atol=1e-3, rtol=1e-3):
        """Export each generation component to ONNX and check it against eager, on its traced inputs and on new
        ones."""
        self._skip_if_not_exportable()
        exporter = OnnxExporter()

        for model_class in self.all_generative_model_classes:
            if self._should_skip(
                model_class, generate=True, dynamic=dynamic, backend="onnx", generation_config=generation_config
            ):
                continue

            optimize = _onnx_optimize_enabled(model_class, dynamic)
            # The fusions need the onnxscript optimization, and target the CPU and CUDA providers only.
            ort_fusions = torch_device if optimize and torch_device in ("cpu", "cuda") else None
            config = OnnxConfig(dynamic=dynamic, optimize=optimize, ort_fusions=ort_fusions)

            check_exactness = not self._should_skip_exactness(
                model_class, generate=True, dynamic=dynamic, backend="onnx", generation_config=generation_config
            )
            components, full_model, full_inputs = self._prepare_export_generate_model_and_inputs(
                model_class,
                dynamic=dynamic,
                generation_config=generation_config,
                multi_token_decode=dynamic,
                return_model=True,
                device=torch_device,
            )
            for name, (model, inputs, new_inputs) in components.items():
                if name == "prefill":
                    continue
                with self.subTest(f"{model_class.__name__}/{name}"):
                    self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        served=self._calls_served(components, name),
                        check_device=False,
                    )

            with self.subTest(f"{model_class.__name__}/generate"):
                self._check_generate(
                    exporter, config, full_model, full_inputs, generation_config, dynamic, check_exactness
                )

    # ──────────────────── OpenVINO tests ─────────────────────────

    @slow
    @GENERATE_EXPORT_PARAMS
    @require_openvino
    @pytest.mark.openvino_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @disable_hub_kernels
    def test_openvino_export_generate(self, dynamic, generation_config, atol=1e-3, rtol=1e-3):
        """Export each generation component to OpenVINO and check it against eager, on its traced inputs and on new
        ones."""
        self._skip_if_not_exportable()
        exporter = OpenVINOExporter()
        config = OpenVINOConfig(dynamic=dynamic)

        for model_class in self.all_generative_model_classes:
            if self._should_skip(
                model_class, generate=True, dynamic=dynamic, backend="openvino", generation_config=generation_config
            ):
                continue

            check_exactness = not self._should_skip_exactness(
                model_class, generate=True, dynamic=dynamic, backend="openvino", generation_config=generation_config
            )
            components, full_model, full_inputs = self._prepare_export_generate_model_and_inputs(
                model_class,
                dynamic=dynamic,
                generation_config=generation_config,
                multi_token_decode=dynamic,
                return_model=True,
                device=torch_device,
            )
            for name, (model, inputs, new_inputs) in components.items():
                if name == "prefill":
                    continue
                with self.subTest(f"{model_class.__name__}/{name}"):
                    self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        served=self._calls_served(components, name),
                        check_device=False,
                        run=_run_openvino_program,
                    )

            with self.subTest(f"{model_class.__name__}/generate"):
                self._check_generate(
                    exporter, config, full_model, full_inputs, generation_config, dynamic, check_exactness
                )

    # ──────────────────────── MLX tests ──────────────────────────

    @GENERATE_EXPORT_PARAMS
    @slow
    @require_mlx
    @pytest.mark.mlx_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_mlx_export_generate(self, dynamic, generation_config, atol=1e-3, rtol=1e-3):
        """Export each generation component to MLX and check it against eager, on its traced inputs and on new
        ones."""
        self._skip_if_not_exportable()
        exporter = MLXExporter()
        config = MLXConfig(dynamic=dynamic)

        for model_class in self.all_generative_model_classes:
            if self._should_skip(
                model_class, generate=True, dynamic=dynamic, backend="mlx", generation_config=generation_config
            ):
                continue

            check_exactness = not self._should_skip_exactness(
                model_class, generate=True, dynamic=dynamic, backend="mlx", generation_config=generation_config
            )
            components, full_model, full_inputs = self._prepare_export_generate_model_and_inputs(
                model_class,
                dynamic=dynamic,
                generation_config=generation_config,
                multi_token_decode=dynamic,
                return_model=True,
                device=torch_device,
            )
            for name, (model, inputs, new_inputs) in components.items():
                if name == "prefill":
                    continue
                with self.subTest(f"{model_class.__name__}/{name}"):
                    self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        served=self._calls_served(components, name),
                        check_device=False,
                    )

            with self.subTest(f"{model_class.__name__}/generate"):
                self._check_generate(
                    exporter, config, full_model, full_inputs, generation_config, dynamic, check_exactness
                )

    # ──────────────────── ExecuTorch tests ───────────────────────

    @EXECUTORCH_GENERATE_EXPORT_PARAMS
    @slow
    @require_executorch
    @pytest.mark.executorch_export_test
    @pytest.mark.timeout(EXPORT_TEST_TIMEOUT)
    @require_torch_greater_or_equal(MIN_EXPORT_TORCH_VERSION)
    @disable_hub_kernels
    def test_executorch_export_generate(self, backend, dynamic, generation_config, atol=1e-3, rtol=1e-3):
        """Export each generation component to ExecuTorch and check it against eager, on its traced inputs and on new
        ones."""

        self._skip_if_not_exportable()
        exporter = ExecutorchExporter()
        config = ExecutorchConfig(backend=backend, dynamic=dynamic)

        for model_class in self.all_generative_model_classes:
            if self._should_skip(
                model_class,
                generate=True,
                dynamic=dynamic,
                backend=("executorch", backend),
                generation_config=generation_config,
            ):
                continue
            check_exactness = not self._should_skip_exactness(
                model_class,
                generate=True,
                dynamic=dynamic,
                backend=("executorch", backend),
                generation_config=generation_config,
            )
            components, full_model, full_inputs = self._prepare_export_generate_model_and_inputs(
                model_class,
                dynamic=dynamic,
                generation_config=generation_config,
                multi_token_decode=dynamic,
                return_model=True,
                device="cpu",
            )
            runs = True
            for name, (model, inputs, new_inputs) in components.items():
                if name == "prefill":
                    continue
                with self.subTest(f"{model_class.__name__}/{name}"):
                    exported = self._check_export(
                        exporter,
                        config,
                        model,
                        inputs,
                        new_inputs,
                        atol=atol,
                        rtol=rtol,
                        check_exactness=check_exactness,
                        served=self._calls_served(components, name),
                        check_device=False,
                        run=_run_executorch_program,
                    )
                    # An ExecuTorch runtime limitation, not an export defect: nothing to generate with
                    runs = runs and exported is not None
            if runs:
                with self.subTest(f"{model_class.__name__}/generate"):
                    self._check_generate(
                        exporter, config, full_model, full_inputs, generation_config, dynamic, check_exactness
                    )
