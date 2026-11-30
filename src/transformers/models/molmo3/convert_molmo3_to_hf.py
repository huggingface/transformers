# Copyright 2026 the HuggingFace Team. All rights reserved.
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
"""Converts a checkpoint of the standalone Molmo3 implementation (`allenai/molmo3-hf`) to a Transformers checkpoint.

The weights load as they are (see the `molmo3` entry of `conversion_mapping.py`); this writes the Transformers config,
the processor (image and video processors, tokenizer and chat template) and the generation config.

    python src/transformers/models/molmo3/convert_molmo3_to_hf.py --input_dir molmo3-hf-prelease-v11 --output_dir molmo3-4b-hf
"""

import argparse
import json
import os

from transformers import (
    AutoTokenizer,
    GenerationConfig,
    Molmo3Config,
    Molmo3ForConditionalGeneration,
    Molmo3ImageProcessor,
    Molmo3Processor,
    Molmo3VideoProcessor,
)


CHAT_TEMPLATE = r"""{#- Count the images of the conversation. If there are more than one, each is prefixed with "Image <n>" -#}
{%- set counts = namespace(images=0, image=0) -%}
{%- for message in messages -%}
    {%- if message['content'] is not string -%}
        {%- for item in message['content'] -%}
            {%- if item['type'] == 'image' -%}
                {%- set counts.images = counts.images + 1 -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
{%- endfor -%}

{%- for message in messages -%}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) or message['role'] not in ['user', 'assistant'] -%}
        {{- raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') -}}
    {%- endif -%}

    {%- set text = namespace(value='') -%}
    {%- if message['content'] is string -%}
        {%- set text.value = message['content'] -%}
    {%- else -%}
        {%- for item in message['content'] -%}
            {%- if item['type'] == 'image' -%}
                {%- set counts.image = counts.image + 1 -%}
                {%- if counts.images > 1 -%}
                    {%- set text.value = text.value + 'Image ' + counts.image|string -%}
                {%- endif -%}
                {%- set text.value = text.value + '<|image|>' -%}
            {%- elif item['type'] == 'video' -%}
                {%- set text.value = text.value + '<|video|>' -%}
            {%- elif item['type'] == 'text' -%}
                {%- if item['style'] is defined and item['style'] -%}
                    {%- set text.value = text.value + item['style'] + ': ' + item['text'] -%}
                {%- else -%}
                    {%- set text.value = text.value + item['text'] -%}
                {%- endif -%}
            {%- elif item['type'] == 'points' -%}
                {%- set coords = namespace(value='') -%}
                {%- for coordinate in item['coordinates'] -%}
                    {%- set coords.value = coords.value + '<|POINT_PATCH|><|POINT_SUBPATCH|><|POINT_LOC|>' + loop.index|string -%}
                {%- endfor -%}
                {%- set tag = '<points coords="' + coords.value + '<|POINT_PATCH|>"' -%}
                {%- if item['label'] is defined and item['label'] -%}
                    {%- set text.value = text.value + tag + '>' + item['label'] + '</points>' -%}
                {%- else -%}
                    {%- set text.value = text.value + tag + '/>' -%}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}

    {%- if message['role'] == 'user' -%}
        {%- if not loop.first -%}
            {{- '<|im_end|>\n' -}}
        {%- endif -%}
        {{- '<|im_start|>user\n' + text.value + '<|im_end|>\n' -}}
    {%- else -%}
        {{- '<|im_start|>assistant\n' + text.value -}}
    {%- endif -%}
{%- endfor -%}

{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
{%- endif -%}
"""

# Parses a generated answer back into an assistant message (`processor.parse_response`). Its grounding tags stay in
# the content: the chat template writes them back as they were generated.
RESPONSE_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<|im_start|>assistant\n",
    "fields": {"content": {"close": ["<|im_end|>", "<|endoftext|>"], "content": "text"}},
}


def convert_config(original: dict) -> Molmo3Config:
    """The Transformers config of the `config.json` of a standalone checkpoint."""
    vision_config = {k: v for k, v in original["vit_config"].items() if k != "model_type"}
    if isinstance(vision_config.get("image_size"), int):
        vision_config["image_size"] = [vision_config["image_size"]] * 2
    vision_config["num_key_value_heads"] = vision_config["num_attention_heads"]

    adapter_config = {k: v for k, v in original["adapter_config"].items() if k != "model_type"}
    # The checkpoints only hold the ViT layers up to the deepest one the adapter reads
    num_vit_layers = vision_config["num_hidden_layers"]
    vision_feature_layer = [layer % num_vit_layers for layer in adapter_config.pop("vit_layers")]
    vision_config["num_hidden_layers"] = max(vision_feature_layer) + 1
    adapter_config["vision_feature_layer"] = vision_feature_layer
    adapter_config["num_pooling_positions"] = adapter_config.pop("max_pooling_size")
    adapter_config["num_key_value_heads"] = adapter_config["num_attention_heads"]
    adapter_config["hidden_size"] = vision_config["hidden_size"]
    adapter_config["text_hidden_size"] = original["text_config"]["hidden_size"]

    text_config = {k: v for k, v in original["text_config"].items() if k not in ("model_type", "tie_word_embeddings")}
    # The extra (special token) embeddings are concatenated onto the base ones at load time
    text_config["vocab_size"] += text_config.pop("additional_vocab_size")
    text_config["rms_norm_eps"] = text_config.pop("layer_norm_eps")
    text_config["rope_parameters"] = {"rope_type": "default", "rope_theta": text_config.pop("rope_theta")}

    ignored = {"architectures", "model_type", "transformers_version", "use_cache", "tie_word_embeddings"}
    config = {k: v for k, v in original.items() if k not in ignored | {"vit_config", "adapter_config", "text_config"}}
    config["subpatch_location_size"] = config.pop("patch_location")
    config["subpatch_hidden_size"] = config.pop("subpatch_hidden")
    return Molmo3Config(
        vision_config=vision_config,
        adapter_config=adapter_config,
        text_config=text_config,
        architectures=["Molmo3ForConditionalGeneration"],
        **config,
    )


def convert(input_dir: str, output_dir: str, save_weights: bool = True):
    with open(os.path.join(input_dir, "config.json"), encoding="utf-8") as f:
        config = convert_config(json.load(f))
    with open(os.path.join(input_dir, "processor_config.json"), encoding="utf-8") as f:
        processor_config = json.load(f)

    # Batched generation pads on the left
    tokenizer = AutoTokenizer.from_pretrained(
        input_dir,
        config=config,
        padding_side="left",
        model_max_length=config.text_config.max_position_embeddings,
        image_token="<|image|>",
        video_token="<|video|>",
        image_start_token="<im_start>",
        low_res_image_start_token="<low_res_im_start>",
        image_end_token="<im_end>",
        image_patch_token="<im_patch>",
        image_low_res_token="<im_low>",
        image_col_token="<im_col>",
        frame_start_token="<frame_start>",
        frame_end_token="<frame_end>",
        point_patch_token="<|POINT_PATCH|>",
        point_subpatch_token="<|POINT_SUBPATCH|>",
        point_location_token="<|POINT_LOC|>",
        center_patch_token="<|CENTER_PATCH|>",
        corresponding_patch_token="<|CORRESPONDING_PATCH|>",
        segmentation_mask_token="<|SEG_MASK|>",
    )
    # save_pretrained writes the named tokens as top-level fields from the special tokens map.
    tokenizer.init_kwargs.pop("model_specific_special_tokens", None)
    # Offline mode applies only while reading the source checkpoint.
    tokenizer.init_kwargs.pop("local_files_only", None)
    config.text_config.eos_token_id = tokenizer.eos_token_id
    config.text_config.pad_token_id = tokenizer.pad_token_id
    tokenizer.response_template = RESPONSE_TEMPLATE
    processor = Molmo3Processor(
        image_processor=Molmo3ImageProcessor(max_crops=processor_config.get("max_crops", 8)),
        video_processor=Molmo3VideoProcessor(
            num_frames=processor_config.get("max_frames", 128), max_fps=processor_config.get("max_fps", 2.0)
        ),
        tokenizer=tokenizer,
        chat_template=CHAT_TEMPLATE,
        subpatch_location_size=config.subpatch_location_size,
    )
    generation_config = GenerationConfig.from_pretrained(input_dir)

    os.makedirs(output_dir, exist_ok=True)
    if save_weights:
        model = Molmo3ForConditionalGeneration.from_pretrained(input_dir, config=config, dtype=config.dtype)
        model.generation_config = generation_config
        model.save_pretrained(output_dir)
    else:
        config.save_pretrained(output_dir)
        generation_config.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory of the standalone Molmo3 checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Directory to write the Transformers checkpoint to.")
    parser.add_argument(
        "--no_weights",
        action="store_true",
        help="Write only the config, processor and generation config (the original weights load as they are).",
    )
    args = parser.parse_args()
    convert(args.input_dir, args.output_dir, save_weights=not args.no_weights)


if __name__ == "__main__":
    main()
