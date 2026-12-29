# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import enum
import os
from collections.abc import Sized
from functools import partial
from itertools import groupby
from typing import Any, Union, overload

from ..generation import GenerationConfig
from ..processing_utils import ProcessingKwargs, Unpack
from ..utils import (
    add_end_docstrings,
    is_torch_available,
    is_vision_available,
    logging,
    requires_backends,
)
from ..utils.chat_template_utils import Chat
from .base import (
    Pipeline,
    build_pipeline_init_args,
    pad_collate_fn,
)


if is_vision_available():
    from PIL import Image

    from ..image_utils import load_images, valid_images


if is_torch_available():
    from torch.utils.data import DataLoader

    from ..models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
    from .pt_utils import (
        KeyDataset,
        PipelineChunkIterator,
        PipelineIterator,
    )

logger = logging.get_logger(__name__)

IMAGE_TOKEN = "<image>"


class ReturnType(enum.Enum):
    TENSORS = 0
    NEW_TEXT = 1
    FULL_TEXT = 2


@add_end_docstrings(build_pipeline_init_args(has_processor=True))
class ImageTextToTextPipeline(Pipeline):
    """
    Image-text-to-text pipeline using an `AutoModelForImageTextToText`. This pipeline generates text given an image and text.
    When the underlying model is a conversational model, it can also accept one or more chats,
    in which case the pipeline will operate in chat mode and will continue the chat(s) by adding its response(s).
    Each chat takes the form of a list of dicts, where each dict contains "role" and "content" keys.

    Unless the model you're using explicitly sets these generation parameters in its configuration files
    (`generation_config.json`), the following default values will be used:
    - max_new_tokens: 256

    Example:

    ```python
    >>> from transformers import pipeline

    >>> pipe = pipeline(task="image-text-to-text", model="Salesforce/blip-image-captioning-base")
    >>> pipe("https://huggingface.co/datasets/Narsil/image_dummy/raw/main/parrots.png", text="A photo of")
    [{'generated_text': 'a photo of two birds'}]
    ```

    ```python
    >>> from transformers import pipeline

    >>> pipe = pipeline("image-text-to-text", model="llava-hf/llava-interleave-qwen-0.5b-hf")
    >>> messages = [
    >>>     {
    >>>         "role": "user",
    >>>         "content": [
    >>>             {
    >>>                 "type": "image",
    >>>                 "url": "https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg",
    >>>             },
    >>>             {"type": "text", "text": "Describe this image."},
    >>>         ],
    >>>     },
    >>>     {
    >>>         "role": "assistant",
    >>>         "content": [
    >>>             {"type": "text", "text": "There is a dog and"},
    >>>         ],
    >>>     },
    >>> ]
    >>> pipe(text=messages, max_new_tokens=20, return_full_text=False)
    [{'input_text': [{'role': 'user',
        'content': [{'type': 'image',
        'url': 'https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets/resolve/main/images/qwen_vl_demo.jpeg'},
        {'type': 'text', 'text': 'Describe this image.'}]},
    {'role': 'assistant',
        'content': [{'type': 'text', 'text': 'There is a dog and'}]}],
    'generated_text': ' a person in the image. The dog is sitting on the sand, and the person is sitting on'}]
    ```

    Learn more about the basics of using a pipeline in the [pipeline tutorial](../pipeline_tutorial)

    This image-text to text pipeline can currently be loaded from pipeline() using the following task identifier:
    "image-text-to-text".

    See the list of available models on
    [huggingface.co/models](https://huggingface.co/models?pipeline_tag=image-text-to-text).
    """

    _load_processor = True
    _load_image_processor = False
    _load_feature_extractor = False
    _load_tokenizer = False

    _pipeline_calls_generate = True
    # Make sure the docstring is updated when the default generation config is changed
    _default_generation_config = GenerationConfig(
        max_new_tokens=256,
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        requires_backends(self, "vision")
        self.check_model_type(MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES)
        # Decoder-only models require left-padding for correct batched generation. Encoder-decoder models are
        # untouched, and so are processors with another component that sets its own padding side, because the
        # collator only knows the tokenizer and one feature extractor or image processor.
        components = [getattr(self.processor, name, None) for name in ("audio_processor", "qformer_tokenizer")]
        if (
            self.tokenizer is not None
            and self.tokenizer.padding_side == "right"
            and not getattr(self.model.config, "is_encoder_decoder", False)
            and all(getattr(component, "padding_side", None) is None for component in components)
        ):
            self.tokenizer.padding_side = "left"

    def _sanitize_parameters(
        self,
        max_new_tokens=None,
        generate_kwargs=None,
        timeout=None,
        return_full_text=None,
        return_tensors=None,
        return_type=None,
        clean_up_tokenization_spaces=None,
        stop_sequence=None,
        continue_final_message=None,
        skip_special_tokens=None,
        processor_kwargs=None,
        **kwargs: Unpack[ProcessingKwargs],
    ):
        forward_kwargs = {}
        preprocess_params = {}
        postprocess_params = {}

        # Preprocess params
        preprocess_params.update(kwargs)
        if timeout is not None:
            preprocess_params["timeout"] = timeout
        if continue_final_message is not None:
            preprocess_params["continue_final_message"] = continue_final_message
        if processor_kwargs is not None:
            preprocess_params["processor_kwargs"] = processor_kwargs

        # Forward kwargs
        if generate_kwargs is not None:
            generate_kwargs = generate_kwargs.copy()
            forward_kwargs["generate_kwargs"] = generate_kwargs
        if stop_sequence is not None:
            if generate_kwargs is None:
                generate_kwargs = {}
            if isinstance(stop_sequence, str):
                stop_sequence = [stop_sequence]
            generate_kwargs["stop_strings"] = stop_sequence
            generate_kwargs["tokenizer"] = self.processor.tokenizer
        if generate_kwargs is not None:
            forward_kwargs["generate_kwargs"] = generate_kwargs
        if max_new_tokens is not None:
            if "generate_kwargs" not in forward_kwargs:
                forward_kwargs["generate_kwargs"] = {}
            if "max_new_tokens" in forward_kwargs["generate_kwargs"]:
                raise ValueError(
                    "'max_new_tokens' is defined twice, once in 'generate_kwargs' and once as a direct parameter,"
                    " please use only one"
                )
            forward_kwargs["generate_kwargs"]["max_new_tokens"] = max_new_tokens

        # Postprocess params
        if return_full_text is not None and return_type is None:
            if return_tensors is not None:
                raise ValueError("`return_full_text` is mutually exclusive with `return_tensors`")
            return_type = ReturnType.FULL_TEXT if return_full_text else ReturnType.NEW_TEXT
        if return_tensors is not None and return_type is None:
            return_type = ReturnType.TENSORS
        if return_type is not None:
            postprocess_params["return_type"] = return_type
        if continue_final_message is not None:
            postprocess_params["continue_final_message"] = continue_final_message
        if clean_up_tokenization_spaces is not None:
            postprocess_params["clean_up_tokenization_spaces"] = clean_up_tokenization_spaces
        if skip_special_tokens is not None:
            postprocess_params["skip_special_tokens"] = skip_special_tokens

        if "tools" in kwargs:
            postprocess_params["tools"] = kwargs["tools"]
        return preprocess_params, forward_kwargs, postprocess_params

    @overload
    def __call__(
        self,
        image: Union[str, "Image.Image"] | None = None,
        text: str | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]: ...

    @overload
    def __call__(
        self,
        image: list[str] | list["Image.Image"] | None = None,
        text: list[str] | None = None,
        **kwargs: Any,
    ) -> list[list[dict[str, Any]]]: ...

    def __call__(
        self,
        images: Union[
            str, list[str], list[list[str]], "Image.Image", list["Image.Image"], list[list["Image.Image"]], list[dict]
        ]
        | None = None,
        text: str | list[str] | list[dict] | None = None,
        **kwargs,
    ) -> list[dict[str, Any]] | list[list[dict[str, Any]]]:
        """
        Generate a text given text and the image(s) passed as inputs.

        Args:
            images (`str`, `list[str]`, `PIL.Image, `list[PIL.Image]`, `list[dict[str, Union[str, PIL.Image]]]`):
                The pipeline handles three types of images:

                - A string containing a HTTP(s) link pointing to an image
                - A string containing a local path to an image
                - An image loaded in PIL directly

                The pipeline accepts either a single image or a batch of images. Finally, this pipeline also supports
                the chat format (see `text`) containing images and text in this argument.
            text (str, list[str], `list[dict[str, Union[str, PIL.Image]]]`):
                The text to be used for generation. If a list of strings is passed, the length of the list should be
                the same as the number of images. Text can also follow the chat format: a list of dictionaries where
                each dictionary represents a message in a conversation. Each dictionary should have two keys: 'role'
                and 'content'. 'role' should be one of 'user', 'system' or 'assistant'. 'content' should be a list of
                dictionary containing the text of the message and the type of the message. The type of the message
                can be either 'text' or 'image'. If the type is 'image', no text is needed.
            return_tensors (`bool`, *optional*, defaults to `False`):
                Returns the tensors of predictions (as token indices) in the outputs. If set to
                `True`, the decoded text is not returned.
            return_text (`bool`, *optional*):
                Returns the decoded texts in the outputs.
            return_full_text (`bool`, *optional*, defaults to `True`):
                If set to `False` only added text is returned, otherwise the full text is returned. Cannot be
                specified at the same time as `return_text`.
            clean_up_tokenization_spaces (`bool`, *optional*):
                Whether or not to clean up the potential extra spaces in the text output. Defaults to the tokenizer's
                `clean_up_tokenization_spaces` setting.
            continue_final_message( `bool`, *optional*): This indicates that you want the model to continue the
                last message in the input chat rather than starting a new one, allowing you to "prefill" its response.
                By default this is `True` when the final message in the input chat has the `assistant` role and
                `False` otherwise, but you can manually override that behaviour by setting this flag.

        Return:
            A list or a list of list of `dict`: Each result comes as a dictionary with the following key (cannot
            return a combination of both `generated_text` and `generated_token_ids`):

            - **generated_text** (`str`, present when `return_text=True`) -- The generated text.
            - **generated_token_ids** (`torch.Tensor`, present when `return_tensors=True`) -- The token
                ids of the generated text.
            - **input_text** (`str`) -- The input text.
        """
        if images is None and text is None:
            raise ValueError("You must at least provide either text or images.")

        def _is_chat(arg):
            return isinstance(arg, (list, tuple, KeyDataset)) and isinstance(arg[0], (list, tuple, dict))

        if _is_chat(text):
            if images is not None:
                raise ValueError(
                    "Invalid input: you passed `chat` and `images` as separate input arguments. "
                    "Images must be placed inside the chat message's `content`. For example, "
                    "'content': ["
                    "      {'type': 'image', 'url': 'image_url'}, {'type': 'text', 'text': 'Describe the image.'}}"
                    "]"
                )
            # We have one or more prompts in list-of-dicts format, so this is chat mode
            if isinstance(text[0], dict):
                return super().__call__(Chat(text), **kwargs)
            else:
                chats = [Chat(chat) for chat in text]  # 🐈 🐈 🐈
                return super().__call__(chats, **kwargs)

        # Same as above, but the `images` argument contains the chat. This can happen e.g. is the user only passes a
        # chat as a positional argument.
        elif text is None and _is_chat(images):
            # We have one or more prompts in list-of-dicts format, so this is chat mode
            if isinstance(images[0], dict):
                return super().__call__(Chat(images), **kwargs)
            else:
                chats = [Chat(image) for image in images]  # 🐈 🐈 🐈
                return super().__call__(chats, **kwargs)

        elif images is not None and text is None and not valid_images(images):
            """
            Supports the following format
            - {"image": image, "text": text}
            - [{"image": image, "text": text}]
            - Generator and datasets
            This is a common pattern in other multimodal pipelines, so we support it here as well.
            """
            return super().__call__(images, **kwargs)

        # encourage the user to use the chat format if supported
        if getattr(self.processor, "chat_template", None) is not None:
            logger.warning_once(
                "The input data was not formatted as a chat with dicts containing 'role' and 'content' keys, even "
                "though this model supports chat. Consider using the chat format for better results. For more "
                "information, see https://huggingface.co/docs/transformers/en/chat_templating"
            )

        # support text only generation
        if images is None:
            return super().__call__(text, **kwargs)
        if text is None:
            raise ValueError("You must provide text for this pipeline.")

        return super().__call__({"images": images, "text": text}, **kwargs)

    def _preprocess_chat(self, inputs, continue_final_message=None, timeout=None, **processing_kwargs):
        is_batched = isinstance(inputs, list)
        chats = inputs if is_batched else [inputs]

        # If the user passes a chat that ends in an assistant message, we treat it as a prefill by default
        # because very few models support multiple separate, consecutive assistant messages
        if continue_final_message is None:
            continue_final_message = chats[0].messages[-1]["role"] == "assistant"

        # Processor kwargs are passed separately from jinja kwargs to chat template
        # but it was added only in https://github.com/huggingface/transformers/pull/44881
        processor_kwargs = dict(processing_kwargs.pop("processor_kwargs", None) or {})

        if is_batched:
            # Match pipeline batching semantics while letting the processor
            # handle modality-specific padding and image-token alignment.
            if "padding" in processing_kwargs or self.processor.tokenizer.__class__.__name__ == "MistralCommonBackend":
                if processing_kwargs.get("padding") in (None, False, "do_not_pad"):
                    processing_kwargs["padding"] = True
            elif "padding" in processor_kwargs:
                if processor_kwargs["padding"] in (None, False, "do_not_pad"):
                    processor_kwargs["padding"] = True
            else:
                text_kwargs = dict(processor_kwargs.get("text_kwargs", {}))
                if text_kwargs.get("padding") in (None, False, "do_not_pad"):
                    text_kwargs["padding"] = True
                processor_kwargs["text_kwargs"] = text_kwargs

        chat_template_kwargs = {
            "continue_final_message": continue_final_message,
            "return_tensors": "pt",
            "tokenize": True,
            "return_dict": True,
            "add_generation_prompt": not continue_final_message,
            "processor_kwargs": processor_kwargs,
            **processing_kwargs,
        }

        # Handle Mistral tokenizer which does not accept processing kwargs
        if self.processor.tokenizer.__class__.__name__ == "MistralCommonBackend":
            chat_template_kwargs = {
                k: v
                for k, v in chat_template_kwargs.items()
                if k
                in (
                    "continue_final_message",
                    "add_generation_prompt",
                    "tokenize",
                    "return_dict",
                    "return_tensors",
                    "padding",
                    "truncation",
                    "max_length",
                )
            }

        model_inputs = self.processor.apply_chat_template(
            [chat.messages for chat in chats] if is_batched else inputs.messages,
            **chat_template_kwargs,
        ).to(dtype=self.dtype)
        model_inputs["text"] = inputs
        return model_inputs

    def preprocess(self, inputs=None, timeout=None, continue_final_message=None, **processing_kwargs):
        if isinstance(inputs, Chat):
            return self._preprocess_chat(inputs, continue_final_message=continue_final_message, **processing_kwargs)

        # In case we only have text inputs
        if isinstance(inputs, (list, tuple, str)):
            images = None
            text = inputs
            inputs_text = inputs
        else:
            images = load_images(inputs["images"], timeout=timeout)
            text = inputs["text"]
            inputs_text = inputs["text"]

        # if batched text inputs, we set padding to True unless specified otherwise
        processor_kwargs = processing_kwargs.pop("processor_kwargs", None)
        if processor_kwargs is None:
            processor_kwargs = processing_kwargs
        if isinstance(text, (list, tuple)) and len(text) > 1:
            processor_kwargs.setdefault("padding", True)
        model_inputs = self.processor(images=images, text=text, return_tensors="pt", **processor_kwargs).to(
            dtype=self.dtype
        )

        model_inputs["text"] = inputs_text

        return model_inputs

    @staticmethod
    def _identity(input_):
        return input_

    def _preprocess_batch(self, inputs, **preprocess_params):
        def continuation_mode(input_):
            if not isinstance(input_, Chat):
                return None
            continuation = preprocess_params.get("continue_final_message")
            if continuation is None:
                continuation = input_.messages[-1]["role"] == "assistant"
            return continuation

        batches = []
        # Chat templates accept a single continuation mode for a batch.
        # Group consecutive compatible inputs to preserve output ordering.
        for mode, group in groupby(inputs, key=continuation_mode):
            group = list(group)

            if len(group) == 1:
                model_inputs = self.preprocess(group[0], **preprocess_params)
            elif mode is not None:
                model_inputs = self._preprocess_chat(group, **preprocess_params)
            else:
                feature_extractor = (
                    self.feature_extractor if self.feature_extractor is not None else self.image_processor
                )
                collate_fn = pad_collate_fn(self.tokenizer, feature_extractor)
                model_inputs = collate_fn([self.preprocess(item, **preprocess_params) for item in group])

            batches.append((model_inputs, len(group)))

        return batches

    def _forward_batches(self, batches, forward_params, postprocess_params):
        for model_inputs, batch_size in batches:
            # Use the standard pipeline unbatching logic for each group.
            # A fresh iterator also handles groups smaller than batch_size.
            outputs = PipelineIterator(
                [model_inputs],
                self.forward,
                forward_params,
                loader_batch_size=batch_size,
            )
            for output in outputs:
                yield self.postprocess(output, **postprocess_params)

    def get_iterator(self, inputs, num_workers, batch_size, preprocess_params, forward_params, postprocess_params):
        if batch_size == 1 or (isinstance(inputs, list) and not any(isinstance(item, Chat) for item in inputs)):
            return super().get_iterator(
                inputs, num_workers, batch_size, preprocess_params, forward_params, postprocess_params
            )

        # Keep chats unprocessed until the DataLoader forms a batch.
        if isinstance(inputs, Sized):
            dataset = inputs
        else:
            if num_workers > 1:
                logger.warning("Setting num_workers=1 for iterable pipeline inputs.")
                num_workers = 1
            dataset = PipelineIterator(inputs, self._identity, {})

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        dataloader = DataLoader(
            dataset,
            num_workers=num_workers,
            batch_size=batch_size,
            collate_fn=partial(self._preprocess_batch, **preprocess_params),
        )

        return PipelineChunkIterator(
            dataloader,
            self._forward_batches,
            {
                "forward_params": forward_params,
                "postprocess_params": postprocess_params,
            },
        )

    def _forward(self, model_inputs, generate_kwargs=None):
        generate_kwargs = {} if generate_kwargs is None else generate_kwargs
        prompt_text = model_inputs.pop("text")
        input_ids = (
            model_inputs["input_ids"] if "input_ids" in model_inputs else model_inputs["decoder_input_ids"]
        )  # for decoder-only models

        generate_kwargs = self._prepare_generate_kwargs(generate_kwargs, return_dict_in_generate=False)

        generated_sequence = self.model.generate(**model_inputs, **generate_kwargs)

        if input_ids is not None and generated_sequence.ndim == 2 and generated_sequence.shape[0] > input_ids.shape[0]:
            generated_sequence = generated_sequence.reshape(input_ids.shape[0], -1, generated_sequence.shape[-1])
        return {"generated_sequence": generated_sequence, "prompt_text": prompt_text, "input_ids": input_ids}

    def postprocess(
        self,
        model_outputs,
        return_type=ReturnType.FULL_TEXT,
        continue_final_message=None,
        skip_special_tokens=None,
        tools=None,
        **postprocess_kwargs,
    ):
        input_texts = model_outputs["prompt_text"]
        input_texts = [input_texts] if isinstance(input_texts, (str, Chat)) else input_texts
        generated_sequence = model_outputs["generated_sequence"]
        input_ids = model_outputs["input_ids"]
        if generated_sequence.ndim == 3:
            generated_sequence = generated_sequence.flatten(0, 1)
        candidates_per_input = len(generated_sequence) // len(input_texts)
        input_texts = [text for text in input_texts for _ in range(candidates_per_input)]
        if return_type == ReturnType.TENSORS:
            return [
                {
                    "input_text": input_text.messages if isinstance(input_text, Chat) else input_text,
                    "generated_token_ids": generated_sequence[i],
                }
                for i, input_text in enumerate(input_texts)
            ]

        # Decode inputs and outputs the same way to remove input text from generated text if present
        skip_special_tokens = skip_special_tokens if skip_special_tokens is not None else True
        if getattr(self.tokenizer, "response_template", None):
            skip_special_tokens = False
        generated_texts = self.processor.post_process_image_text_to_text(
            generated_sequence, skip_special_tokens=skip_special_tokens, **postprocess_kwargs
        )
        decoded_inputs = self.processor.post_process_image_text_to_text(
            input_ids, skip_special_tokens=skip_special_tokens, **postprocess_kwargs
        )

        # Force consistent behavior for including the input text in the output
        if return_type in {ReturnType.NEW_TEXT, ReturnType.FULL_TEXT}:
            # Remove the input text from the generated text if the generated text starts with the input text
            # (accounting for the possibility of a space between the input and generated text)
            new_generated_texts = []
            decoded_inputs = [text for text in decoded_inputs for _ in range(candidates_per_input)]
            for text_generated, decoded_input in zip(generated_texts, decoded_inputs):
                # There can be added characters before the input text, so we need to find the beginning of the input text in the generated text
                index_input_text = text_generated.find(decoded_input)
                # Limit the search to 2 residual characters, like spaces or new lines, to avoid removing a large part of the answer
                if 0 <= index_input_text <= 2:
                    # If the input text is found, we remove it
                    new_generated_texts.append(text_generated[index_input_text + len(decoded_input) :])
                else:
                    new_generated_texts.append(text_generated)
            generated_texts = new_generated_texts
        if return_type == ReturnType.FULL_TEXT:
            full_texts = []
            for prompt_text, generated_text, decoded_input in zip(input_texts, generated_texts, decoded_inputs):
                if isinstance(prompt_text, str):
                    generated_text = prompt_text + generated_text
                elif isinstance(prompt_text, Chat):
                    if continue_final_message is None:
                        # If the user passes a chat ending in an assistant message, we treat it as a prefill by
                        # default because very few models support multiple separate, consecutive assistant messages
                        continue_final_message = prompt_text.messages[-1]["role"] == "assistant"
                    if continue_final_message:
                        # With assistant prefill, concat onto the end of the last message
                        content = prompt_text.messages[-1]["content"]
                        if isinstance(content, str):
                            content += generated_text
                        else:
                            new_text = dict(content[-1].items())
                            new_text["text"] += generated_text
                            content = content[:-1] + [new_text]
                        generated_text = list(prompt_text.messages)[:-1] + [
                            {
                                "role": prompt_text.messages[-1]["role"],
                                "content": content,
                            }
                        ]
                    else:
                        # When we're not starting from a prefill, the output is a new assistant message
                        if getattr(self.tokenizer, "response_template", None) is not None:
                            # New-style templates need to see the prompt as `prefix`, because chat
                            # templates often pre-write part of the assistant message (e.g. an
                            # opening <think> tag), which affects parsing.
                            assistant_message = self.tokenizer.parse_response(
                                generated_text, prefix=decoded_input, tools=tools
                            )
                        else:
                            assistant_message = {"role": "assistant", "content": generated_text}
                        generated_text = list(prompt_text.messages) + [assistant_message]
                full_texts.append(generated_text)
            generated_texts = full_texts

        records = [
            {
                "input_text": input_text.messages if isinstance(input_text, Chat) else input_text,
                "generated_text": generated_text,
            }
            for input_text, generated_text in zip(input_texts, generated_texts)
        ]

        return records
