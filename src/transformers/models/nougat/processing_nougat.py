# Copyright 2023 The HuggingFace Inc. team.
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
"""
Processor class for Nougat.
"""

from ...processing_utils import ProcessingKwargs, ProcessorMixin
from ...utils import auto_docstring
from ...utils.deprecation import deprecate_attr


@auto_docstring
class NougatProcessor(ProcessorMixin):
    images_kwargs = {
        "data_format": "channels_first",
    }

    def __init__(self, image_processor, tokenizer):
        super().__init__(image_processor, tokenizer)

    @auto_docstring
    def __call__(self, images=None, text=None, **kwargs):
        r"""
        images (`Any`, *optional*):
            An optional list of image tensors or paths to be processed by the underlying image processor.
        text (`Any`, *optional*):
            An optional string containing the text input to be tokenized.
        """
        model_inputs = super().__call__(images=images, text=text, **kwargs)
        if text is not None and images is not None:
            model_inputs["labels"] = model_inputs.pop("input_ids")
            model_inputs.pop("attention_mask", None)
        return model_inputs

    def post_process_generation(self, *args, **kwargs):
        """
        This method forwards all its arguments to NougatTokenizer's [`~PreTrainedTokenizer.post_process_generation`].
        Please refer to the docstring of this method for more information.

        Returns:
            `Any`: The value returned by the underlying tokenizer's `post_process_generation` method.
        """
        return self.tokenizer.post_process_generation(*args, **kwargs)


__getattr__ = deprecate_attr(__name__, rename={"NougatProcessorKwargs": (ProcessingKwargs, "5.29.0")})

__all__ = ["NougatProcessor"]
