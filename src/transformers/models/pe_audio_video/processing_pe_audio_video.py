# Copyright 2025 the HuggingFace Inc. team. All rights reserved.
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
from ...processing_utils import ProcessorMixin


class PeAudioVideoProcessor(ProcessorMixin):
    """
    PeAudioVideoProcessor is a processor class for handling audio and video data.

    Args:
        feature_extractor (`object`, *optional*):
            An optional feature extractor object used to process the audio component of the input data.
        video_processor (`object`, *optional*):
            An optional video processor object used to handle the video component of the input data.
        tokenizer (`object`, *optional*):
            An optional tokenizer object used to process textual inputs associated with the media.
    """

    def __init__(self, feature_extractor=None, video_processor=None, tokenizer=None, **kwargs):
        super().__init__(feature_extractor, video_processor, tokenizer, **kwargs)


__all__ = ["PeAudioVideoProcessor"]
