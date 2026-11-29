import unittest

from transformers.utils.type_validators import video_metadata_validator


class VideoMetadataValidatorTester(unittest.TestCase):
    def test_empty_sequences_are_valid(self):
        video_metadata_validator([])
        video_metadata_validator(())
        video_metadata_validator([[]])
