# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
"""Validate checkpoint-owned decision tokens without changing the vocabulary."""

from .protocol import DECISION_TOKEN


def decision_token_id(tokenizer, token=DECISION_TOKEN):
    encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
    marker = tokenizer.get_vocab().get(token)
    if marker is None or encoded != [marker] or marker == tokenizer.unk_token_id:
        raise ValueError(
            f"The checkpoint tokenizer must encode {token} as one trained token; "
            "use the tokenizer supplied with the aligned Jev checkpoint"
        )
    return marker
