# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
"""Public model identifiers and checkpoint architecture aliases."""

JEV = "qwen-audio-3.1-jev"
JEV_TINY = "qwen-audio-3.1-jev-tiny"
VARIANTS = (JEV, JEV_TINY)
_ALIASES = {JEV: JEV, JEV_TINY: JEV_TINY, "base": JEV, "tiny": JEV_TINY}


def normalize_variant(value):
    if not isinstance(value, str) or value not in _ALIASES:
        raise ValueError(f"Unsupported Jev variant: {value!r}; choose {JEV!r} or {JEV_TINY!r}")
    return _ALIASES[value]
