"""Load gemma-3-4b-it in bf16 (as the HF runner does) and dump the language model's rotary buffers.

    python dump_rope.py <out.json>

For every buffer of model.language_model.rotary_emb: dtype, sha256, and whether its values equal the exact float32
`inv_freq` (recomputed here) or that value rounded to bfloat16.
"""

import hashlib
import json
import sys

import torch

from transformers import AutoModelForImageTextToText

torch.set_num_threads(16)
model = AutoModelForImageTextToText.from_pretrained("google/gemma-3-4b-it", dtype=torch.bfloat16)
rope = model.model.language_model.rotary_emb
res = {"torch": torch.__version__, "buffers": {}}
for layer_type in rope.layer_types:
    exact, _ = (rope.compute_default_rope_parameters if rope.rope_type[layer_type] == "default"
                else __import__("transformers").modeling_rope_utils.ROPE_INIT_FUNCTIONS[rope.rope_type[layer_type]])(
        rope.config, layer_type=layer_type)
    for name in (f"{layer_type}_inv_freq", f"{layer_type}_original_inv_freq"):
        b = getattr(rope, name)
        bf = b.detach().float()
        res["buffers"][name] = {
            "dtype": str(b.dtype),
            "sha": hashlib.sha256(b.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16],
            "equals_exact_fp32": bool(torch.equal(bf, exact.float())),
            "equals_bf16_rounded": bool(torch.equal(bf, exact.to(torch.bfloat16).float())),
            "max_abs_diff_vs_exact": float((bf - exact.float()).abs().max()),
            "n_differs_from_exact": int((bf != exact.float()).sum()),
            "numel": b.numel(),
        }
json.dump(res, open(sys.argv[1], "w"), indent=1)
print(json.dumps(res["buffers"]))
