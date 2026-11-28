"""Forward the PR #51202 MIC fixtures with the transformers found on PYTHONPATH, in float32 and bfloat16.

    python run_model.py <label> <out_dir>

For each fixture and dtype: loading info (missing / unexpected / mismatched keys), logits of a fixed input, and the outputs
of every module whose class name contains "Indexer" or "Compressor" (in call order). Saved to <out_dir>/<label>.pt.
"""

import json
import os
import sys
from pathlib import Path

import torch

import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

label, out_dir = sys.argv[1:]
FIXTURES = [
    ("huggingface-mic/DeepSeek-V4-Flash-0731-mic", "debcb348d850d526fa31d632133740289d46cc78"),
    ("huggingface-mic/Qwen3.8-Flash-Next-mic", "09f3e06350be7693fcffcc62496c3afc2040fc17"),
]


def first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (tuple, list)):
        for x in o:
            t = first_tensor(x)
            if t is not None:
                return t
    return None


expected = Path(os.environ["EXPECT_SRC"]).resolve()
assert expected in Path(transformers.__file__).resolve().parents, (transformers.__file__, expected)
result = {"transformers_file": transformers.__file__, "torch": torch.__version__, "threads": torch.get_num_threads()}
print(json.dumps(result))
for repo, rev in FIXTURES:
    config = AutoConfig.from_pretrained(repo, revision=rev)
    archs = config.architectures or []
    auto = AutoModelForImageTextToText if any("ConditionalGeneration" in a for a in archs) else AutoModelForCausalLM
    text_config = config.get_text_config()
    vocab = text_config.vocab_size
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(0)
        model, info = auto.from_pretrained(repo, revision=rev, dtype=dtype, output_loading_info=True)
        model.eval()
        info = {k: sorted(map(str, v)) for k, v in info.items() if v}
        captured = []

        def hook(module, args, output, name=None):
            t = first_tensor(output)
            if t is not None:
                captured.append((name, type(module).__name__, t.detach().cpu()))

        for name, module in model.named_modules():
            cls = type(module).__name__
            if ("Indexer" in cls or "Compressor" in cls) and "Scorer" not in cls:
                module.register_forward_hook(lambda m, a, o, name=name: hook(m, a, o, name))
        g = torch.Generator().manual_seed(1234)
        input_ids = torch.randint(10, vocab - 10, (2, 37), generator=g)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
        key = f"{repo.split('/')[1]}|{str(dtype).split('.')[-1]}"
        result[key] = {"arch": archs, "loading_info": info, "logits": out.logits.detach().float().cpu(),
                       "modules": [(n, c, t.float()) for n, c, t in captured]}
        print(f"{label} {key}: arch={archs} logits={tuple(out.logits.shape)} hooked={len(captured)} "
              f"loading_info={json.dumps(info)[:400]}")
        del model
torch.save(result, f"{out_dir}/{label}.pt")
