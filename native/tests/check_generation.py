"""Compare the native CLI with local HF tokenizers and FP32 greedy decoding."""
import argparse
import json
import subprocess
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration


def check(path, prompt, count, binary):
    native = json.loads(subprocess.check_output(
        [binary, "generate", path, prompt, "--max-new-tokens", str(count), "--json"], text=True))
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = tok.encode(prompt, return_tensors="pt")
    assert ids[0].tolist() == native["prompt_ids"], (ids, native)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    model_cls = Qwen3_5ForConditionalGeneration if cfg.model_type == "qwen3_5" else AutoModelForCausalLM
    model = model_cls.from_pretrained(path, dtype=torch.float32, attn_implementation="eager",
                                      local_files_only=True).eval()
    with torch.inference_mode():
        output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=count,
                                do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
    generated = output[0, ids.shape[1]:].tolist()
    assert generated == native["generated_ids"], (generated, native)
    full = tok.decode(output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    prefix = tok.decode(ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert full == prefix + native["text"], (full, prefix, native)
    print(path, native, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--count", default=5, type=int)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "build/lightformer")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for model_path in args.models:
        check(model_path, args.prompt, args.count, args.binary)
