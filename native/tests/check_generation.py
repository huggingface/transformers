"""Compare native tokenization and FP32 greedy decoding with pinned local HF weights."""

import argparse
import json
import subprocess
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForConditionalGeneration


@torch.inference_mode()
def references(path, prompts, count, device="cpu"):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cls = Qwen3_5ForConditionalGeneration if cfg.model_type == "qwen3_5" else AutoModelForCausalLM
    placement = {"device_map": device} if device != "cpu" else {}
    model, info = cls.from_pretrained(
        path, dtype=torch.float32, attn_implementation="eager", local_files_only=True,
        output_loading_info=True, **placement,
    )
    for key in ("missing_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"{path}: {key}: {info[key]}")
    model.eval()
    results = []
    for prompt in prompts:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=count,
                                do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        decode = dict(skip_special_tokens=True, clean_up_tokenization_spaces=False)
        prefix = tokenizer.decode(ids[0], **decode)
        full = tokenizer.decode(output[0], **decode)
        if not full.startswith(prefix):
            raise ValueError(f"{path}: decoded output does not preserve the prompt: {prefix!r}, {full!r}")
        results.append(dict(prompt_ids=ids[0].tolist(), generated_ids=output[0, ids.shape[1]:].tolist(),
                            text=full[len(prefix):]))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--prompt", action="append", help="Repeat to test several prompts with the same weights.")
    parser.add_argument("--reference-device", choices=("cpu", "cuda"), default="cpu",
                        help="Device for the FP32 Transformers reference (CUDA placement requires accelerate).")
    parser.add_argument("--count", default=5, type=int)
    parser.add_argument("--binary", type=Path, action="append", help="Repeat to compare several native backends.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    prompts = args.prompt or ["Once upon a time"]
    binaries = args.binary or [Path(__file__).resolve().parents[1] / "build/lightformer"]
    for path in args.models:
        expected = references(path, prompts, args.count, args.reference_device)
        if args.reference_device == "cuda":
            torch.cuda.empty_cache()
        for binary in binaries:
            for prompt, result in zip(prompts, expected):
                native = json.loads(subprocess.check_output(
                    [binary, "generate", path, prompt, "--max-new-tokens", str(args.count), "--json"], text=True))
                if result != native:
                    raise AssertionError((path, binary, prompt, result, native))
                print(path, binary.name, native, flush=True)
