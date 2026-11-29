"""gemma-3-4b-it prefill (bf16, CPU, 16 threads) with as much tracing as possible, to find which op is not reproducible.

    python trace.py <sdpa|eager> <out_dir>

Records (fingerprints = sha256 + a few float64 statistics):
- every module call: fingerprints of its tensor inputs (args + kwargs) and outputs, in call order;
- apply_rotary_pos_emb (layers 0-33): fingerprints of q, k, cos, sin and of the rotated q, k;
- the attention function (sdpa_attention_forward / eager_attention_forward): fingerprints of q, k, v, mask, output;
- every torch.nn.functional.scaled_dot_product_attention call: fingerprints of all tensor args, the non-tensor args, output;
Full tensors (bfloat16 as computed) for layer 0 of: rotary inputs/outputs, attention function inputs/output, and the
exact SDPA args (for the standalone reproducer, sdpa_repro.py); plus the last-position logits. Environment in env.json.
"""

import hashlib
import json
import os
import sys
import urllib.request
from io import BytesIO

import torch
from PIL import Image

import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.integrations import sdpa_attention
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma3 import modeling_gemma3

attn_impl, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
torch.set_num_threads(16)
MODEL = "google/gemma-3-4b-it"
URL = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/stop_sign.jpg"
PROMPT = "<bos><start_of_turn>user\n<start_of_image>What's the content in the center of the image?<end_of_turn>\n<start_of_turn>model\n"
FULL_LAYERS = (0,)


def fp(t):
    t = t.detach()
    raw = t.contiguous().view(torch.uint8) if t.dtype != torch.bool else t.contiguous().to(torch.uint8)
    f = t.double() if t.is_floating_point() else t.long().double()
    return {"shape": list(t.shape), "dtype": str(t.dtype).split(".")[-1],
            "sha": hashlib.sha256(raw.numpy().tobytes()).hexdigest()[:16],
            "sum": float(f.sum()), "absmax": float(f.abs().max()) if t.numel() else None}


def tensors_of(obj, prefix=""):
    out = {}
    if isinstance(obj, torch.Tensor):
        out[prefix or "t"] = obj
    elif isinstance(obj, (tuple, list)):
        for i, x in enumerate(obj):
            out.update(tensors_of(x, f"{prefix}[{i}]"))
    elif isinstance(obj, dict):
        for k, x in obj.items():
            out.update(tensors_of(x, f"{prefix}.{k}"))
    elif hasattr(obj, "to_tuple"):
        out.update(tensors_of(obj.to_tuple(), prefix))
    return out


env = {"torch": torch.__version__, "transformers": transformers.__version__, "threads": torch.get_num_threads(),
       "interop_threads": torch.get_num_interop_threads(), "nproc": os.cpu_count(),
       "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
       "cpu_capability": torch.backends.cpu.get_cpu_capability(), "mkldnn": torch.backends.mkldnn.is_available(),
       "attn_impl": attn_impl, "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
       "env": {k: v for k, v in os.environ.items() if k.startswith(("OMP", "MKL", "KMP", "DNNL", "ONEDNN", "ATEN"))},
       "parallel_info": torch.__config__.parallel_info(), "config": torch.__config__.show()}
json.dump(env, open(f"{out_dir}/env.json", "w"), indent=1)

image = Image.open(BytesIO(urllib.request.urlopen(URL, timeout=60).read())).convert("RGB")
processor = AutoProcessor.from_pretrained(MODEL)
# "eager" = eager attention in the language model only (the vision tower keeps sdpa: identical across processes, and
# eager over 4096-token crops is very slow on CPU)
attn_arg = {"text_config": "eager", "vision_config": "sdpa"} if attn_impl == "eager" else attn_impl
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=attn_arg).eval()
env["attn_implementations"] = {k: getattr(getattr(model.config, k), "_attn_implementation", None) for k in ("text_config", "vision_config")}
json.dump(env, open(f"{out_dir}/env.json", "w"), indent=1)
inputs = processor(text=PROMPT, images=image, do_pan_and_scan=True, return_tensors="pt")

records = []  # ordered: module calls and function calls
full = {}  # full tensors (layers 0-1 + logits)
state = {"layer": None, "sdpa_calls": 0, "rope_calls": 0, "attn_calls": 0}


def module_hook(name):
    def pre(module, args, kwargs):
        if name.startswith("model.language_model.layers."):
            state["layer"] = int(name.split(".")[3])

    def post(module, args, kwargs, output):
        rec = {"kind": "module", "name": name, "cls": type(module).__name__,
               "inputs": {k: fp(v) for k, v in tensors_of((args, kwargs), "in").items()},
               "outputs": {k: fp(v) for k, v in tensors_of(output, "out").items()}}
        if type(module).__name__ == "Gemma3RotaryEmbedding":
            rec["layer_type"] = args[2] if len(args) > 2 else kwargs.get("layer_type")
        records.append(rec)
    return pre, post


for name, module in model.named_modules():
    if name:
        pre, post = module_hook(name)
        module.register_forward_pre_hook(pre, with_kwargs=True)
        module.register_forward_hook(post, with_kwargs=True)

orig_rope = modeling_gemma3.apply_rotary_pos_emb


def apply_rotary_pos_emb(q, k, cos, sin, *args, **kwargs):
    q2, k2 = orig_rope(q, k, cos, sin, *args, **kwargs)
    layer = state["layer"]
    tens = {"q": q, "k": k, "cos": cos, "sin": sin, "q_rot": q2, "k_rot": k2}
    records.append({"kind": "rope", "layer": layer, "call": state["rope_calls"], **{k_: fp(v) for k_, v in tens.items()}})
    if layer in FULL_LAYERS:
        full[f"rope_L{layer}"] = {k_: v.detach().clone() for k_, v in tens.items()}
    state["rope_calls"] += 1
    return q2, k2


modeling_gemma3.apply_rotary_pos_emb = apply_rotary_pos_emb


def wrap_attention(fn, label):
    def wrapper(module, query, key, value, attention_mask, *args, **kwargs):
        out = fn(module, query, key, value, attention_mask, *args, **kwargs)
        layer = state["layer"]
        o = out[0] if isinstance(out, tuple) else out
        tens = {"q": query, "k": key, "v": value, "out": o}
        if isinstance(attention_mask, torch.Tensor):
            tens["mask"] = attention_mask
        rec = {"kind": f"attn_fn:{label}", "layer": layer, "call": state["attn_calls"],
               "kwargs": {k_: (v if isinstance(v, (int, float, bool, str, type(None))) else str(type(v))) for k_, v in kwargs.items()},
               **{k_: fp(v) for k_, v in tens.items()}}
        records.append(rec)
        if layer in FULL_LAYERS:
            full[f"attn_L{layer}"] = {k_: v.detach().clone() for k_, v in tens.items()}
        state["attn_calls"] += 1
        return out
    return wrapper


modeling_gemma3.eager_attention_forward = wrap_attention(modeling_gemma3.eager_attention_forward, "eager")
ALL_ATTENTION_FUNCTIONS["sdpa"] = wrap_attention(ALL_ATTENTION_FUNCTIONS["sdpa"], "sdpa")

orig_sdpa = torch.nn.functional.scaled_dot_product_attention


def sdpa(*args, **kwargs):
    out = orig_sdpa(*args, **kwargs)
    layer = state["layer"]
    names = ["query", "key", "value"]
    tens = {names[i] if i < 3 else f"arg{i}": a for i, a in enumerate(args) if isinstance(a, torch.Tensor)}
    tens.update({k_: v for k_, v in kwargs.items() if isinstance(v, torch.Tensor)})
    other = {k_: v for k_, v in kwargs.items() if not isinstance(v, torch.Tensor)}
    records.append({"kind": "torch_sdpa", "layer": layer, "call": state["sdpa_calls"], "other": {k_: str(v) for k_, v in other.items()},
                    **{k_: fp(v) for k_, v in tens.items()}, "out": fp(out)})
    if layer in FULL_LAYERS:
        full[f"sdpa_L{layer}"] = {"tensors": {k_: v.detach().clone() for k_, v in tens.items()}, "other": other,
                                  "n_args": len(args), "out": out.detach().clone()}
    state["sdpa_calls"] += 1
    return out


torch.nn.functional.scaled_dot_product_attention = sdpa
sdpa_attention.torch.nn.functional.scaled_dot_product_attention = sdpa  # same object, kept explicit

with torch.no_grad():
    logits = model(**inputs).logits
full["logits_last"] = logits[0, -1].detach().clone()
full["input_ids"] = inputs["input_ids"]
json.dump(records, open(f"{out_dir}/records.json", "w"))
torch.save(full, f"{out_dir}/full.pt")
top = torch.topk(logits[0, -1].float(), 2)
print(json.dumps({"attn": attn_impl, "records": len(records), "top2": [round(float(v), 4) for v in top.values],
                  "rope_calls": state["rope_calls"], "attn_calls": state["attn_calls"], "sdpa_calls": state["sdpa_calls"]}))
