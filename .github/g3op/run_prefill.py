"""One gemma-3-4b-it prefill (bf16, CPU) with a sha256 of every module's output, in call order.

    python run_prefill.py <out.json>

Inputs like vLLM's test_single_image_models[gemma3-test_case21] HF side: the "stop_sign" image, pan & scan, prompt
"<bos><start_of_turn>user\\n<start_of_image>What's the content in the center of the image?<end_of_turn>\\n<start_of_turn>model\\n".
"""

import hashlib
import json
import sys
import urllib.request
from io import BytesIO

import torch
from PIL import Image

from transformers import AutoModelForImageTextToText, AutoProcessor

out_path = sys.argv[1]
torch.set_num_threads(16)
MODEL = "google/gemma-3-4b-it"
URL = "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/stop_sign.jpg"
PROMPT = "<bos><start_of_turn>user\n<start_of_image>What's the content in the center of the image?<end_of_turn>\n<start_of_turn>model\n"

image = Image.open(BytesIO(urllib.request.urlopen(URL, timeout=60).read())).convert("RGB")
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
inputs = processor(text=PROMPT, images=image, do_pan_and_scan=True, return_tensors="pt")


def sha(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


records = []


def hook(name):
    def fn(module, args, output):
        t = output[0] if isinstance(output, (tuple, list)) else getattr(output, "last_hidden_state", output)
        if isinstance(t, torch.Tensor) and t.is_floating_point():
            records.append({"module": name, "cls": type(module).__name__, "shape": list(t.shape), "sha": sha(t),
                            "absmax": float(t.detach().float().abs().max())})
    return fn


for name, module in model.named_modules():
    if name:
        module.register_forward_hook(hook(name))

with torch.no_grad():
    logits = model(**inputs).logits
top = torch.topk(logits[0, -1].float(), 5)
result = {
    "env": {"torch": torch.__version__, "threads": torch.get_num_threads(), "attn": model.config._attn_implementation,
            "input_ids_sha": sha(inputs["input_ids"]), "pixel_values_sha": sha(inputs["pixel_values"]),
            "pixel_values_shape": list(inputs["pixel_values"].shape), "seq_len": int(inputs["input_ids"].shape[1])},
    "top5": {"ids": top.indices.tolist(), "vals": [float(v) for v in top.values]},
    "records": records,
}
json.dump(result, open(out_path, "w"))
print(json.dumps(result["env"]), "top5", result["top5"], "modules", len(records))
