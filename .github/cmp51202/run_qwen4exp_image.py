"""Qwen4Exp MIC fixture with the contract's image inputs (integrations/transformers/usage.md), main vs PR #51202.

    EXPECT_SRC=<tree>/src python run_qwen4exp_image.py <label> <out_dir>

For float32 and bfloat16, saves:
- A: eval-mode logits of the padded batch (the contract's inputs), before any training
- B: eval-mode logits of each sample alone (no padding)
- C: the contract's sequence: generate (32 tokens), one SGD training step, then `image_logits` / `position_norms` / loss
plus the padding side and the attention mask.
"""

import os
import sys
from pathlib import Path

import torch

import transformers
from transformers import AutoProcessor, Qwen4ExpForConditionalGeneration, set_seed

label, out_dir = sys.argv[1:]
assert Path(os.environ["EXPECT_SRC"]).resolve() in Path(transformers.__file__).resolve().parents, transformers.__file__
REPO, REV = "huggingface-mic/Qwen3.8-Flash-Next-mic", "09f3e06350be7693fcffcc62496c3afc2040fc17"
result = {"transformers_file": transformers.__file__, "torch": torch.__version__, "threads": torch.get_num_threads()}

for dtype in (torch.float32, torch.bfloat16):
    set_seed(0)
    processor = AutoProcessor.from_pretrained(REPO, revision=REV)
    model = Qwen4ExpForConditionalGeneration.from_pretrained(REPO, revision=REV, dtype=dtype)
    images = [torch.rand(3, 224, 224), torch.rand(3, 224, 224)]
    messages = [
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image in one sentence."}]}],
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What objects are visible?"}]}],
    ]
    texts = [processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages]
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True).to("cpu", dtype=model.dtype)
    rec = {"padding_side": getattr(processor.tokenizer, "padding_side", None),
           "attention_mask": inputs["attention_mask"].tolist()}

    model.eval()
    with torch.no_grad():
        rec["A_padded_logits"] = model(**inputs).logits.float()
        singles = []
        for i in range(2):
            one = processor(text=[texts[i]], images=[images[i]], return_tensors="pt").to("cpu", dtype=model.dtype)
            singles.append(model(**one).logits.float())
        rec["B_single_logits"] = singles
        generated_ids = model.generate(**inputs, max_new_tokens=32)
    rec["C_generated_ids"] = generated_ids.tolist()

    labels = inputs["input_ids"].clone()
    labels[inputs["attention_mask"] == 0] = -100
    model.train()
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    loss = model(**inputs, labels=labels).loss
    loss.backward()
    optimizer.step()
    logits = model(**inputs).logits
    rec["C_loss"] = loss.item()
    rec["C_image_logits"] = logits[:, -1, torch.linspace(0, logits.shape[-1] - 1, 16).long()].float()
    rec["C_position_norms"] = logits[:, torch.linspace(0, logits.shape[1] - 1, min(logits.shape[1], 32)).long()].float().norm(dim=-1)
    key = str(dtype).split(".")[-1]
    result[key] = rec
    print(f"{label} {key}: padding_side={rec['padding_side']} mask_rows={[sum(r) for r in rec['attention_mask']]} "
          f"loss={rec['C_loss']:.6f}")
    del model
torch.save(result, f"{out_dir}/qwen4exp_{label}.pt")
