"""Compare run_qwen4exp_image.py outputs, main vs PR #51202.  python compare_qwen4exp.py <out_dir>"""

import sys

import torch

d = sys.argv[1]
a = torch.load(f"{d}/qwen4exp_main.pt", weights_only=False)
b = torch.load(f"{d}/qwen4exp_pr.pt", weights_only=False)
print("main:", a["transformers_file"], "| pr:", b["transformers_file"], "| torch", a["torch"], "threads", a["threads"])


def mx(x, y):
    return (x - y).abs().max().item()


for key in ("float32", "bfloat16"):
    x, y = a[key], b[key]
    print(f"\n===== {key} | padding side {x['padding_side']} | valid tokens per row {[sum(r) for r in x['attention_mask']]}")
    print(f"  A eval, padded batch:   max |main - pr| = {mx(x['A_padded_logits'], y['A_padded_logits']):.6g} "
          f"(scale {x['A_padded_logits'].abs().max().item():.4g})")
    for i in range(2):
        print(f"  B eval, sample {i} alone: max |main - pr| = {mx(x['B_single_logits'][i], y['B_single_logits'][i]):.6g}")
    same_gen = x["C_generated_ids"] == y["C_generated_ids"]
    print(f"  C generate: identical tokens = {same_gen}")
    print(f"  C loss: main {x['C_loss']:.6f} pr {y['C_loss']:.6f} | diff {abs(x['C_loss'] - y['C_loss']):.3g}")
    print(f"  C image_logits: max |main - pr| = {mx(x['C_image_logits'], y['C_image_logits']):.6g}")
    print(f"  C position_norms: max |main - pr| = {mx(x['C_position_norms'], y['C_position_norms']):.6g}")
