"""pytest plugin (`-p g3dbg.pytest_plugin`): capture the transformers side and both final outputs.

Writes to $G3DBG_DIR/hf/:
- env.json: threads / CPUs of the pytest process
- inputs.json + inputs.pt: input_ids / attention_mask / pixel_values etc. of the first (prefill) forward
- image.json + image.pt: vision tower output and multi-modal projector output
- logits.jsonl: top-k logits at the last position of every forward (prefill + each decode step)
and $G3DBG_DIR/outputs.json: hf and vllm outputs as passed to the comparator (token ids, text, top-k logprobs).
"""

import json
import os

import torch

from g3dbg import MAX_STEPS, append_jsonl, env_info, out_dir, safe, tensor_info, topk_row


def _serialize_outputs(per_mm):
    res = []
    for outputs in per_mm:
        items = []
        for out in outputs:
            ids, text, logprobs = out[0], out[1], out[2] if len(out) > 2 else None
            lp = None
            if logprobs is not None:
                lp = []
                for step in logprobs:
                    if step is None:
                        lp.append(None)
                        continue
                    lp.append({str(k): float(getattr(v, "logprob", v)) for k, v in step.items()})
            items.append({"ids": list(map(int, ids)), "text": text, "logprobs": lp})
        res.append(items)
    return res


@safe
def _hook_hf_model(model):
    d = out_dir("hf")
    if d is None:
        return
    with open(os.path.join(d, "env.json"), "w") as fh:
        json.dump(env_info(), fh, indent=1)
    state = {"forward": 0}
    inner = getattr(model, "model", model)

    @safe
    def pre_forward(module, args, kwargs):
        if state["forward"] == 0:
            keep = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
            with open(os.path.join(d, "inputs.json"), "w") as fh:
                json.dump({k: tensor_info(v) for k, v in keep.items()}, fh, indent=1)
            torch.save({k: v.detach().cpu() for k, v in keep.items()}, os.path.join(d, "inputs.pt"))

    @safe
    def post_forward(module, args, kwargs, output):
        n = state["forward"]
        state["forward"] += 1
        logits = getattr(output, "logits", None)
        if logits is not None and n < MAX_STEPS:
            append_jsonl(os.path.join(d, "logits.jsonl"), {"call": n, "rows": [topk_row(logits[b, -1]) for b in range(logits.shape[0])]})

    model.register_forward_pre_hook(pre_forward, with_kwargs=True)
    model.register_forward_hook(post_forward, with_kwargs=True)

    image = {}

    def save_image():
        with open(os.path.join(d, "image.json"), "w") as fh:
            json.dump({k: tensor_info(v) for k, v in image.items()}, fh, indent=1)
        torch.save({"projector": image["projector"].detach().cpu()}, os.path.join(d, "image.pt"))

    @safe
    def vision_hook(m, a, o):
        if "vision_tower" not in image:
            t = getattr(o, "last_hidden_state", o)
            image["vision_tower"] = t[0] if isinstance(t, (tuple, list)) else t

    @safe
    def projector_hook(m, a, o):
        if "projector" not in image:
            image["projector"] = o
            save_image()

    if hasattr(inner, "vision_tower"):
        inner.vision_tower.register_forward_hook(vision_hook)
    if hasattr(inner, "multi_modal_projector"):
        inner.multi_modal_projector.register_forward_hook(projector_hook)


def pytest_configure(config):
    if not os.environ.get("G3DBG_DIR"):
        return
    from tests import conftest as vconftest
    from tests.models.multimodal.generation.vlm_utils import core

    orig_init = vconftest.HfRunner.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _hook_hf_model(self.model)

    vconftest.HfRunner.__init__ = __init__

    orig_process = core.process_runner_outputs

    def process_runner_outputs(*args, **kwargs):
        hf_out, vllm_out = orig_process(*args, **kwargs)
        _save_outputs(hf_out, vllm_out)
        return hf_out, vllm_out

    @safe
    def _save_outputs(hf_out, vllm_out):
        root = os.environ["G3DBG_DIR"]
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, "outputs.json"), "w") as fh:
            json.dump({"hf": _serialize_outputs(hf_out), "vllm": _serialize_outputs(vllm_out)}, fh)

    core.process_runner_outputs = process_runner_outputs
