"""vLLM general plugin: wraps Gemma3ForConditionalGeneration in vLLM's own processes (engine core / worker).

Writes to $G3DBG_DIR/vllm_<pid>/:
- env.json: threads / CPUs of the process
- image.jsonl + image_<n>.pt: pixel_values, vision tower features, image embeddings of each image batch
- logits.jsonl: top-k logits of every row of every compute_logits call (prefill last position + each decode step)
"""

import json
import os

import torch

from g3dbg import MAX_STEPS, append_jsonl, env_info, out_dir, safe, tensor_info, topk_row

_state = {"logits_calls": 0, "image_calls": 0, "env_written": False}


def _dir():
    return out_dir(f"vllm_{os.getpid()}")


def _write_env(d):
    if not _state["env_written"]:
        with open(os.path.join(d, "env.json"), "w") as fh:
            json.dump(env_info(), fh, indent=1)
        _state["env_written"] = True


def register():
    if not os.environ.get("G3DBG_DIR"):
        return
    try:
        from vllm.model_executor.models import gemma3_mm
    except Exception:
        return
    cls = gemma3_mm.Gemma3ForConditionalGeneration
    if getattr(cls, "_g3dbg_patched", False):
        return
    cls._g3dbg_patched = True

    orig_process = cls._process_image_input
    orig_logits = cls.compute_logits

    def _process_image_input(self, image_input):
        d = _dir()
        captured = {}
        # the vision tower output of the real call (no recomputation)
        handle = self.vision_tower.register_forward_hook(lambda m, a, o: captured.setdefault("features", o))
        try:
            out = orig_process(self, image_input)
        finally:
            handle.remove()
        if d:
            _save_image(d, image_input, captured, out)
        return out

    @safe
    def _save_image(d, image_input, captured, out):
            _write_env(d)
            n = _state["image_calls"]
            _state["image_calls"] += 1
            pixel_values = image_input["pixel_values"]
            features = captured["features"]
            features = features[0] if isinstance(features, (tuple, list)) else features
            rec = {
                "call": n,
                "pixel_values": tensor_info(pixel_values),
                "num_patches": image_input["num_patches"].tolist(),
                "vision_features": tensor_info(features),
                "image_embeds": [tensor_info(e) for e in out],
            }
            append_jsonl(os.path.join(d, "image.jsonl"), rec)
            torch.save(
                {"pixel_values": pixel_values.detach().cpu(), "image_embeds": [e.detach().cpu() for e in out]},
                os.path.join(d, f"image_{n}.pt"),
            )

    def compute_logits(self, hidden_states):
        logits = orig_logits(self, hidden_states)
        d = _dir()
        if d and logits is not None and _state["logits_calls"] < MAX_STEPS:
            _save_logits(d, logits, hidden_states)
        return logits

    @safe
    def _save_logits(d, logits, hidden_states):
            _write_env(d)
            n = _state["logits_calls"]
            _state["logits_calls"] += 1
            append_jsonl(
                os.path.join(d, "logits.jsonl"),
                {"call": n, "rows": [topk_row(r) for r in logits], "hidden_last": tensor_info(hidden_states[-1])},
            )

    cls._process_image_input = _process_image_input
    cls.compute_logits = compute_logits
