# pytest plugin: record what `ProphetNetModelTest::test_encoder_decoder_model_generate` computes, without changing it.
#
# The test builds a random `ProphetNetForCausalLM` + random `input_ids` (unseeded), then runs beam-sample generation
# (`num_beams=2, do_sample=True`) twice after `torch.manual_seed(0)`: without cache and with cache, and requires the
# same sequences. Beam sampling calls `torch.multinomial(softmax(scores), num_samples=k)` (no replacement), which on CPU
# is `topk(p / q)` with `q ~ Exp(1)` drawn from the global generator. Both paths draw the same `q`, so they can only
# diverge if `p` differs between the paths by more than the gap between the k-th and (k+1)-th key `p / q`.
#
# Per test run, one JSON line in $PN_STATS_DIR/<pid>.jsonl:
#   - weights_seed / input_seed: replay any run with PN_FORCE_SEEDS="<weights_seed>,<input_seed>"
#   - steps (per path, per generation step): logits / probs max |diff| between the paths, logits bitwise equal,
#     the selected indices of both paths, key gap (k-th vs (k+1)-th key, smaller of the two paths), key delta
#     (max |key_cache - key_nocache| over the top k+1 keys), ratio = delta / gap (> 1 can flip the selection),
#     top_keys / top_idx / top_logp (per path): the k+1 largest keys, their flat indices and log-probs,
#     impl_match = our recomputed `topk(p / q)` equals what `torch.multinomial` returned (validates the margin model)
#   - first_div_step: first step where the selected indices differ (None if never)
# Full capture ($PN_STATS_DIR/dumps/*.pt): for a failing run (and the top near-miss runs, at most PN_MAX_NEAR_DUMPS per
# process), the run is replayed in the same process with forward hooks on every submodule, and everything is saved:
# seeds, input_ids, per-path logits / probs / multinomial outputs / q noise, sequences, all submodule outputs, the
# model's state_dict. `replay_failed` tells whether the replay failed again.
import json
import os

import pytest
import torch


STATS_DIR = os.environ.get("PN_STATS_DIR", "pn_stats")
DUMP_DIR = os.path.join(STATS_DIR, "dumps")
# near misses: full capture for runs with max ratio >= PN_NEAR_RATIO, at most PN_MAX_NEAR_DUMPS per process (~0.8 MB each)
MAX_NEAR_DUMPS = int(os.environ.get("PN_MAX_NEAR_DUMPS", "2"))
NEAR_RATIO = float(os.environ.get("PN_NEAR_RATIO", "0.5"))
# PN_REPLAY_ALL=1: replay + full capture for every run (local check of the capture code only)
REPLAY_ALL = os.environ.get("PN_REPLAY_ALL") == "1"
os.makedirs(DUMP_DIR, exist_ok=True)

_rec = {}
_st = {"phase": None, "full": False}
_near = {"count": 0}


def _reset(full=False):
    _rec.clear()
    _st.update(
        phase=None,
        full=full,
        logits={"nocache": [], "cache": []},
        probs={"nocache": [], "cache": []},
        picked={"nocache": [], "cache": []},
        noise={"nocache": [], "cache": []},
        seqs={},
        input_ids=None,
        modules={"nocache": {}, "cache": {}},
        hooks=[],
        state_dict=None,
    )


def _install():
    from transformers.generation.utils import GenerationMixin
    from transformers.models.prophetnet import modeling_prophetnet as m

    orig_generate = GenerationMixin.generate
    orig_forward = m.ProphetNetForCausalLM.forward
    orig_multinomial = torch.multinomial

    def generate(self, *args, **kwargs):
        phase = "nocache" if kwargs.get("use_cache", True) is False else "cache"
        _st["phase"] = phase
        if args:
            _st["input_ids"] = args[0].detach().cpu().clone()
        if _st["full"]:
            if _st["state_dict"] is None:
                _st["state_dict"] = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
            calls = _st["modules"][phase]

            def make_hook(name):
                def hook(module, inputs, output):
                    out = output[0] if isinstance(output, (tuple, list)) else output
                    if hasattr(out, "logits"):
                        out = out.logits
                    elif hasattr(out, "last_hidden_state"):
                        out = out.last_hidden_state
                    if isinstance(out, torch.Tensor):
                        calls.setdefault(name, []).append(out.detach().cpu().clone())

                return hook

            for name, module in self.named_modules():
                _st["hooks"].append(module.register_forward_hook(make_hook(name or "<root>")))
        try:
            out = orig_generate(self, *args, **kwargs)
            seqs = out.sequences if hasattr(out, "sequences") else out
            _st["seqs"][phase] = seqs.detach().cpu().clone()
            return out
        finally:
            for h in _st["hooks"]:
                h.remove()
            _st["hooks"] = []
            _st["phase"] = None

    def forward(self, *args, **kwargs):
        out = orig_forward(self, *args, **kwargs)
        if _st["phase"] is not None:
            _st["logits"][_st["phase"]].append(out.logits[:, -1, :].detach().cpu().float().clone())
        return out

    def multinomial(input, num_samples, replacement=False, *args, **kwargs):
        phase = _st["phase"]
        if phase is None or replacement or input.device.type != "cpu" or args or kwargs:
            return orig_multinomial(input, num_samples, replacement, *args, **kwargs)
        state = torch.get_rng_state()
        res = orig_multinomial(input, num_samples, replacement)
        after = torch.get_rng_state()
        # Regenerate the Exp(1) noise the CPU kernel drew (`q.exponential_()` on the global generator)
        torch.set_rng_state(state)
        q = torch.empty_like(input).exponential_(1)
        torch.set_rng_state(after)
        _st["probs"][phase].append(input.detach().cpu().clone())
        _st["picked"][phase].append(res.detach().cpu().clone())
        _st["noise"][phase].append(q.cpu().clone())
        return res

    GenerationMixin.generate = generate
    m.ProphetNetForCausalLM.forward = forward
    torch.multinomial = multinomial


def _analyze():
    steps = []
    first_div = None
    n = min(len(_st["probs"]["nocache"]), len(_st["probs"]["cache"]))
    for i in range(n):
        p0, p1 = _st["probs"]["nocache"][i], _st["probs"]["cache"][i]
        q0, q1 = _st["noise"]["nocache"][i], _st["noise"]["cache"][i]
        s0, s1 = _st["picked"]["nocache"][i], _st["picked"]["cache"][i]
        k = s0.shape[-1]
        # Same dtype / op as the kernel (`at::div_out(q, self, q)` then `topk`), then compare in float64
        key0, key1 = (p0 / q0).double(), (p1 / q1).double()
        top0 = key0.topk(k + 1, dim=-1)
        top1 = key1.topk(k + 1, dim=-1)
        p0, p1 = p0.double(), p1.double()
        gap = torch.minimum(top0.values[:, k - 1] - top0.values[:, k], top1.values[:, k - 1] - top1.values[:, k])
        cand = torch.cat([top0.indices, top1.indices], dim=-1)
        delta = (key0.gather(-1, cand) - key1.gather(-1, cand)).abs().max(dim=-1).values
        same = bool(torch.equal(s0, s1))
        if not same and first_div is None:
            first_div = i
        step = {
            "step": i,
            "probs_maxdiff": (p0 - p1).abs().max().item(),
            "noise_equal": bool(torch.equal(q0, q1)),
            "picked_nocache": s0.tolist(),
            "picked_cache": s1.tolist(),
            "same": same,
            "key_gap": gap.min().item(),
            "key_delta": delta.max().item(),
            "ratio": (delta / gap.clamp_min(1e-300)).max().item(),
            # top k+1 keys of each path: values, flat indices (beam * vocab + token) and accumulated log-probs
            "top_keys_nocache": top0.values[0].tolist(),
            "top_idx_nocache": top0.indices[0].tolist(),
            "top_logp_nocache": p0.log()[0].gather(-1, top0.indices[0]).tolist(),
            "top_keys_cache": top1.values[0].tolist(),
            "top_idx_cache": top1.indices[0].tolist(),
            "top_logp_cache": p1.log()[0].gather(-1, top1.indices[0]).tolist(),
            "impl_match": bool(
                torch.equal(top0.indices[:, :k].sort(-1).values, s0.sort(-1).values)
                and torch.equal(top1.indices[:, :k].sort(-1).values, s1.sort(-1).values)
            ),
        }
        steps.append(step)
    logits_steps = []
    for i in range(min(len(_st["logits"]["nocache"]), len(_st["logits"]["cache"]))):
        a, b = _st["logits"]["nocache"][i], _st["logits"]["cache"][i]
        if a.shape == b.shape:
            d = (a - b).abs()
            logits_steps.append({"call": i, "maxdiff": d.max().item(), "bitwise_equal": bool(torch.equal(a, b))})
        else:
            logits_steps.append({"call": i, "shape_nocache": list(a.shape), "shape_cache": list(b.shape)})
    return {
        "steps": steps,
        "logits": logits_steps,
        "first_div_step": first_div,
        "max_ratio": max((s["ratio"] for s in steps), default=0.0),
        "seqs_equal": bool(
            "nocache" in _st["seqs"]
            and "cache" in _st["seqs"]
            and _st["seqs"]["nocache"].shape == _st["seqs"]["cache"].shape
            and torch.equal(_st["seqs"]["nocache"], _st["seqs"]["cache"])
        ),
    }


def _dump(tag):
    path = os.path.join(DUMP_DIR, f"{tag}_w{_rec['weights_seed']}_i{_rec['input_seed']}_{os.getpid()}.pt")
    torch.save(
        {
            "weights_seed": _rec["weights_seed"],
            "input_seed": _rec["input_seed"],
            "input_ids": _st["input_ids"],
            "logits": _st["logits"],
            "probs": _st["probs"],
            "picked": _st["picked"],
            "noise": _st["noise"],
            "seqs": _st["seqs"],
            "modules": _st["modules"],
            "state_dict": _st["state_dict"],
            "torch_version": str(torch.__version__),
            "torch_config": torch.__config__.show(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        },
        path,
    )
    return path


def _seed(weights_seed, input_seed):
    import tests.test_modeling_common as tcm

    tcm.global_rng.seed(input_seed)
    torch.manual_seed(weights_seed)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _reset()
    forced = os.environ.get("PN_FORCE_SEEDS")  # "<weights_seed>,<input_seed>": replay one recorded run
    if forced:
        _rec["weights_seed"], _rec["input_seed"] = (int(x) for x in forced.split(","))
    else:
        _rec["weights_seed"] = int.from_bytes(os.urandom(4), "little")
        _rec["input_seed"] = int.from_bytes(os.urandom(4), "little")
    _seed(_rec["weights_seed"], _rec["input_seed"])


def pytest_collection_finish(session):
    _reset()
    _install()


def _replay_full(item):
    """Run the test body again with the same seeds and full module capture; return whether it failed again."""
    seeds = dict(_rec)
    _reset(full=True)
    _rec.update(seeds)
    _seed(_rec["weights_seed"], _rec["input_seed"])
    # Call the unittest method directly (pytest's `item.runtest()` records unittest failures instead of raising)
    testcase = item.parent.obj(item.name)
    testcase.setUp()
    try:
        getattr(testcase, item.name)()
        failed = False
    except Exception:
        failed = True
    finally:
        testcase.tearDown()
    return failed


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.when != "call":
        return
    lines = str(rep.longrepr).splitlines() if rep.failed else []
    msg = next((ln for ln in lines if "Error" in ln), "")[:300]
    rec = dict(_rec, outcome=rep.outcome, msg=msg)
    try:
        rec.update(_analyze())
        if rep.failed:
            rec["seqs"] = {k: v.tolist() for k, v in _st["seqs"].items()}
    except Exception as e:  # never break the run because of the instrumentation
        rec["analyze_error"] = repr(e)[:300]
    near = rec.get("max_ratio", 0.0) >= NEAR_RATIO and _near["count"] < MAX_NEAR_DUMPS
    if rep.failed or near or REPLAY_ALL:
        try:
            tag = "fail" if rep.failed else ("near" if near else "all")
            if near and not rep.failed:
                _near["count"] += 1
            rec["replay_failed"] = _replay_full(item)
            rec["replay_analysis"] = _analyze()
            rec["dump"] = _dump(tag)
        except Exception as e:
            rec["dump_error"] = repr(e)[:300]
    with open(os.path.join(STATS_DIR, f"{os.getpid()}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
