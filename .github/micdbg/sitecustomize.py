"""Debug capture of every `torch.topk` call (PR #51202 indexer ties), active only when MICDBG_DIR is set.

Writes to $MICDBG_DIR/<pid>/:
- topk.jsonl: one record per call: caller (file:line), shape, dtype, k, dim, largest, exact fingerprint (sha256) of the
  input and of the selected indices, and tie statistics at the selection boundary (k-th vs (k+1)-th value):
  rows with an exact tie (finite values / -inf values), how many values equal the k-th one, the smallest gap.
- tie_<n>.pt: input and indices of calls with an exact FINITE tie at the boundary (first MAX_SAVES per process).
Errors in the capture never reach the caller: they go to $MICDBG_DIR/capture_errors.txt.
"""

import os

if os.environ.get("MICDBG_DIR"):
    import hashlib
    import json
    import traceback

    import torch

    _MAX_SAVES = 40
    _state = {"calls": 0, "saves": 0}
    _orig_fn = torch.topk
    _orig_method = torch.Tensor.topk

    def _dir():
        d = os.path.join(os.environ["MICDBG_DIR"], str(os.getpid()))
        os.makedirs(d, exist_ok=True)
        return d

    def _sha(t):
        t = t.detach().cpu().contiguous()
        return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]

    def _caller():
        for frame in reversed(traceback.extract_stack()[:-2]):
            if "sitecustomize" not in frame.filename:
                return f"{frame.filename.split('site-packages/')[-1].split('/src/')[-1]}:{frame.lineno}"
        return "?"

    def _record(x, k, dim, largest, result, caller):
        try:
            n = _state["calls"]
            _state["calls"] += 1
            rec = {"call": n, "caller": caller, "shape": list(x.shape), "dtype": str(x.dtype), "k": int(k),
                   "dim": int(dim), "largest": bool(largest), "input_sha": _sha(x), "indices_sha": _sha(result.indices)}
            size = x.shape[dim] if x.dim() else 1
            if x.is_floating_point() and 0 < k < size:
                xs = x.detach().movedim(dim, -1).float()
                s = torch.sort(xs, dim=-1, descending=largest).values
                kth, nxt = s[..., k - 1], s[..., k]
                tie = kth == nxt
                finite = torch.isfinite(kth)
                rec["rows"] = int(tie.numel())
                rec["tie_rows_finite"] = int((tie & finite).sum())
                rec["tie_rows_inf"] = int((tie & ~finite).sum())
                gap = (kth - nxt).abs()
                gap = gap[torch.isfinite(gap) & finite]
                rec["min_gap"] = float(gap.min()) if gap.numel() else None
                if int((tie & finite).sum()):
                    eq = (xs == kth.unsqueeze(-1)).sum(-1)
                    rec["max_equal_to_kth"] = int(eq[tie & finite].max())
                    if _state["saves"] < _MAX_SAVES:
                        torch.save({"input": x.detach().cpu(), "indices": result.indices.detach().cpu(), "k": int(k),
                                    "dim": int(dim), "largest": bool(largest), "caller": caller},
                                   os.path.join(_dir(), f"tie_{n}.pt"))
                        rec["saved"] = f"tie_{n}.pt"
                        _state["saves"] += 1
            with open(os.path.join(_dir(), "topk.jsonl"), "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:
            try:
                with open(os.path.join(os.environ["MICDBG_DIR"], "capture_errors.txt"), "a") as fh:
                    fh.write(f"[pid {os.getpid()}]\n{traceback.format_exc()}\n")
            except Exception:
                pass

    def _parse(args, kwargs):
        k = args[0] if args else kwargs["k"]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", -1)
        largest = args[2] if len(args) > 2 else kwargs.get("largest", True)
        return k, dim, largest

    def topk(input, *args, **kwargs):
        result = _orig_fn(input, *args, **kwargs)
        if isinstance(input, torch.Tensor) and not torch.compiler.is_compiling():
            k, dim, largest = _parse(args, kwargs)
            _record(input, k, dim, largest, result, _caller())
        return result

    def topk_method(self, *args, **kwargs):
        result = _orig_method(self, *args, **kwargs)
        if not torch.compiler.is_compiling():
            k, dim, largest = _parse(args, kwargs)
            _record(self, k, dim, largest, result, _caller())
        return result

    torch.topk = topk
    torch.Tensor.topk = topk_method
