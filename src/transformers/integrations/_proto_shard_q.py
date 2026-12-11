"""Prototype (bench only): token-sharded sparse attention for prefill steps under tensor parallelism (PROTO_SHARD_Q).

Under TP the attention heads are split across the ranks: every rank scores the indexer for all the step's tokens and
gathers the top-k cache rows of each of them for its few heads (padded to the sparse kernel's 64 on Blackwell). The
latent cache is the same on every rank, so the work can be split by token instead, as vLLM's `sparse_mla_shard_q` does:
a rank scores and gathers for 1 / world of the tokens, with every head. Two exchanges per layer make that possible:

    queries  [M, h, D]          this rank's heads of every query   ->  [M / world, world * h, D]  every head of its own
    outputs  [M / world, world * h, D_v]  every head of its own    ->  [M, h, D_v]  this rank's heads of every output

Each exchange is one Triton launch that writes straight into the peers' buffers (torch symmetric memory), already in
the layout the reader wants (the outputs head first, as the batched product with kv_b_proj's value half takes them),
followed by a barrier. CUDA graph captures, and groups without symmetric memory, exchange
through NCCL (`all_to_all_single`) instead: same values, three more copies per layer.

The model decides which steps are sharded this way (`_proto_shard_q_group` in modeling_glm_moe_dsa.py). Nothing here
depends on the weights.
"""

import os

import torch
import triton
import triton.language as tl

from ..utils import logging


logger = logging.get_logger(__name__)

# `symm`: symmetric memory when the group has it, else NCCL; `nccl`: always NCCL
_EXCHANGE = os.environ.get("PROTO_SHARD_Q_EXCHANGE", "symm")
_state = {"workspace": None, "unavailable": False}
# `zigzag`: vLLM's split, two chunks of each request per rank; `interleave`: rank `r` owns the tokens `r`, `r + world`, ...
_ORDER = os.environ.get("PROTO_SHARD_Q_ORDER", "zigzag")


def shard_q_order(cu_q, num_tokens, world):
    """The step's query tokens grouped by owning rank ([M], rank `r` owns `order[r * M / world : (r + 1) * M / world]`).
    Each request is cut into `2 * world` chunks and a rank takes an early and a late one (chunks `r` and
    `2 * world - 1 - r`, vLLM's zigzag), which balances the causal work: a late token scores and attends more keys.
    Requests too short for that (the decodes riding along a prefill step) go whole to one rank, in turn.
    The zigzag balances a cost that grows with the position, not one that stops growing: the sparse attention reads at
    most `index_topk` keys, so the rank with the first chunk of a prompt attends less (B300 TP4, 8192 tokens: 432 us a
    layer against 524 on the rank with the two middle chunks, and every rank waits for the slowest). With
    PROTO_SHARD_Q_ORDER=interleave a rank owns one token in `world`, of every request alike."""
    if _ORDER == "interleave":
        return torch.arange(num_tokens, device=cu_q.device).view(-1, world).t().reshape(-1)
    tok = torch.arange(num_tokens, device=cu_q.device)
    num_req = cu_q.shape[0] - 1
    req = torch.searchsorted(cu_q[1:].contiguous(), tok, right=True)
    real = req < num_req  # padded query tokens belong to no request: spread evenly
    req = req.clamp(max=num_req - 1)
    start = cu_q[req]
    length = cu_q[req + 1] - start
    chunk = ((tok - start + 1) * (2 * world) - 1) // length.clamp(min=1)
    owner = torch.where(length < 2 * world, req % world, torch.minimum(chunk, 2 * world - 1 - chunk))
    owner = torch.where(real, owner, tok % world)
    # equal shares whatever the requests' lengths (static shapes): the sorted tokens are cut evenly
    return torch.argsort(owner, stable=True)


@triton.jit(
    do_not_specialize=["num_local", "num_tokens", "latent_stride_t", "latent_stride_h", "rot_stride_t", "rot_stride_h"]
)
def _push_queries_kernel(
    latent,
    latent_stride_t,
    latent_stride_h,
    rot,
    rot_stride_t,
    rot_stride_h,
    order,
    peers,
    num_local,
    num_tokens,
    dst_head,
    dst_heads,
    HEADS: tl.constexpr,
    LATENT: tl.constexpr,
    ROT: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Program (peer, i): this rank's heads of the query token `order[peer * num_local + i]`, latent and rotary parts,
    to row `i` of rank `peer`'s buffer [num_local, dst_heads, LATENT + ROT], at heads `dst_head ...`. The peer is the
    fast dimension of the grid: at any time a rank writes to every peer, and a GPU receives from every rank."""
    peer = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
    token = tl.load(order + peer * num_local + i).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), num_tokens - 1)  # a wrong order can only give a wrong result
    dst = tl.load(peers + peer).to(tl.pointer_type(latent.dtype.element_ty))
    cols_l = tl.arange(0, BLOCK_L)
    cols_r = tl.arange(0, BLOCK_R)
    for head in tl.static_range(HEADS):
        row = (i * dst_heads + dst_head + head) * (LATENT + ROT)
        vals = tl.load(latent + token * latent_stride_t + head * latent_stride_h + cols_l, mask=cols_l < LATENT)
        tl.store(dst + row + cols_l, vals, mask=cols_l < LATENT)
        vals = tl.load(rot + token * rot_stride_t + head * rot_stride_h + cols_r, mask=cols_r < ROT)
        tl.store(dst + row + LATENT + cols_r, vals, mask=cols_r < ROT)


@triton.jit(do_not_specialize=["num_tokens", "out_stride"])
def _push_outputs_kernel(
    out, out_stride, local, peers, num_tokens, world, HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr
):
    """Program (p * world + peer, head): head `head` of rank `peer` of this rank's `p`-th output to
    `[head, local[p]]`, the token's index in the step, of rank `peer`'s buffer [HEADS, num_tokens, DIM]."""
    pid = tl.program_id(0)
    p = (pid // world).to(tl.int64)
    peer = pid % world
    head = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    token = tl.load(local + p).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), num_tokens - 1)  # a wrong order can only give a wrong result
    dst = tl.load(peers + peer).to(tl.pointer_type(out.dtype.element_ty))
    vals = tl.load(out + p * out_stride + (peer * HEADS + head) * DIM + cols, mask=mask)
    tl.store(dst + (head * num_tokens + token) * DIM + cols, vals, mask=mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _push_values_kernel(values, local, peers, num_tokens, world, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    """Program (p * world + peer, b): block `b` of rank `peer`'s heads of this rank's `p`-th row of values
    ([world * WIDTH], a rank's heads next to each other) to row `local[p]`, the token's index in the step, of rank
    `peer`'s buffer [num_tokens, WIDTH]."""
    pid = tl.program_id(0).to(tl.int64)
    peer = pid % world
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < WIDTH
    token = tl.load(local + pid // world).to(tl.int64)
    token = tl.minimum(tl.maximum(token, 0), num_tokens - 1)  # a wrong order can only give a wrong result
    dst = tl.load(peers + peer).to(tl.pointer_type(values.dtype.element_ty))
    vals = tl.load(values + pid * WIDTH + cols, mask=mask)
    tl.store(dst + token * WIDTH + cols, vals, mask=mask)


def _push_queries(q_latent, q_rot, order, peers, rank, world):
    """Writes this rank's heads of every query (`q_latent` [M, h, L], `q_rot` [h, M, R]) into the buffers `peers`
    points to (one address per rank, [M / world, world * h, L + R] each): to rank `r`, the queries it owns."""
    num_tokens, heads, latent = q_latent.shape
    rot = q_rot.shape[-1]
    if q_latent.stride(2) != 1:
        q_latent = q_latent.contiguous()
    if q_rot.stride(2) != 1:
        q_rot = q_rot.contiguous()
    num_local = num_tokens // world
    _push_queries_kernel[(world, num_local)](
        q_latent, q_latent.stride(0), q_latent.stride(1), q_rot, q_rot.stride(1), q_rot.stride(0), order, peers,
        num_local, num_tokens, rank * heads, world * heads,
        HEADS=heads, LATENT=latent, ROT=rot,
        BLOCK_L=triton.next_power_of_2(latent), BLOCK_R=triton.next_power_of_2(rot),
    )  # fmt: skip


def _push_outputs(outputs, local, peers, world):
    """Writes every head of this rank's outputs ([M / world, world * h, D_v], the queries `local`) into the buffers
    `peers` points to (one address per rank, [h, M, D_v] each): to rank `r`, its heads, at the tokens' own rows."""
    num_local, heads, dim = outputs.shape[0], outputs.shape[1] // world, outputs.shape[2]
    if outputs.stride(2) != 1 or outputs.stride(1) != dim:
        outputs = outputs.contiguous()
    _push_outputs_kernel[(num_local * world, heads)](
        outputs, outputs.stride(0), local, peers, num_local * world, world,
        HEADS=heads, DIM=dim, BLOCK=triton.next_power_of_2(dim),
    )  # fmt: skip


def _symmetric_workspace(group, queries_shape, outputs_shape, dtype, device):
    """The exchange buffers in symmetric memory, one of each per rank and reused by every layer: the queries this rank
    attends with ([M / world, world * h, D]) and its heads of every output ([h, M, D_v]). `None` when the exchange goes
    through NCCL. Creating them is a collective: every rank reaches its first token-sharded step, and any larger one,
    at the same point, outside CUDA graph captures."""
    if _EXCHANGE != "symm" or _state["unavailable"] or torch.cuda.is_current_stream_capturing():
        return None
    workspace = _state["workspace"]
    key = (group.group_name, queries_shape[1:], outputs_shape[1:], dtype)
    if (
        workspace is not None
        and workspace["key"] == key
        and workspace["queries"].shape[0] >= queries_shape[0]
        and workspace["outputs"].shape[0] >= outputs_shape[0]
    ):
        return workspace  # a smaller step uses the start of each buffer
    workspace = None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        workspace = {"key": key}
        for name, shape in (("queries", queries_shape), ("outputs", outputs_shape)):
            storage = symm_mem.empty(tuple(shape), dtype=dtype, device=device)
            storage.zero_()
            torch.cuda.synchronize(device)
            handle = symm_mem.rendezvous(storage, group)
            handle.barrier()
            views = [handle.get_buffer(peer, list(shape), dtype, 0) for peer in range(group.size())]
            peers = torch.tensor([view.data_ptr() for view in views], dtype=torch.int64, device=device)
            workspace.update({name: storage, f"{name}_peers": peers, f"{name}_views": views, "handle": handle})
    except Exception as error:  # no symmetric memory for this group on this machine
        logger.warning(f"PROTO_SHARD_Q: no symmetric memory ({error}), the exchanges go through NCCL")
        workspace = None
    # every rank takes the same path: one without symmetric memory sends all of them to NCCL
    available = torch.tensor([workspace is not None], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(available, op=torch.distributed.ReduceOp.MIN, group=group)
    if not bool(available.item()):
        _state["workspace"], _state["unavailable"] = None, True
        return None
    _state["workspace"] = workspace
    return workspace


@torch.compiler.disable
def shard_q_exchange(q_latent, q_rot, order, group, outputs_dim):
    """This rank's heads of every query, latent part `q_latent` [M, h, L] and rotary part `q_rot` [h, M, R] ->
    [M / world, world * h, L + R], every rank's heads (in rank order) of the queries this rank owns
    (`order[rank * M / world : (rank + 1) * M / world]`). `outputs_dim` is the D_v of the outputs `shard_q_restore`
    will bring back. The result may be a view of a buffer the next exchange reuses."""
    world, rank = group.size(), group.rank()
    num_tokens, heads, latent = q_latent.shape
    rot = q_rot.shape[-1]
    num_local = num_tokens // world
    workspace = _symmetric_workspace(
        group,
        (num_local, world * heads, latent + rot),
        (num_tokens, heads, outputs_dim),
        q_latent.dtype,
        q_latent.device,
    )
    if workspace is None:
        send = torch.cat([q_latent, q_rot.transpose(0, 1)], dim=-1).index_select(0, order)  # by destination rank
        recv = torch.empty_like(send)  # by source rank
        torch.distributed.all_to_all_single(
            recv.view(torch.uint8).view(-1), send.view(torch.uint8).view(-1), group=group
        )
        return recv.view(world, num_local, heads, -1).transpose(0, 1).reshape(num_local, world * heads, -1)
    _push_queries(q_latent, q_rot, order, workspace["queries_peers"], rank, world)
    # every push has landed before any rank reads its buffer. The barrier also orders this push after the peers' reads
    # of the previous exchange: they come before the barrier of the exchange in between (`shard_q_restore`)
    workspace["handle"].barrier(channel=0)
    return workspace["queries"][:num_local]


def shard_q_replicate(shard, group):
    """Every rank's `shard` of a tensor split along its first dimension, in rank order: the full tensor, on every rank
    (a collective)."""
    full = shard.new_empty((group.size() * shard.shape[0], *shard.shape[1:]))
    torch.distributed.all_gather_into_tensor(full, shard.contiguous(), group=group)
    return full


def shard_q_buffers(group, num_tokens, heads, queries_dim, outputs_dim, dtype, device):
    """The buffers of a step whose queries are not exchanged: the output exchange finds them as after a
    `shard_q_exchange` of `num_tokens` queries of `heads` heads a rank."""
    world = group.size()
    return _symmetric_workspace(
        group, (num_tokens // world, world * heads, queries_dim), (num_tokens, heads, outputs_dim), dtype, device
    )


@torch.compiler.disable
def shard_q_restore_values(values, order, local, group):
    """Every head's values of this rank's queries [M / world, world * h, V] -> this rank's heads of every query
    [M, h * V], in the step's token order. The result may be a view of a buffer the next exchange reuses."""
    world = group.size()
    num_local, width = values.shape[0], values.shape[1] // world * values.shape[2]
    num_tokens = num_local * world
    # the workspace `shard_q_buffers` made for this step, on the same conditions
    workspace = _state["workspace"] if _EXCHANGE == "symm" and not torch.cuda.is_current_stream_capturing() else None
    if workspace is None:
        send = values.reshape(num_local, world, width).transpose(0, 1).contiguous()  # one block of heads per rank
        recv = torch.empty_like(send)  # from rank `s`: this rank's heads of the queries `s` owns
        torch.distributed.all_to_all_single(
            recv.view(torch.uint8).view(-1), send.view(torch.uint8).view(-1), group=group
        )
        restored = torch.empty_like(recv).view(num_tokens, width)
        restored.index_copy_(0, order, recv.view(num_tokens, width))
        return restored
    assert workspace["outputs"].numel() >= num_tokens * width and values.is_contiguous()
    block = min(1024, triton.next_power_of_2(width))
    _push_values_kernel[(num_tokens, triton.cdiv(width, block))](
        values, local, workspace["outputs_peers"], num_tokens, world, WIDTH=width, BLOCK=block
    )
    workspace["handle"].barrier(channel=0)
    return workspace["outputs"].view(-1)[: num_tokens * width].view(num_tokens, width)


@torch.compiler.disable
def shard_q_restore(outputs, order, local, group):
    """Every head of this rank's queries [M / world, world * h, D_v] -> this rank's heads of every query [M, h, D_v],
    in the step's token order. `local` is this rank's part of `order`. The result may be a view (not contiguous: head
    first in memory) of a buffer the next exchange reuses."""
    world = group.size()
    num_local, heads, dim = outputs.shape[0], outputs.shape[1] // world, outputs.shape[2]
    num_tokens = num_local * world
    # the workspace `shard_q_exchange` made for this step, on the same conditions
    workspace = _state["workspace"] if _EXCHANGE == "symm" and not torch.cuda.is_current_stream_capturing() else None
    if workspace is None:
        send = outputs.view(num_local, world, heads, dim).transpose(0, 1).contiguous()  # one block of heads per rank
        recv = torch.empty_like(send)  # from rank `s`: this rank's heads of the queries `s` owns
        torch.distributed.all_to_all_single(
            recv.view(torch.uint8).view(-1), send.view(torch.uint8).view(-1), group=group
        )
        restored = torch.empty_like(recv).view(num_tokens, heads, dim)
        restored.index_copy_(0, order, recv.view(num_tokens, heads, dim))
        return restored
    assert workspace["outputs"].shape[1:] == (heads, dim) and workspace["outputs"].shape[0] >= num_tokens
    _push_outputs(outputs, local, workspace["outputs_peers"], world)
    workspace["handle"].barrier(channel=0)
    # the start of the buffer, head first in memory
    return workspace["outputs"].view(-1)[: heads * num_tokens * dim].view(heads, num_tokens, dim).transpose(0, 1)
