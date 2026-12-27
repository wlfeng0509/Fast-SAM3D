"""Forward-only indexed attention for SLaT, loaded lazily on compatible GPUs."""

import torch
import triton
import triton.language as tl


@triton.jit
def _attention(
    QKV,
    QUERY_PTR,
    KV_PTR,
    KV_IDX,
    OUT,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    block = tl.program_id(0)
    tile = tl.program_id(1)
    head = tl.program_id(2)
    start = tl.load(QUERY_PTR + block)
    end = tl.load(QUERY_PTR + block + 1)
    if start + tile * BLOCK_M >= end:
        return

    rows = start + tile * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, DIM)
    hidden = HEADS * DIM
    hd = head * DIM + dims
    q = tl.load(
        QKV + rows[:, None] * (3 * hidden) + hd[None, :],
        mask=rows[:, None] < end,
        other=0.0,
    )
    first = tl.load(KV_PTR + block)
    last = tl.load(KV_PTR + block + 1)
    m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    z = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, DIM), tl.float32)
    # Each tile gathers just its own K/V rows. The only extra global buffer
    # is OUT. Rescale both sums when the running softmax maximum increases.
    for off in range(first, last, BLOCK_N):
        pos = off + tl.arange(0, BLOCK_N)
        idx = tl.load(KV_IDX + pos, mask=pos < last, other=0)
        k_ptrs = QKV + idx[:, None] * (3 * hidden) + hidden + hd[None, :]
        k = tl.load(k_ptrs)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        scores = tl.where(pos[None, :] < last, scores, -float("inf"))
        m_next = tl.maximum(m, tl.max(scores, axis=1))
        correction = tl.exp2(m - m_next)
        p = tl.exp2(scores - m_next[:, None])
        z = z * correction + tl.sum(p, axis=1)
        v = tl.load(k_ptrs + hidden)
        acc = tl.dot(p.to(q.dtype), v, acc * correction[:, None])
        m = m_next

    tl.store(
        OUT + rows[:, None] * hidden + hd[None, :],
        acc / z[:, None],
        mask=rows[:, None] < end,
    )


def indexed_attention(qkv, layout, layer):
    """Attend to a packed CSR list of token indices in Morton order."""
    tokens, _, heads, dim = qkv.shape
    block_m = 64
    out = torch.empty((tokens, heads, dim), dtype=qkv.dtype, device=qkv.device)
    grid = (layout["num_blocks"], triton.cdiv(layout["max_seqlen_q"], block_m), heads)
    with torch.cuda.device(qkv.device):
        _attention[grid](
            qkv,
            layout["cu_seqlens_q"],
            layer["cu_seqlens_kv"],
            layer["kv_indices"],
            out,
            SCALE=1.4426950408889634 * dim**-0.5,
            HEADS=heads,
            DIM=dim,
            BLOCK_M=block_m,
            BLOCK_N=64,
            num_warps=4,
            # Indirect memory access through KV_IDX makes pipelining these
            # gathers unreliable with older Triton schedulers.
            num_stages=1,
        )
    return out


@triton.jit
def _normalize_qk(
    QKV,
    Q_WEIGHT,
    K_WEIGHT,
    N_ROWS,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
):
    rows = tl.program_id(0) * TILE + tl.arange(0, TILE)
    head = rows % HEADS
    token = rows // HEADS
    dims = tl.arange(0, DIM)
    weights = head[:, None] * DIM + dims[None, :]
    base = QKV + token[:, None] * (3 * HEADS * DIM) + weights
    active = rows[:, None] < N_ROWS
    q = tl.load(base, mask=active, other=0.0).to(tl.float32)
    k = tl.load(base + HEADS * DIM, mask=active, other=0.0).to(tl.float32)
    gamma_q = tl.load(Q_WEIGHT + weights).to(tl.float32)
    gamma_k = tl.load(K_WEIGHT + weights).to(tl.float32)
    # Same epsilon and operation order as normalize(x.float()) * gamma * sqrt(D).
    q_l2 = tl.maximum(tl.sqrt(tl.sum(q * q, axis=1)), 1.0e-12)
    k_l2 = tl.maximum(tl.sqrt(tl.sum(k * k, axis=1)), 1.0e-12)
    tl.store(base, q / q_l2[:, None] * gamma_q * SCALE, mask=active)
    tl.store(base + HEADS * DIM, k / k_l2[:, None] * gamma_k * SCALE, mask=active)


def normalize_qk_(qkv, q_weight, k_weight):
    """Normalize a freshly projected packed QKV tensor, leaving V untouched."""
    tokens, _, heads, dim = qkv.shape
    tile = 16
    grid = (triton.cdiv(tokens * heads, tile),)
    with torch.cuda.device(qkv.device):
        _normalize_qk[grid](
            qkv,
            q_weight,
            k_weight,
            tokens * heads,
            HEADS=heads,
            DIM=dim,
            SCALE=dim**0.5,
            TILE=tile,
            num_warps=4,
            num_stages=1,
        )
