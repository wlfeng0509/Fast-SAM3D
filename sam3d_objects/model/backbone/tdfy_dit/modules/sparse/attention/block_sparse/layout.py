"""Morton ordering, FFT-ranked block selection, and packed CSR metadata."""

from typing import Dict, Tuple, Union

import numpy as np
import torch


def _morton_codes(coords_xyz: torch.Tensor) -> torch.Tensor:
    """Serialize integer XYZ coordinates with a locality-preserving Morton code."""
    coords_xyz = coords_xyz.to(torch.int64)
    coords_xyz = coords_xyz - coords_xyz.amin(dim=0, keepdim=True)
    max_coord = int(coords_xyz.max().item()) if coords_xyz.numel() else 0
    num_bits = max(1, max_coord.bit_length())
    codes = torch.zeros(
        coords_xyz.shape[0], dtype=torch.int64, device=coords_xyz.device
    )
    for bit in range(num_bits):
        codes |= ((coords_xyz[:, 0] >> bit) & 1) << (3 * bit)
        codes |= ((coords_xyz[:, 1] >> bit) & 1) << (3 * bit + 1)
        codes |= ((coords_xyz[:, 2] >> bit) & 1) << (3 * bit + 2)
    return codes


def _block_lengths(num_tokens: int, block_size: int) -> Tuple[int, ...]:
    """Return balanced blocks whose sizes differ by at most one token."""
    num_tokens = int(num_tokens)
    block_size = int(block_size)
    num_blocks = max(1, (num_tokens + block_size - 1) // block_size)
    base, remainder = divmod(num_tokens, num_blocks)
    return (base + 1,) * remainder + (base,) * (num_blocks - remainder)


def select_dynamic_block_size(num_tokens: int, config: Dict):
    """Select an aligned block capacity using the expected attention density."""
    dynamic = config.get("dynamic_block_size", {}) or {}
    static_size = min(int(config.get("block_size", 128)), int(num_tokens))
    dense_threshold = int(dynamic.get("dense_fallback_tokens", 256))
    if num_tokens <= dense_threshold:
        return None, 1.0, "token_threshold"
    if not bool(dynamic.get("enabled", True)):
        return static_size, None, "static"

    target_density = float(dynamic.get("target_density", 0.22))
    max_density = float(dynamic.get("max_density", 0.30))
    min_size = int(dynamic.get("min_block_size", 64))
    max_size = min(int(dynamic.get("max_block_size", 256)), int(num_tokens))
    alignment = int(dynamic.get("block_alignment", 16))
    min_blocks = int(dynamic.get("min_num_blocks", 4))
    max_blocks = int(dynamic.get("max_num_blocks", 32))
    min_average_kv = float(dynamic.get("min_average_kv_tokens", 128))
    local_count = int(config.get("local_blocks_per_query", 1))
    global_count = int(config.get("global_blocks_per_query", 1))
    connected_count = 1 + local_count + global_count
    if (
        alignment <= 0
        or min_size <= 0
        or max_size < min_size
        or min_blocks <= 0
        or max_blocks < min_blocks
        or local_count < 0
        or global_count < 0
        or not 0.0 < target_density <= 1.0
        or not 0.0 < max_density <= 1.0
    ):
        raise ValueError("Invalid FFT random block sparse-attention settings.")

    def estimate(block_size):
        lengths = _block_lengths(num_tokens, block_size)
        num_blocks = len(lengths)
        if num_blocks < connected_count:
            return num_blocks, float(num_tokens), 1.0
        mean_block = num_tokens / float(num_blocks)
        average_kv = min(float(num_tokens), connected_count * mean_block)
        return num_blocks, average_kv, average_kv / float(num_tokens)

    first = ((min_size + alignment - 1) // alignment) * alignment
    feasible = []
    for block_size in range(first, max_size + 1, alignment):
        num_blocks, average_kv, density = estimate(block_size)
        if not min_blocks <= num_blocks <= max_blocks:
            continue
        if average_kv < min_average_kv:
            continue
        if num_blocks < connected_count:
            continue
        feasible.append((block_size, density))

    if not feasible:
        _, _, density = estimate(static_size)
        if len(_block_lengths(num_tokens, static_size)) < connected_count:
            return None, 1.0, "insufficient_blocks"
        return static_size, density, "static_fallback"

    bounded = [item for item in feasible if item[1] <= max_density]
    if not bounded:
        return None, min(item[1] for item in feasible), "density_limit"
    candidates = bounded
    block_size, density = min(
        candidates, key=lambda item: (abs(item[1] - target_density), -item[0])
    )
    return block_size, density, "dynamic"


def _layer_block_connections(
    importance_order: torch.Tensor,
    block_centroids: torch.Tensor,
    *,
    num_blocks: int,
    candidate_count: int,
    local_count: int,
    global_count: int,
    num_layers: int,
    seed: int,
    global_sampling: str,
) -> torch.Tensor:
    """Build self + spatial-neighbor + FFT-probabilistic global connections."""
    connected_count = 1 + int(local_count) + int(global_count)
    if num_blocks < connected_count:
        raise ValueError("Not enough blocks for distinct local and global connections.")
    candidate_count = min(max(candidate_count, connected_count), num_blocks)
    candidates = importance_order[:candidate_count].to(dtype=torch.long, device="cpu")
    rank_weights = None
    if global_count > 0:
        if global_sampling not in {"rank_linear", "max_linear"}:
            raise ValueError(
                "FFT random block global_sampling must be 'rank_linear' or "
                "'max_linear', "
                f"got {global_sampling!r}."
            )
        if global_sampling == "rank_linear":
            importance_rank = torch.empty(num_blocks, dtype=torch.long, device="cpu")
            importance_rank.scatter_(
                0,
                importance_order.to(dtype=torch.long, device="cpu"),
                torch.arange(num_blocks, dtype=torch.long, device="cpu"),
            )
            # Highest-ranked block receives weight B and the lowest receives weight 1.
            rank_weights = (num_blocks - importance_rank).to(dtype=torch.float32)
    if local_count > 0:
        distances = torch.cdist(
            block_centroids.to(dtype=torch.float32, device="cpu"),
            block_centroids.to(dtype=torch.float32, device="cpu"),
        )
        distances.fill_diagonal_(float("inf"))
        local_neighbors = torch.argsort(distances, dim=1, stable=True)[:, :local_count]
    else:
        local_neighbors = torch.empty((num_blocks, 0), dtype=torch.long, device="cpu")
    # Eligibility does not depend on the layer. The candidate pool always
    # contains at least 1 + local_count + global_count distinct blocks.
    candidate_ids = candidates.tolist()
    rows = []
    for query, neighbors in enumerate(local_neighbors.tolist()):
        fixed = [query, *neighbors]
        eligible = [block for block in candidate_ids if block not in fixed]
        rows.append((fixed, eligible))

    if not global_count or global_sampling == "max_linear":
        links = [fixed + pool[:global_count] for fixed, pool in rows]
        return torch.tensor(links, dtype=torch.long, device="cpu").expand(
            num_layers, -1, -1
        )

    # Preserve one draw per query and the original per-layer seed sequence.
    # Batched multinomial changes generator consumption and hence model output.
    pools = [torch.tensor(p, dtype=torch.long, device="cpu") for _, p in rows]
    weights = [rank_weights.index_select(0, pool) for pool in pools]
    all_layers = []
    for layer in range(num_layers):
        rng = torch.Generator(device="cpu").manual_seed(int(seed) + layer * 104729)
        links = []
        for (fixed, eligible), weight in zip(rows, weights):
            sampled = torch.multinomial(
                weight, global_count, replacement=False, generator=rng
            )
            links.append(fixed + [eligible[i] for i in sampled.tolist()])
        all_layers.append(links)
    return torch.tensor(all_layers, dtype=torch.long, device="cpu")


def _pack_layers(connections, offsets, local_count, device, *, flash_rows):
    """Expand block links to token indices once across all layers.

    The selected token spans are ragged. Enumerating them on the CPU before
    copying each *whole* index buffer avoids per-block tensors and GPU syncs.
    """
    edges = connections.numpy()
    starts = np.asarray(offsets, dtype=np.int32)
    lengths = np.diff(starts)
    selected_lengths = lengths[edges]
    kv_lengths = selected_lengths.sum(axis=-1, dtype=np.int32)
    cu_kv = np.zeros((len(edges), len(lengths) + 1), dtype=np.int32)
    np.cumsum(kv_lengths, axis=1, out=cu_kv[:, 1:])
    layer_lengths = cu_kv[:, -1].tolist()
    splits = np.cumsum([0, *layer_lengths]).tolist()
    densities = (
        kv_lengths.astype(np.float64) @ lengths / float(offsets[-1] ** 2)
    ).tolist()

    # The final block of an uneven partition can be shorter by one token.
    positions = np.arange(int(lengths.max()), dtype=np.int32)
    tokens = (starts[edges, None] + positions)[positions < selected_lengths[..., None]]
    indices = torch.from_numpy(tokens).to(device)
    if flash_rows:
        # Flatten [token, Q/K/V] so the gather reads contiguous heads directly.
        # The packed stream alternates K and V, skipping Q entirely.
        rows = np.empty((len(tokens), 2), dtype=np.int32)
        rows[:, 0] = tokens * 3 + 1
        rows[:, 1] = rows[:, 0] + 1
        rows = torch.from_numpy(rows.reshape(-1)).to(device)

    links = connections.to(device)
    cu_device = torch.from_numpy(cu_kv).to(device)
    layers = []
    for i, (lo, hi) in enumerate(zip(splits, splits[1:])):
        layer = {
            "kv_indices": indices[lo:hi],
            "cu_seqlens_kv": cu_device[i],
            "kv_offsets": cu_kv[i].tolist(),
            "max_seqlen_kv": int(kv_lengths[i].max()),
            "local_block_ids": links[i, :, 1 : 1 + local_count],
            "global_block_ids": links[i, :, 1 + local_count :],
        }
        if flash_rows:
            layer["kv_rows"] = rows[lo * 2 : hi * 2]
        layers.append(layer)
    return layers, densities


@torch.no_grad()
def build_fft_random_block_layout(
    coords,
    fft_scores,
    *,
    block_size: int,
    num_layers: int,
    block_score_aggregation: str = "rms_energy",
    global_candidate_blocks: Union[int, str] = "all",
    global_sampling: str = "rank_linear",
    local_blocks_per_query: int = 1,
    global_blocks_per_query: int = 1,
    random_seed: int = 0,
    device=None,
    backend="sdpa",
    kernel="packed",
) -> Dict:
    """Build balanced blocks with RMS-FFT-ranked probabilistic global links."""
    if kernel not in ("auto", "triton", "packed"):
        raise ValueError(
            f"Expected 'auto', 'triton' or 'packed' sparse kernel, got {kernel!r}"
        )
    coords = torch.as_tensor(coords, dtype=torch.int64, device="cpu")
    fft_scores = torch.as_tensor(fft_scores, dtype=torch.float32, device="cpu").view(-1)
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(
            f"SLaT coords must have shape [N, 4], got {tuple(coords.shape)}"
        )
    if coords.shape[0] != fft_scores.shape[0]:
        raise ValueError("FFT scores must align one-to-one with SLaT attention tokens.")
    if torch.unique(coords[:, 0]).numel() != 1:
        raise ValueError(
            "FFT random block sparse attention currently supports batch size 1."
        )
    if block_size <= 0 or num_layers <= 0:
        raise ValueError("Block size and layer count must be positive.")
    if local_blocks_per_query < 0 or global_blocks_per_query < 0:
        raise ValueError("Local and global block counts must be non-negative.")

    num_tokens = int(coords.shape[0])
    block_size = min(int(block_size), num_tokens)
    lengths = _block_lengths(num_tokens, block_size)
    num_blocks = len(lengths)
    connected_count = 1 + local_blocks_per_query + global_blocks_per_query
    if num_blocks < connected_count:
        raise ValueError(
            "Sparse attention needs enough blocks for distinct connections."
        )
    if block_score_aggregation != "rms_energy":
        raise ValueError(
            "FFT random block block_score aggregation must be 'rms_energy', "
            f"got {block_score_aggregation!r}."
        )
    if isinstance(global_candidate_blocks, str):
        if global_candidate_blocks.lower() != "all":
            raise ValueError(
                "global_candidate_blocks must be a positive integer or 'all', "
                f"got {global_candidate_blocks!r}."
            )
        candidate_count = num_blocks
    else:
        candidate_count = min(
            max(int(global_candidate_blocks), connected_count), num_blocks
        )

    order = torch.argsort(_morton_codes(coords[:, 1:]), stable=True)
    inverse = torch.empty_like(order)
    inverse.scatter_(
        0,
        order,
        torch.arange(num_tokens, dtype=order.dtype, device="cpu"),
    )
    sorted_scores = fft_scores.index_select(0, order)

    offsets = [0]
    block_scores = []
    for length in lengths:
        start = offsets[-1]
        end = start + length
        scores = sorted_scores[start:end]
        block_scores.append(scores.square().mean().sqrt())
        offsets.append(end)
    block_scores = torch.stack(block_scores)
    importance_order = torch.argsort(block_scores, descending=True, stable=True)
    sorted_coords = coords.index_select(0, order)[:, 1:].to(dtype=torch.float32)
    block_centroids = torch.stack(
        [
            sorted_coords[offsets[i] : offsets[i + 1]].mean(dim=0)
            for i in range(num_blocks)
        ]
    )
    connections = _layer_block_connections(
        importance_order,
        block_centroids,
        num_blocks=num_blocks,
        candidate_count=candidate_count,
        local_count=int(local_blocks_per_query),
        global_count=int(global_blocks_per_query),
        num_layers=int(num_layers),
        seed=int(random_seed),
        global_sampling=global_sampling,
    )

    q_offsets = torch.tensor(offsets, dtype=torch.int32, device="cpu")
    target_device = torch.device(device) if device is not None else torch.device("cpu")
    layer_layouts, layer_densities = _pack_layers(
        connections,
        offsets,
        local_blocks_per_query,
        target_device,
        # Auto only needs these extra indices on a packed fallback. Keep
        # them out of the common indexed path, including the initial layout.
        flash_rows=backend == "flash_attn" and kernel == "packed",
    )

    return {
        "mode": "fft_random_block",
        "num_tokens": num_tokens,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "block_lengths": lengths,
        "q_offsets": offsets,
        "padding_tokens": num_blocks * max(lengths) - num_tokens,
        "sorted_indices": order.to(target_device),
        "inverse_indices": inverse.to(target_device),
        "cu_seqlens_q": q_offsets.to(target_device),
        "max_seqlen_q": max(lengths),
        "block_scores": block_scores.to(target_device),
        "block_centroids": block_centroids.to(target_device),
        "importance_order": importance_order.to(target_device),
        "layer_layouts": tuple(layer_layouts),
        "block_score_aggregation": block_score_aggregation,
        "global_candidate_blocks": candidate_count,
        "global_sampling": global_sampling,
        "local_blocks_per_query": int(local_blocks_per_query),
        "global_blocks_per_query": int(global_blocks_per_query),
        "random_seed": int(random_seed),
        "attention_densities": tuple(layer_densities),
        "attention_density": sum(layer_densities) / len(layer_densities),
        "theoretical_attention_speedup": len(layer_densities) / sum(layer_densities),
        "kv_materialization_ratio": sum(
            int(layer["kv_indices"].numel()) for layer in layer_layouts
        )
        / float(len(layer_layouts) * num_tokens),
        "attention_backend": backend,
        "kernel": kernel,
        "requested_kernel": kernel,
        "kernel_calls_per_layer": 1 if backend == "flash_attn" else num_blocks,
        "features_presorted": False,
    }
