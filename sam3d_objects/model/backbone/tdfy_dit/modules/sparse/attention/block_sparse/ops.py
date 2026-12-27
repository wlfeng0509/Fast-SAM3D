"""Tensor-only execution paths for the SLaT block-sparse layout."""

import warnings

import torch
from torch.nn import functional as F


def _can_use_triton(qkv):
    return (
        qkv.is_cuda
        and torch.version.cuda is not None
        and qkv.dtype in (torch.float16, torch.bfloat16)
        and qkv.shape[-1] in (32, 64, 128)
        and not (torch.is_grad_enabled() and qkv.requires_grad)
        and torch.cuda.get_device_capability(qkv.device)[0] >= 8
    )


def _fallback(layout, exc):
    # Avoid repeated JIT retries across all DiT layers for this layout.
    if layout["requested_kernel"] == "triton":
        raise exc
    warnings.warn(f"SRB-Attn: switching to packed attention ({exc})", stacklevel=3)
    layout["kernel"] = "packed"


def _triton_ops(qkv, layout):
    if layout["kernel"] == "packed":
        return None
    if not _can_use_triton(qkv):
        _fallback(
            layout,
            RuntimeError(
                "Triton inference requires SM80+, FP16/BF16, head dimension 32/64/128 "
                "and no gradient recording."
            ),
        )
        return None
    try:
        from . import _triton
    except (ImportError, OSError, RuntimeError) as exc:
        _fallback(layout, exc)
        return None
    return _triton


def try_normalize_qk_(qkv, layout, q_weight, k_weight):
    """Fuse normalization only on fresh projections, outside autograd."""
    if torch.is_grad_enabled() or not qkv.is_contiguous():
        return False
    if any(
        not w.is_contiguous() or w.device != qkv.device or w.shape != qkv.shape[2:]
        for w in (q_weight, k_weight)
    ):
        return False
    ops = _triton_ops(qkv, layout)
    if ops is None:
        return False
    try:
        ops.normalize_qk_(qkv, q_weight, k_weight)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        # Triton's JIT exception types vary across releases.
        _fallback(layout, exc)
        return False
    layout["fused_qk"] = True
    return True


def pack_kv(qkv, layer):
    """Gather only K/V, avoiding an expanded [selected_tokens, 3, H, D]."""
    if "kv_rows" not in layer:
        # A lazy auto fallback can reuse these two row IDs on later steps.
        k_rows = layer["kv_indices"] * 3 + 1
        layer["kv_rows"] = torch.stack((k_rows, k_rows + 1), dim=1).flatten()
    rows = qkv.flatten(0, 1).index_select(0, layer["kv_rows"])
    return rows.view(-1, 2, *qkv.shape[2:])


def _packed_attention(qkv, layout, layer):
    backend = layout["attention_backend"]
    if backend == "flash_attn":
        from flash_attn import flash_attn_varlen_kvpacked_func

        return flash_attn_varlen_kvpacked_func(
            qkv[:, 0],
            pack_kv(qkv, layer),
            layout["cu_seqlens_q"],
            layer["cu_seqlens_kv"],
            layout["max_seqlen_q"],
            layer["max_seqlen_kv"],
        )
    if backend == "xformers":
        from xformers.ops import memory_efficient_attention
    elif backend != "sdpa":
        raise ValueError(f"Unknown sparse attention backend: {backend}")

    # Keep CPU offsets in the layout. Calling tolist on CUDA tensors here
    # would synchronize the device twice for every transformer layer.
    offsets = layer["kv_offsets"]
    starts = layout["q_offsets"]
    outputs = []
    for block, (start, end) in enumerate(zip(starts, starts[1:])):
        indices = layer["kv_indices"][offsets[block] : offsets[block + 1]]
        q = qkv[start:end, 0]
        k, v = qkv[:, 1:].index_select(0, indices).unbind(1)
        if backend == "xformers":
            out = memory_efficient_attention(q[None], k[None], v[None])[0]
        else:
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
            )[0].transpose(0, 1)
        outputs.append(out)
    return torch.cat(outputs, dim=0)


def block_sparse_attention(qkv, layout, layer_index, *, presorted=False):
    """Consume [tokens, 3, heads, channels] and return [tokens, heads, channels]."""
    if qkv.ndim != 4 or qkv.shape[:2] != (layout["num_tokens"], 3):
        raise ValueError(
            f"Expected [{layout['num_tokens']}, 3, heads, dim], got {tuple(qkv.shape)}."
        )
    if qkv.device != layout["cu_seqlens_q"].device:
        raise ValueError("QKV and the sparse attention layout must share a device.")
    if not presorted:
        qkv = qkv.index_select(0, layout["sorted_indices"])
    qkv = qkv.contiguous()
    layers = layout["layer_layouts"]
    layer = layers[int(layer_index) % len(layers)]
    ops = _triton_ops(qkv, layout)
    if ops is not None:
        try:
            out = ops.indexed_attention(qkv, layout, layer)
            layout["kernel"] = "triton"
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _fallback(layout, exc)
            ops = None
    if ops is None:
        out = _packed_attention(qkv, layout, layer)
    return out if presorted else out.index_select(0, layout["inverse_indices"])
