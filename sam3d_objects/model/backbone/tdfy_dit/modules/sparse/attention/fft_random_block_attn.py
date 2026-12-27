"""Adapter between SAM 3D sparse tensors and the FFT block attention operators."""

import os

from loguru import logger

from .. import ATTN, SparseTensor
from .block_sparse import (
    block_sparse_attention,
    build_fft_random_block_layout as _build_layout,
    select_dynamic_block_size,
)

__all__ = [
    "build_fft_random_block_layout",
    "fft_random_block_sparse_attention",
    "select_dynamic_block_size",
]


def build_fft_random_block_layout(coords, fft_scores, **kwargs):
    kwargs.setdefault("backend", ATTN)
    kwargs.setdefault("kernel", os.environ.get("FASTSAM3D_SPARSE_KERNEL", "auto"))
    return _build_layout(coords, fft_scores, **kwargs)


def fft_random_block_sparse_attention(
    qkv: SparseTensor,
    layout: dict,
    layer_index: int,
    *,
    presorted: bool = False,
) -> SparseTensor:
    """Preserve coordinates and spconv caches while attending over selected tokens."""
    output = block_sparse_attention(qkv.feats, layout, layer_index, presorted=presorted)
    if layout.get("reported_kernel") != layout["kernel"]:
        layout["reported_kernel"] = layout["kernel"]
        kernel = layout["kernel"]
        if kernel == "packed":
            kernel = f"packed/{layout['attention_backend']}"
        logger.info(
            "SRB-Attn: kernel={}, fused_qk={}, tokens={}, blocks={}",
            kernel,
            layout.get("fused_qk", False),
            layout["num_tokens"],
            layout["num_blocks"],
        )
    return qkv.replace(output)
