# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from .. import SparseTensor
from .full_attn import sparse_scaled_dot_product_attention
from .serialized_attn import (
    SerializeMode,
    sparse_serialized_scaled_dot_product_self_attention,
)
from .windowed_attn import sparse_windowed_scaled_dot_product_self_attention
from .fft_random_block_attn import fft_random_block_sparse_attention
from .block_sparse.ops import try_normalize_qk_
from ...attention import RotaryPositionEmbedder


class SparseMultiHeadRMSNorm(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(
        self, x: Union[SparseTensor, torch.Tensor]
    ) -> Union[SparseTensor, torch.Tensor]:
        # Gamma already broadcasts across tokens. Applying it directly avoids
        # materializing one copy per sparse token via sparse_batch_broadcast.
        feats = x.feats if isinstance(x, SparseTensor) else x
        norm = F.normalize(feats.float(), dim=-1)
        out = (norm * self.gamma * self.scale).to(feats.dtype)
        return x.replace(out) if isinstance(x, SparseTensor) else out


class SparseMultiHeadAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        ctx_channels: Optional[int] = None,
        type: Literal["self", "cross"] = "self",
        attn_mode: Literal[
            "full", "serialized", "windowed", "fft_random_block"
        ] = "full",
        window_size: Optional[int] = None,
        shift_sequence: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        serialize_mode: Optional[SerializeMode] = None,
        qkv_bias: bool = True,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
    ):
        super().__init__()
        assert channels % num_heads == 0
        assert type in ["self", "cross"], f"Invalid attention type: {type}"
        assert attn_mode in [
            "full",
            "serialized",
            "windowed",
            "fft_random_block",
        ], f"Invalid attention mode: {attn_mode}"
        assert (
            type == "self" or attn_mode == "full"
        ), "Cross-attention only supports full attention"
        assert (
            type == "self" or use_rope is False
        ), "Rotary position embeddings only supported for self-attention"
        self.channels = channels
        self.ctx_channels = ctx_channels if ctx_channels is not None else channels
        self.num_heads = num_heads
        self._type = type
        self.attn_mode = attn_mode
        self.window_size = window_size
        self.shift_sequence = shift_sequence
        self.shift_window = shift_window
        self.serialize_mode = serialize_mode
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm
        self.fft_random_block_layout = None
        self.fft_random_block_layer_index = 0

        if self._type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        else:
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(self.ctx_channels, channels * 2, bias=qkv_bias)

        if self.qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(channels // num_heads, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(channels // num_heads, num_heads)

        self.to_out = nn.Linear(channels, channels)

        if use_rope:
            self.rope = RotaryPositionEmbedder(channels)

    def configure_fft_random_block_layout(self, layout, layer_index=0):
        self.fft_random_block_layout = layout
        self.fft_random_block_layer_index = int(layer_index)
        self.attn_mode = "fft_random_block" if layout is not None else "full"

    @staticmethod
    def _linear(
        module: nn.Linear, x: Union[SparseTensor, torch.Tensor]
    ) -> Union[SparseTensor, torch.Tensor]:
        if isinstance(x, SparseTensor):
            return x.replace(module(x.feats))
        else:
            return module(x)

    @staticmethod
    def _reshape_chs(
        x: Union[SparseTensor, torch.Tensor], shape: Tuple[int, ...]
    ) -> Union[SparseTensor, torch.Tensor]:
        if isinstance(x, SparseTensor):
            return x.reshape(*shape)
        else:
            return x.reshape(*x.shape[:2], *shape)

    def _fused_pre(
        self, x: Union[SparseTensor, torch.Tensor], num_fused: int
    ) -> Union[SparseTensor, torch.Tensor]:
        if isinstance(x, SparseTensor):
            x_feats = x.feats.unsqueeze(0)
        else:
            x_feats = x
        x_feats = x_feats.reshape(*x_feats.shape[:2], num_fused, self.num_heads, -1)
        return x.replace(x_feats.squeeze(0)) if isinstance(x, SparseTensor) else x_feats

    def _transform_qkv(self, qkv: SparseTensor) -> SparseTensor:
        layout = self.fft_random_block_layout
        if (
            self.qk_rms_norm
            and not self.use_rope
            and layout is not None
            and not layout.get("dense_fallback", False)
            and layout["kernel"] != "packed"
            and try_normalize_qk_(
                qkv.feats, layout, self.q_rms_norm.gamma, self.k_rms_norm.gamma
            )
        ):
            return qkv
        # Keep the views local. In particular, V owns a reference to the
        # unnormalized QKV storage, which can be released before attention.
        q, k, v = qkv.feats.unbind(dim=1)
        if self.use_rope:
            q, k = self.rope(q, k, qkv.coords[:, 1:])
        if self.qk_rms_norm:
            q, k = self.q_rms_norm(q), self.k_rms_norm(k)
        return qkv.replace(torch.stack((q, k, v), dim=1))

    def _normalize_kv(self, kv):
        if isinstance(kv, SparseTensor):
            k, v = kv.feats.unbind(dim=1)
            return kv.replace(torch.stack((self.k_rms_norm(k), v), dim=1))
        # Dense cross-attention context includes the batch dimension.
        k, v = kv.unbind(dim=2)
        return torch.stack((self.k_rms_norm(k), v), dim=2)

    def forward(
        self,
        x: Union[SparseTensor, torch.Tensor],
        context: Optional[Union[SparseTensor, torch.Tensor]] = None,
    ) -> Union[SparseTensor, torch.Tensor]:
        if self._type == "self":
            qkv = self._linear(self.to_qkv, x)
            qkv = self._fused_pre(qkv, num_fused=3)
            if self.use_rope or self.qk_rms_norm:
                qkv = self._transform_qkv(qkv)

            if self.attn_mode == "full":
                h = sparse_scaled_dot_product_attention(qkv)

            elif self.attn_mode == "serialized":
                h = sparse_serialized_scaled_dot_product_self_attention(
                    qkv,
                    self.window_size,
                    serialize_mode=self.serialize_mode,
                    shift_sequence=self.shift_sequence,
                    shift_window=self.shift_window,
                )

            elif self.attn_mode == "windowed":
                h = sparse_windowed_scaled_dot_product_self_attention(
                    qkv, self.window_size, shift_window=self.shift_window
                )
            elif self.attn_mode == "fft_random_block":
                if self.fft_random_block_layout is None:
                    raise RuntimeError(
                        "FFT random block sparse attention is enabled without a layout."
                    )
                if self.fft_random_block_layout.get("dense_fallback", False):
                    h = sparse_scaled_dot_product_attention(qkv)
                else:
                    h = fft_random_block_sparse_attention(
                        qkv,
                        self.fft_random_block_layout,
                        self.fft_random_block_layer_index,
                        presorted=bool(
                            self.fft_random_block_layout.get(
                                "features_presorted", False
                            )
                        ),
                    )
        else:
            q = self._linear(self.to_q, x)
            q = self._reshape_chs(q, (self.num_heads, -1))
            kv = self._linear(self.to_kv, context)
            kv = self._fused_pre(kv, num_fused=2)
            if self.qk_rms_norm:
                q = self.q_rms_norm(q)
                kv = self._normalize_kv(kv)
            h = sparse_scaled_dot_product_attention(q, kv)
        h = self._reshape_chs(h, (-1,))
        h = self._linear(self.to_out, h)
        return h
