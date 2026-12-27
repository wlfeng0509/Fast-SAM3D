# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import *
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import zero_module, convert_module_to_f16, convert_module_to_f32
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules.norm import LayerNorm32
from ..modules import sparse as sp
from ..modules.sparse.transformer import ModulatedSparseTransformerCrossBlock,ModulatedSparseTransformerCrossBlock_T
from ..modules.sparse.attention.fft_random_block_attn import (
    build_fft_random_block_layout,
    select_dynamic_block_size,
)
from ..modules.sparse.attention.slat_block_visualization import (
    write_slat_block_visualization,
)
from .sparse_structure_flow import TimestepEmbedder


class SparseResBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        out_channels: Optional[int] = None,
        downsample: bool = False,
        upsample: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample

        assert not (
            downsample and upsample
        ), "Cannot downsample and upsample at the same time"

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = zero_module(
            sp.SparseConv3d(self.out_channels, self.out_channels, 3)
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels, bias=True),
        )
        self.skip_connection = (
            sp.SparseLinear(channels, self.out_channels)
            if channels != self.out_channels
            else nn.Identity()
        )
        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2)
        elif self.upsample:
            self.updown = sp.SparseUpsample(2)

    def _updown(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
        return x

    def forward(self, x: sp.SparseTensor, emb: torch.Tensor) -> sp.SparseTensor:
        emb_out = self.emb_layers(emb).type(x.dtype)
        scale, shift = torch.chunk(emb_out, 2, dim=1)

        x = self._updown(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = h.replace(self.norm2(h.feats)) * (1 + scale) + shift
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)

        return h


class SLatFlowModel(nn.Module):
    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        patch_size: int = 2,
        num_io_res_blocks: int = 2,
        io_block_channels: List[int] = None,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        use_skip_connection: bool = True,
        share_mod: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        is_shortcut_model: bool = False,
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.num_io_res_blocks = num_io_res_blocks
        self.io_block_channels = io_block_channels
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.use_skip_connection = use_skip_connection
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.is_shortcut_model = is_shortcut_model
        self.dtype = torch.float16 if use_fp16 else torch.float32
        if is_shortcut_model:
            self.d_embedder = TimestepEmbedder(model_channels) # for shortcut model


        assert int(np.log2(patch_size)) == np.log2(
            patch_size
        ), "Patch size must be a power of 2"
        assert np.log2(patch_size) == len(
            io_block_channels
        ), "Number of IO ResBlocks must match the number of stages"

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels)

        self.input_layer = sp.SparseLinear(in_channels, io_block_channels[0])
        self.input_blocks = nn.ModuleList([])
        for chs, next_chs in zip(
            io_block_channels, io_block_channels[1:] + [model_channels]
        ):
            self.input_blocks.extend(
                [
                    SparseResBlock3d(
                        chs,
                        model_channels,
                        out_channels=chs,
                    )
                    for _ in range(num_io_res_blocks - 1)
                ]
            )
            self.input_blocks.append(
                SparseResBlock3d(
                    chs,
                    model_channels,
                    out_channels=next_chs,
                    downsample=True,
                )
            )

        self.blocks = nn.ModuleList(
            [
                ModulatedSparseTransformerCrossBlock(
                    model_channels,
                    cond_channels,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode="full",
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    share_mod=self.share_mod,
                    qk_rms_norm=self.qk_rms_norm,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                )
                for _ in range(num_blocks)
            ]
        )

        self.out_blocks = nn.ModuleList([])
        for chs, prev_chs in zip(
            reversed(io_block_channels),
            [model_channels] + list(reversed(io_block_channels[1:])),
        ):
            self.out_blocks.append(
                SparseResBlock3d(
                    prev_chs * 2 if self.use_skip_connection else prev_chs,
                    model_channels,
                    out_channels=chs,
                    upsample=True,
                )
            )
            self.out_blocks.extend(
                [
                    SparseResBlock3d(
                        chs * 2 if self.use_skip_connection else chs,
                        model_channels,
                        out_channels=chs,
                    )
                    for _ in range(num_io_res_blocks - 1)
                ]
            )
        self.out_layer = sp.SparseLinear(io_block_channels[0], out_channels)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.blocks.apply(convert_module_to_f16)
        self.out_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.input_blocks.apply(convert_module_to_f32)
        self.blocks.apply(convert_module_to_f32)
        self.out_blocks.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # # zero init like controlnet, for MLP should only zero
        # # the weight of the last layer only
        # if self.is_shortcut_model:
        #     nn.init.constant_(self.d_embedder.mlp[2].weight, 0)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.share_mod:
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        else:
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def forward(
        self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, d: torch.Tensor = None
    ) -> sp.SparseTensor:

        h = self.input_layer(x).type(self.dtype)
        t_emb = self.t_embedder(t)
        if d is not None:
            d_emb = self.d_embedder(d)
            t_emb = t_emb + d_emb
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)
        cond = cond.type(self.dtype)

        skips = []

        for block in self.input_blocks:
            h = block(h, t_emb)
            skips.append(h.feats)

        # Sparse self-attention operates on the post-downsample token set.
        if hasattr(self, "_configure_fft_random_block_attention_for_hidden"):
            self._configure_fft_random_block_attention_for_hidden(h)

        if self.pe_mode == "ape":
            h = h + self.pos_embedder(h.coords[:, 1:]).type(self.dtype)

        sparse_layout = getattr(self, "_active_fft_random_block_layout", None)
        physically_sorted = bool(
            sparse_layout
            and not sparse_layout.get("dense_fallback", False)
            and sparse_layout.get("features_presorted", False)
        )
        if physically_sorted:
            # Everything inside the transformer torso is point-wise except
            # attention. Keep Morton order for all blocks and restore once.
            h = h.replace(h.feats.index_select(0, sparse_layout["sorted_indices"]))

        for block in self.blocks:

            h = block(h, t_emb, cond)

        if physically_sorted:
            h = h.replace(h.feats.index_select(0, sparse_layout["inverse_indices"]))


        # unpack with output blocks
        for block, skip in zip(self.out_blocks, reversed(skips)):
            if self.use_skip_connection:
                h = block(h.replace(torch.cat([h.feats, skip], dim=1)), t_emb)
            else:
                h = block(h, t_emb)

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h.type(x.dtype))


        return h


class SLatFlowModelTdfyWrapper(SLatFlowModel):
    def __init__(self, *args, **kwargs):
        condition_embedder = kwargs.pop("condition_embedder", None)

        force_zeros_cond = kwargs.pop("force_zeros_cond", False)

        super().__init__(*args, **kwargs)
        if condition_embedder is not None:
            self.condition_embedder = condition_embedder
        else:
            self.condition_embedder = lambda x: x
        self.force_zeros_cond = force_zeros_cond
        self._fft_random_block_layout = None
        self._fft_random_block_layout_key = None
        self._fft_random_block_layout_source = None
        self._fft_random_block_config_key = None
        self._fft_random_block_device = None
        self._active_fft_random_block_layout = None
        self._pending_sparse_attention_config = None
        self._pending_sparse_attention_coords_scores = None
        self._pending_sparse_attention_source = None

    def _set_fft_random_block_layout(self, layout):
        self._active_fft_random_block_layout = layout
        if getattr(self, "_fft_random_block_applied_layout", None) is layout:
            return
        layer_index = 0
        for module in self.modules():
            if getattr(module, "_type", None) != "self" or not hasattr(
                module, "configure_fft_random_block_layout"
            ):
                continue
            module.configure_fft_random_block_layout(layout, layer_index)
            layer_index += 1
        self._fft_random_block_applied_layout = layout

    @staticmethod
    def _fft_random_block_make_config_key(config):
        dynamic = config.get("dynamic_block_size", {}) or {}
        visualization = config.get("block_visualization", {}) or {}
        return (
            int(config.get("block_size", 128)),
            str(config.get("block_score_aggregation", "rms_energy")),
            str(config.get("global_candidate_blocks", "all")),
            str(config.get("global_sampling", "rank_linear")),
            int(config.get("local_blocks_per_query", 1)),
            int(config.get("global_blocks_per_query", 1)),
            int(config.get("random_seed", 0)),
            bool(config.get("physical_reorder_once", True)),
            bool(dynamic.get("enabled", True)),
            float(dynamic.get("target_density", 0.22)),
            float(dynamic.get("max_density", 0.30)),
            int(dynamic.get("min_block_size", 64)),
            int(dynamic.get("max_block_size", 256)),
            int(dynamic.get("block_alignment", 16)),
            int(dynamic.get("min_num_blocks", 4)),
            int(dynamic.get("max_num_blocks", 32)),
            float(dynamic.get("min_average_kv_tokens", 128)),
            int(dynamic.get("dense_fallback_tokens", 256)),
            bool(visualization.get("enabled", False)),
            str(
                visualization.get(
                    "output_dir", "./outputs/slat_block_visualization"
                )
            ),
            bool(visualization.get("write_html", True)),
            bool(visualization.get("write_json", True)),
        )

    def _num_sparse_self_attention_layers(self):
        return sum(
            1
            for module in self.modules()
            if getattr(module, "_type", None) == "self"
            and hasattr(module, "configure_fft_random_block_layout")
        )

    @staticmethod
    def _record_sparse_token_stats(config, record):
        stats = config.get("token_stats", {}) or {}
        if not bool(stats.get("enabled", False)):
            return
        output_path = str(
            stats.get("output_path", "./outputs/slat_attention_token_stats.jsonl")
        )
        parent = os.path.dirname(os.path.abspath(output_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(output_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _configure_fft_random_block_attention_for_hidden(self, h):
        config = self._pending_sparse_attention_config
        if not config or not bool(config.get("enabled", False)):
            self._set_fft_random_block_layout(None)
            return

        num_tokens = int(h.feats.shape[0])
        config_key = self._fft_random_block_make_config_key(config)
        source = self._pending_sparse_attention_source
        same_source = (
            self._fft_random_block_layout_source is not None
            and source is not None
            and source[0] is self._fft_random_block_layout_source[0]
            and source[1] is self._fft_random_block_layout_source[1]
        )
        if (
            same_source
            and config_key == self._fft_random_block_config_key
            and str(h.device) == self._fft_random_block_device
            and self._fft_random_block_layout is not None
            and num_tokens == int(self._fft_random_block_layout["num_tokens"])
        ):
            self._set_fft_random_block_layout(self._fft_random_block_layout)
            return

        selected_size, estimated_density, selection_reason = select_dynamic_block_size(
            num_tokens, config
        )
        pending_scores = self._pending_sparse_attention_coords_scores
        input_tokens = int(len(pending_scores)) if pending_scores is not None else 0
        if selected_size is None:
            self._fft_random_block_layout = {
                "mode": "dense_fallback",
                "dense_fallback": True,
                "num_tokens": num_tokens,
                "features_presorted": False,
            }
            print(
                "[Fast-SAM3Dv2][SLaT][SparseAttention] layout | "
                f"input_tokens={input_tokens}, "
                f"attention_tokens={num_tokens}, mode=dense_fallback, "
                f"reason={selection_reason}, "
                f"candidate_density={estimated_density:.4%}, "
                f"threshold={int((config.get('dynamic_block_size') or {}).get('dense_fallback_tokens', 256))}",
                flush=True,
            )
            self._record_sparse_token_stats(
                config,
                {
                    "input_tokens": input_tokens,
                    "attention_tokens": num_tokens,
                    "mode": "dense_fallback",
                    "reason": selection_reason,
                    "candidate_density": float(estimated_density),
                    "dense_fallback_tokens": int(
                        (config.get("dynamic_block_size") or {}).get(
                            "dense_fallback_tokens", 256
                        )
                    ),
                },
            )
        else:
            coords_cpu = h.coords.detach().to(device="cpu", dtype=torch.int64)
            raw_scores = torch.as_tensor(
                self._pending_sparse_attention_coords_scores,
                dtype=torch.float32,
                device="cpu",
            )
            if raw_scores.ndim != 2 or raw_scores.shape[1] < 1:
                raise ValueError("3D FFT coords_scores must have shape [N, >=1].")
            if raw_scores.shape[0] == coords_cpu.shape[0]:
                hidden_scores = raw_scores[:, 0]
            else:
                downsample_idx = h.get_spatial_cache("upsample_(2, 2, 2)_idx")
                if downsample_idx is None:
                    raise ValueError(
                        "Cannot map input FFT scores to downsampled SLaT attention tokens."
                    )
                downsample_idx = downsample_idx.detach().to(device="cpu", dtype=torch.long)
                if downsample_idx.numel() != raw_scores.shape[0]:
                    raise ValueError(
                        "FFT score count does not match the SLaT downsample mapping: "
                        f"scores={raw_scores.shape[0]}, mapping={downsample_idx.numel()}."
                    )
                if downsample_idx.numel() and (
                    int(downsample_idx.min()) < 0
                    or int(downsample_idx.max()) >= coords_cpu.shape[0]
                ):
                    raise ValueError(
                        "The SLaT downsample mapping contains an invalid token index."
                    )
                hidden_scores = torch.full(
                    (coords_cpu.shape[0],),
                    -torch.inf,
                    dtype=torch.float32,
                    device="cpu",
                )
                hidden_scores.scatter_reduce_(
                    0,
                    downsample_idx,
                    raw_scores[:, 0],
                    reduce="amax",
                    include_self=True,
                )
                if not torch.isfinite(hidden_scores).all():
                    raise ValueError("Some downsampled SLaT tokens received no FFT score.")

            layout = build_fft_random_block_layout(
                coords_cpu,
                hidden_scores,
                block_size=selected_size,
                num_layers=self._num_sparse_self_attention_layers(),
                block_score_aggregation=str(
                    config.get("block_score_aggregation", "rms_energy")
                ),
                global_candidate_blocks=config.get(
                    "global_candidate_blocks", "all"
                ),
                global_sampling=str(config.get("global_sampling", "rank_linear")),
                local_blocks_per_query=int(config.get("local_blocks_per_query", 1)),
                global_blocks_per_query=int(config.get("global_blocks_per_query", 1)),
                random_seed=int(config.get("random_seed", 0)),
                device=h.device,
            )
            layout["features_presorted"] = bool(
                config.get("physical_reorder_once", True)
            ) and self.pe_mode == "ape"
            write_slat_block_visualization(layout, coords_cpu, config)
            self._fft_random_block_layout = layout
            if estimated_density is None:
                estimated_density = layout["attention_density"]
            self._record_sparse_token_stats(
                config,
                {
                    "input_tokens": int(raw_scores.shape[0]),
                    "attention_tokens": num_tokens,
                    "mode": "fft_random_block",
                    "selection": selection_reason,
                    "block_size": int(layout["block_size"]),
                    "num_blocks": int(layout["num_blocks"]),
                    "last_block_tokens": int(layout["block_lengths"][-1]),
                    "padding_tokens": int(layout["padding_tokens"]),
                    "local_blocks_per_query": int(
                        layout["local_blocks_per_query"]
                    ),
                    "global_candidate_blocks": int(
                        layout["global_candidate_blocks"]
                    ),
                    "block_score_aggregation": layout[
                        "block_score_aggregation"
                    ],
                    "global_sampling": layout["global_sampling"],
                    "global_blocks_per_query": int(
                        layout["global_blocks_per_query"]
                    ),
                    "attention_density": float(layout["attention_density"]),
                    "estimated_density": float(estimated_density),
                    "kv_selection_ratio": float(
                        layout["kv_materialization_ratio"]
                    ),
                },
            )

        self._fft_random_block_layout_source = source
        self._fft_random_block_config_key = config_key
        self._fft_random_block_device = str(h.device)
        self._set_fft_random_block_layout(self._fft_random_block_layout)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        *condition_args,
        **condition_kwargs,
    ) -> torch.Tensor:

        sparse_attention_config = condition_kwargs.pop("sparse_attention_config", None)
        sparse_attention_coords_scores = condition_kwargs.pop(
            "sparse_attention_coords_scores", None
        )
        if not torch.compiler.is_compiling():
            d = condition_kwargs.pop("d", None)
            if "coords" in condition_kwargs:
                coords = condition_kwargs["coords"]
                del condition_kwargs["coords"]
            else:
                coords = condition_args[-1]
                condition_args = condition_args[:-1]
        else:
            coords = condition_args[-1]
            condition_args = condition_args[:-1]
            d = condition_kwargs.pop("d", None)

        self._pending_sparse_attention_config = sparse_attention_config
        self._pending_sparse_attention_coords_scores = sparse_attention_coords_scores
        self._pending_sparse_attention_source = (coords, sparse_attention_coords_scores)

        coords = torch.as_tensor(coords, device=x.device)

        x = sp.SparseTensor(
            feats=x[0],
            coords=coords,
        )


        cfg_activate = condition_kwargs.pop("cfg", False)
        if self.force_zeros_cond and cfg_activate:
            # TODO: @weiyaowang, refactor to read directly from embedder
            cond = self.condition_embedder(*condition_args, **condition_kwargs)
            cond = cond * 0
        else:
            cond = self.condition_embedder(*condition_args, **condition_kwargs)

        h = super().forward(x, t, cond, d)
        h = h.feats[None]

        return h
