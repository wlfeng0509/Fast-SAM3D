# Copyright (c) Meta Platforms, Inc. and affiliates.
from functools import partial
from typing import *
from torch.utils import _pytree
import torch
import torch.nn as nn
from ..modules.utils import convert_module_to_f16, convert_module_to_f32
from collections import namedtuple
from ..modules.utils import FP16_TYPE
from ..modules.transformer import (
    MOTModulatedTransformerCrossBlock,
)
from sam3d_objects.data.utils import (
    tree_reduce_unique,
)
from .timestep_embedder import TimestepEmbedder
from omegaconf import OmegaConf
from sam3d_objects.model.backbone.generator.damping import unified_damping

class SparseStructureFlowModel(nn.Module):
    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        share_mod: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        freeze_shared_parameters: bool = False,
        is_shortcut_model: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = FP16_TYPE if use_fp16 else torch.float32
        self.is_shortcut_model = is_shortcut_model
        if is_shortcut_model:
            self.d_embedder = TimestepEmbedder(model_channels) # for shortcut model

        self.t_embedder = TimestepEmbedder(model_channels, freeze=freeze_shared_parameters)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(model_channels, 6 * model_channels, bias=True)
            )


        self.blocks = nn.ModuleList(
            [
                MOTModulatedTransformerCrossBlock(
                    model_channels,
                    cond_channels,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode="full",
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    share_mod=share_mod,
                    qk_rms_norm=self.qk_rms_norm,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                    latent_names=self.latent_names,
                    freeze_shared_parameters=freeze_shared_parameters
                )
                for _ in range(num_blocks)
            ]
        )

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
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.blocks.apply(convert_module_to_f32)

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

        # zero init like controlnet, for MLP should only zero
        # the weight of the last layer only
        if self.is_shortcut_model:
            nn.init.constant_(self.d_embedder.mlp[2].weight, 0)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.share_mod:
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        else:
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

    def _cast_type(self, x, dtype):
        return x.type(dtype)

    @staticmethod
    def _relative_l1(current: Dict, previous: Dict, eps: float = 1e-6) -> float:
        values = [
            (value.float() - previous[name].float()).abs().mean()
            / previous[name].float().abs().mean().clamp_min(eps)
            for name, value in current.items()
            if isinstance(value, torch.Tensor) and name in previous
        ]
        if not values:
            raise RuntimeError("DiCache shallow probe has no tensor features")
        return float(torch.stack(values).mean().detach().cpu())

    @staticmethod
    def _tree_sub(left: Dict, right: Dict) -> Dict:
        return {name: value - right[name] for name, value in left.items()}

    @staticmethod
    def _tree_add(left: Dict, right: Dict) -> Dict:
        return {name: value + right[name] for name, value in left.items()}

    @staticmethod
    def _tree_l1_tensor(left: Dict, right: Dict) -> torch.Tensor:
        values = [(value.float() - right[name].float()).abs().mean() for name, value in left.items()]
        return torch.stack(values).mean()

    @staticmethod
    def _tree_l1(left: Dict, right: Dict) -> float:
        return float(SparseStructureFlowModel._tree_l1_tensor(left, right).detach().cpu())

    @staticmethod
    def _tree_abs_mean_tensor(feature: Dict) -> torch.Tensor:
        values = [value.float().abs().mean() for value in feature.values()]
        return torch.stack(values).mean()

    @staticmethod
    def _tree_abs_mean(feature: Dict) -> float:
        return float(SparseStructureFlowModel._tree_abs_mean_tensor(feature).detach().cpu())

    @staticmethod
    def _clone_tree(feature: Dict) -> Dict:
        return {name: value.detach() for name, value in feature.items()}

    @staticmethod
    def _probe_curvature(
        residual_history: List[Dict], time_history: List[float], eps: float = 1e-6,
    ) -> Dict[str, float]:
        """Measure SLaT-style relative slope curvature from shallow residuals."""
        if len(residual_history) < 3 or len(time_history) < 3:
            return {name: 0.0 for name in residual_history[-1]}
        prior_interval = time_history[-2] - time_history[-3]
        current_interval = time_history[-1] - time_history[-2]
        if abs(prior_interval) <= eps or abs(current_interval) <= eps:
            raise RuntimeError("SS unified damping received duplicate probe timestamps")
        prior_slope = {
            name: value / prior_interval
            for name, value in SparseStructureFlowModel._tree_sub(
                residual_history[-2], residual_history[-3]
            ).items()
        }
        current_slope = {
            name: value / current_interval
            for name, value in SparseStructureFlowModel._tree_sub(
                residual_history[-1], residual_history[-2]
            ).items()
        }
        names = list(current_slope)
        values = torch.stack(
            [
                value
                for name in names
                for value in (
                    (current_slope[name].float() - prior_slope[name].float()).abs().mean(),
                    current_slope[name].float().abs().mean(),
                    prior_slope[name].float().abs().mean(),
                )
            ]
        ).detach().cpu().tolist()
        return {
            name: values[3 * index]
            / max(values[3 * index + 1] + values[3 * index + 2], eps)
            for index, name in enumerate(names)
        }

    @staticmethod
    def _full_anchor_horizon(
        full_time_window: List[float], time_value: float, eps: float = 1e-6,
    ) -> float:
        """Return the same normalized full-anchor prediction horizon as SLaT."""
        if len(full_time_window) < 2:
            return 0.0
        anchor_interval = float(full_time_window[-1]) - float(full_time_window[-2])
        if abs(anchor_interval) <= eps:
            raise RuntimeError("SS unified damping received duplicate full-anchor timestamps")
        return abs((float(time_value) - float(full_time_window[-1])) / anchor_interval)

    def _dcta_residual(self, input_h: Dict, probe_h: Dict, cache: Dict):
        """Return per-latent DCTA extrapolations from the two full anchors."""
        residual_window = cache["residual_window"]
        if len(residual_window) < 2:
            latest = residual_window[-1]
            return latest, latest, latest, {name: 1.0 for name in latest}

        probe_residual = self._tree_sub(probe_h, input_h)
        older_probe, latest_probe = cache["probe_residual_window"][-2:]
        names = list(probe_residual)
        # Keep a single device-to-host synchronization while measuring each
        # transformer stream independently (shape and the merged layout stream
        # in the released SS checkpoint).
        gamma_values = torch.stack(
            [
                value
                for name in names
                for value in (
                    (probe_residual[name].float() - older_probe[name].float()).abs().mean(),
                    (latest_probe[name].float() - older_probe[name].float()).abs().mean(),
                )
            ]
        ).detach().cpu().tolist()
        gammas = {
            name: min(
                1.5,
                max(1.0, gamma_values[2 * index] / max(gamma_values[2 * index + 1], 1e-6)),
            )
            for index, name in enumerate(names)
        }
        older, latest = residual_window[-2:]
        extrapolated = {
            name: older[name] + gammas[name] * (latest[name] - older[name])
            for name in older
        }
        return older, latest, extrapolated, gammas

    @staticmethod
    def _damping_lambda(
        cache: Dict, damping: Dict, gammas: Dict[str, float], time_value: float,
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """Use the same R=h*m+h^2*c rule as the SLaT predictor."""
        curvatures = cache.get("last_probe_curvature") or {}
        if not isinstance(curvatures, dict):
            # Read old in-memory cache state defensively during interactive
            # development; new runs always store a dictionary here.
            curvatures = {name: float(curvatures) for name in gammas}
        blends = {}
        risks = {}
        horizon = SparseStructureFlowModel._full_anchor_horizon(
            cache.get("full_time_window", []), time_value,
        )
        for name, gamma in gammas.items():
            # gamma-1 is the shallow probe's per-step first-order motion.
            variation = max(float(gamma) - 1.0, 0.0)
            curvature = float(curvatures.get(name, 0.0) or 0.0)
            blends[name], risks[name] = unified_damping(
                variation,
                curvature,
                horizon,
                enabled=bool(damping.get("enabled", False)),
                prediction_mode=damping.get("prediction_mode"),
                risk_mode=damping.get("risk_mode", "erde"),
                fixed_damping=damping.get("fixed_damping", 0.5),
            )
        return blends, risks

    def _predict_final_hidden(
        self, input_h: Dict, probe_h: Dict, cache: Dict, damping: Dict,
        time_value: float, risk_cache: Dict = None,
    ) -> Tuple[Dict, Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]]]:
        """Apply independently damped DCTA to every latent transformer stream."""
        _older, latest, extrapolated, gammas = self._dcta_residual(input_h, probe_h, cache)
        blends, risk_components = self._damping_lambda(
            cache if risk_cache is None else risk_cache,
            damping,
            gammas,
            time_value,
        )
        residual = {
            name: latest[name] + blends[name] * (extrapolated[name] - latest[name])
            for name in latest
        }
        return self._tree_add(input_h, residual), gammas, blends, risk_components

    @staticmethod
    def _cache_full_trajectory(
        cache: Dict, input_h: Dict, probe_h: Dict, final_h: Dict, time_value: float,
    ):
        cache["residual_window"].append(
            SparseStructureFlowModel._clone_tree(SparseStructureFlowModel._tree_sub(final_h, input_h))
        )
        cache["probe_residual_window"].append(
            SparseStructureFlowModel._clone_tree(SparseStructureFlowModel._tree_sub(probe_h, input_h))
        )
        cache["residual_window"] = cache["residual_window"][-2:]
        cache["probe_residual_window"] = cache["probe_residual_window"][-2:]
        full_time_window = cache.setdefault("full_time_window", [])
        full_time_window.append(float(time_value))
        cache["full_time_window"] = full_time_window[-2:]

    def forward(
        self,
        h: Dict,
        t: torch.Tensor,
        cond: torch.Tensor,
        d: torch.Tensor = None,
        blockwise_namespace: str = None,
    ) -> torch.Tensor:


        t_emb = self.t_embedder(t)
        if d is not None:
            d_emb = self.d_embedder(d)
            t_emb = t_emb + d_emb
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)

        input_dtype = tree_reduce_unique(lambda tensor: tensor.dtype, h)
        t_emb = t_emb.type(self.dtype)
        h = _pytree.tree_map(
            partial(self._cast_type, dtype=self.dtype),
            h,
        )
        cond = cond.type(self.dtype)

        blockwise_runtime = getattr(self, "blockwise_taylor_runtime", None)
        # Audit mode deliberately uses a pure full-pass baseline and must not
        # retain the large per-branch residual cache.
        if blockwise_runtime is not None and not blockwise_runtime.get("enabled", False):
            blockwise_runtime = None
        if blockwise_runtime is not None and blockwise_namespace is not None:
            blockwise_runtime["namespace"] = blockwise_namespace
            dicache = blockwise_runtime["state"]["dicache"]
            branch_cache = dicache["branches"].setdefault(
                blockwise_namespace,
                {
                    "residual_window": [], "probe_residual_window": [], "previous_probe": None,
                    "probe_residual_history": [], "probe_time_history": [],
                    "full_time_window": [], "last_probe_curvature": {},
                },
            )
        else:
            dicache = branch_cache = None
        input_h = h
        probe_h = None
        for block_idx, block in enumerate(self.blocks):
            # Direct DiCache does not forecast internal block residuals.
            h = block(h, t_emb, cond)
            if blockwise_runtime is None or block_idx != blockwise_runtime["probe_depth"] - 1:
                continue

            probe_h = h
            if blockwise_namespace == "conditional":
                probe = self._clone_tree(h)
                previous = branch_cache["previous_probe"]
                delta = None if previous is None else self._relative_l1(probe, previous)
                branch_cache["previous_probe"] = probe
                dicache["last_probe_delta"] = delta
                probe_residual = self._clone_tree(self._tree_sub(probe_h, input_h))
                residual_history = branch_cache["probe_residual_history"]
                residual_history.append(probe_residual)
                residual_history[:] = residual_history[-3:]
                time_history = branch_cache["probe_time_history"]
                time_history.append(float(blockwise_runtime["current"]["time_value"]))
                time_history[:] = time_history[-3:]
                if self.current_is_probe(blockwise_runtime):
                    if delta is None or not branch_cache["residual_window"]:
                        blockwise_runtime["current"]["type"] = "full"
                        blockwise_runtime["current"]["dicache_reason"] = "probe_bootstrap_full"
                    else:
                        g_a = float(dicache.get("structure_g_a", 1.0))
                        effective_delta = delta * g_a
                        dicache["last_effective_probe_delta"] = effective_delta
                        dicache["accumulated_error"] += effective_delta
                        if dicache["accumulated_error"] >= dicache["current_threshold"]:
                            blockwise_runtime["current"]["type"] = "full"
                            blockwise_runtime["current"]["dicache_reason"] = "probe_threshold_refresh"
                            dicache["accumulated_error"] = 0.0
                        else:
                            blockwise_runtime["current"]["type"] = "faster"
                            blockwise_runtime["current"]["dicache_reason"] = "probe_cache_reuse"

                # Curvature affects only cached-step damping.  Full steps still
                # update the three-probe history, but skip the large tensor
                # differences, reductions, and host synchronization.
                if blockwise_runtime["current"]["type"] == "faster":
                    branch_cache["last_probe_curvature"] = self._probe_curvature(
                        residual_history,
                        time_history,
                    )
                else:
                    branch_cache["last_probe_curvature"] = None

            if blockwise_runtime["current"]["type"] == "faster":
                if not branch_cache["residual_window"]:
                    raise RuntimeError("DiCache tried to skip before its final-hidden cache was initialized")
                h, gammas, blends, risk_components = self._predict_final_hidden(
                    input_h,
                    probe_h,
                    branch_cache,
                    dicache["damping"],
                    float(blockwise_runtime["current"]["time_value"]),
                    risk_cache=dicache["branches"].get("conditional", branch_cache),
                )
                if blockwise_namespace == "conditional":
                    dicache["last_gamma"] = gammas
                    dicache["last_damping_lambda"] = blends
                    dicache["last_damping_factor"] = {
                        name: values["damping"] for name, values in risk_components.items()
                    }
                    dicache["last_damping_variation"] = {
                        name: values["variation"] for name, values in risk_components.items()
                    }
                    dicache["last_damping_curvature"] = {
                        name: values["curvature"] for name, values in risk_components.items()
                    }
                    dicache["last_damping_horizon"] = {
                        name: values["horizon"] for name, values in risk_components.items()
                    }
                    dicache["last_variation_risk"] = {
                        name: values["variation_risk"] for name, values in risk_components.items()
                    }
                    dicache["last_curvature_risk"] = {
                        name: values["curvature_risk"] for name, values in risk_components.items()
                    }
                    dicache["last_damping_risk"] = {
                        name: values["total_risk"] for name, values in risk_components.items()
                    }
                break


        if blockwise_runtime is not None and blockwise_runtime["current"]["type"] == "full":
            if probe_h is None:
                raise RuntimeError("DiCache full step did not reach its configured shallow probe")
            self._cache_full_trajectory(
                branch_cache,
                input_h,
                probe_h,
                h,
                float(blockwise_runtime["current"]["time_value"]),
            )

        h = _pytree.tree_map(
            partial(self._cast_type, dtype=input_dtype),
            h,
        )
        return h

    @staticmethod
    def current_is_probe(runtime) -> bool:
        return runtime["current"].get("type") == "probe"


class SparseStructureFlowTdfyWrapper(SparseStructureFlowModel):
    def __init__(
        self,
        latent_mapping: dict,
        latent_share_transformer: dict = {},
        *args,
        **kwargs,
    ):
        condition_embedder = kwargs.pop("condition_embedder", None)
        # if enabled, model will record the condition_shape in one run and uses zeros for all that afterwards
        force_zeros_cond = kwargs.pop("force_zeros_cond", False)
        # backward compatible to models trained before PR #87
        kwargs.pop("shape_attend_pose", None)

        merge_latent_names = [i for _, v in latent_share_transformer.items() for i in v]
        self.latent_names = [
            latent_name
            for latent_name in list(latent_mapping.keys())
            if latent_name not in merge_latent_names
        ] + list(latent_share_transformer.keys())
        super().__init__(*args, **kwargs)
        if condition_embedder is not None:
            self.condition_embedder = condition_embedder
        else:
            self.condition_embedder = lambda x: x
        self.force_zeros_cond = force_zeros_cond
        self.latent_mapping = nn.ModuleDict(latent_mapping)
        if not isinstance(latent_share_transformer, dict):
            self.latent_share_transformer = OmegaConf.to_container(latent_share_transformer)
        else:
            self.latent_share_transformer = latent_share_transformer
        self.input_latent_mappings = list(self.latent_mapping.keys())

    def forward(
        self,
        latents_dict: dict,
        t: torch.Tensor,
        *condition_args,
        fast_update_indices=None,
        **condition_kwargs,
    ) -> dict:
        d = condition_kwargs.pop("d", None)

        cfg_activate = condition_kwargs.pop("cfg", False)
        if self.force_zeros_cond and cfg_activate:
            cond = self.condition_embedder(*condition_args, **condition_kwargs)
            cond = cond * 0
        else:
            cond = self.condition_embedder(*condition_args, **condition_kwargs)

        latent_dict = self.project_input(latents_dict,fast_update_indices)
        output = super().forward(
            latent_dict,
            t,
            cond,
            d,
            blockwise_namespace="unconditional" if cfg_activate else "conditional",
        )

        output_latents = self.project_output(output)
        return output_latents

    @torch.no_grad()
    def forward_probe(
        self,
        latents_dict: dict,
        t: torch.Tensor,
        *condition_args,
        probe_depth: int = 1,
        **condition_kwargs,
    ) -> Tuple[Dict, Dict]:
        """Run only the first DiT blocks and return (probe, projected_input).

        This is the online probe used by DiCache.  It deliberately bypasses
        output projection: both returned tensors live in the same hidden
        feature space, so their relative L1 changes can be compared safely.
        """
        d = condition_kwargs.pop("d", None)
        cfg_activate = condition_kwargs.pop("cfg", False)
        if self.force_zeros_cond and cfg_activate:
            cond = self.condition_embedder(*condition_args, **condition_kwargs) * 0
        else:
            cond = self.condition_embedder(*condition_args, **condition_kwargs)

        h = self.project_input(latents_dict)
        input_h = {name: value.clone() for name, value in h.items()}
        t_emb = self.t_embedder(t)
        if d is not None:
            t_emb = t_emb + self.d_embedder(d)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)

        t_emb = t_emb.type(self.dtype)
        h = {name: value.type(self.dtype) for name, value in h.items()}
        cond = cond.type(self.dtype)
        for block in self.blocks[: max(1, min(int(probe_depth), len(self.blocks)))]:
            h = block(h, t_emb, cond)
        return h, input_h

    def project_input(
        self,
        latents_dict: Dict,
        fast_update_indices=None,
    ) -> Dict:
        # concatenate input from multiple modalities
        latent_dict = {}
        for latent_name in self.input_latent_mappings:
            assert (
                latent_name in latents_dict
            ), f"'{latent_name}' not found in latents_dict"
            latent_input = latents_dict[latent_name]

            x = self.latent_mapping[latent_name].to_input(latent_input)

            if fast_update_indices is not None and latent_name == 'shape':
                x = x[:, fast_update_indices, :]

            latent_dict[latent_name] = x

        latent_dict = self.merge_latent_share_transformer(latent_dict)
        return latent_dict

    def project_output(self, output: Dict) -> Dict:
        output = self.split_latent_share_transformer(output)
        output_latents = {}
        for latent_name in self.input_latent_mappings:
            latent = self.latent_mapping[latent_name].to_output(output[latent_name])
            output_latents[latent_name] = latent

        return output_latents

    def merge_latent_share_transformer(self, latent_dict):
        visited_latent_names = set()
        return_dict = {}
        for merged_name, latent_names in self.latent_share_transformer.items():
            tensors = []
            for latent_name in latent_names:
                visited_latent_names.add(latent_name)
                tensors.append(latent_dict[latent_name])
            tensors = torch.cat(tensors, dim=1)
            return_dict[merged_name] = tensors

        for latent_name in latent_dict:
            if latent_name not in visited_latent_names:
                return_dict[latent_name] = latent_dict[latent_name]

        return return_dict

    def split_latent_share_transformer(self, output_latents):
        return_dict = {}
        visited_latent_names = set()
        for merged_name, latent_names in self.latent_share_transformer.items():
            start = 0
            visited_latent_names.add(merged_name)
            tensors = output_latents[merged_name]
            for latent_name in latent_names:
                token_len = self.latent_mapping[latent_name].pos_emb.shape[0]
                latent = tensors[:, start : start + token_len]
                return_dict[latent_name] = latent
                start += token_len

        for latent_name in output_latents:
            if latent_name not in visited_latent_names:
                return_dict[latent_name] = output_latents[latent_name]

        return return_dict
