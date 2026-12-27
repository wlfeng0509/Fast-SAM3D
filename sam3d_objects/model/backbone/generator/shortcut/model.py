# Copyright (c) Meta Platforms, Inc. and affiliates.
import json
import math
import os
import random
import statistics
import time
from datetime import datetime

import numpy as np
import optree
import torch
from torch.utils import _pytree

from sam3d_objects.data.utils import tree_tensor_map
from sam3d_objects.model.backbone.generator.flow_matching.model import FlowMatching, _get_device
from sam3d_objects.acceleration.taylor_ss import (
    derivative_approximation,
    taylor_cal_type,
    taylor_cache_init,
    taylor_formula,
    taylor_init,
)


# https://arxiv.org/pdf/2410.12557
# ss_generator
class ShortCut(FlowMatching):
    def __init__(
        self,
        no_shortcut=False,
        self_consistency_prob=0.25,
        shortcut_loss_weight=1.0,
        self_consistency_cfg_strength=3.0,
        ratio_cfg_samples_in_self_consistency_target=0.5,
        fm_in_shortcut_target_prob=0.0,
        fm_eps_max=0,
        batch_mode=False,
        cfg_modalities=["shape"],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.no_shortcut = no_shortcut
        self.self_consistency_prob = self_consistency_prob
        self.shortcut_loss_weight = shortcut_loss_weight
        self.self_consistency_cfg_strength = self_consistency_cfg_strength
        self.ratio_cfg_samples_in_self_consistency_target = (
            ratio_cfg_samples_in_self_consistency_target
        )
        self.fm_in_shortcut_target_prob = fm_in_shortcut_target_prob
        self.fm_eps_max = fm_eps_max
        self.batch_mode = batch_mode
        self.cfg_modalities = cfg_modalities
        self.k_map = None

    def _generate_d(self, x1):
        """
        Generate shortcut step sizes d with binary-time schedule.

        This method ensures deterministic behavior for distributed training:
        - Exactly self_consistency_prob fraction of samples will have d > 0 (self-consistency)
        - Remaining samples will have d = 0 (flow matching)
        - All distributed ranks will have consistent counts, preventing deadlocks

        Args:
            x1: Input tensor or tree of tensors

        Returns:
            d: Tensor of step sizes with shape [batch_size]
        """
        first_tensor = optree.tree_flatten(x1)[0][0]
        batch_size = first_tensor.shape[0]
        device = first_tensor.device

        # Use binary-time schedule: d ∈ {1/2^i for i in range(8)}
        base = [1 / 2**i for i in range(8)]

        # Deterministic approach: exactly self_consistency_prob fraction will have d>0
        # This ensures all distributed ranks have consistent behavior
        if self.batch_mode:
            num_self_consistency_samples = (
                int(random.random() < self.self_consistency_prob) * batch_size
            )
        else:
            num_self_consistency_samples = int(batch_size * self.self_consistency_prob)

        # Create deterministic d values
        d = torch.zeros(batch_size, device=device)

        if num_self_consistency_samples > 0:
            # Randomly select d values for self-consistency samples
            selected_elements = random.choices(base, k=num_self_consistency_samples)
            d[:num_self_consistency_samples] = torch.FloatTensor(selected_elements).to(device)

        # Shuffle the d values to randomize which samples get which d values
        # This maintains the deterministic count while randomizing positions
        shuffle_indices = torch.randperm(batch_size, device=device)
        d = d[shuffle_indices]

        return d

    @torch.no_grad()
    def compute_self_consistency_target(self, x_t, t, d, *args_conditionals, **kwargs_conditionals):
        """
        Compute self-consistency target for shortcut model's self-consistency objective.

        This method uses a mixed approach where:
        - First 25% of samples (num_cfg_samples) use CFG blending with strength 7.0
        - Remaining 75% of samples use conditional-only targets

        Safety guarantees:
        - Ensures at least 1 sample in CFG part (num_cfg_samples >= 1 for batch_size >= 2)
        - For batch_size < 2, falls back to all conditional-only (no CFG)
        - Handles edge cases where batch size is too small for mixed approach

        The process involves:
        1. Forward all samples through conditional model to get s_t_cond and s_td_cond
        2. Forward first num_cfg_samples through unconditional model to get s_t_uncond and s_td_uncond
        3. Apply CFG blending: (1 + strength) * cond - strength * uncond for first num_cfg_samples
        4. Concatenate CFG results with conditional-only results for remaining samples
        5. Average the two velocities to get final self-consistency target
        """
        # CFG strength for self-consistency target computation
        self_consistency_cfg_strength = self.self_consistency_cfg_strength

        # Mixed approach: configurable ratio of CFG:conditional-only samples
        batch_size = (
            x_t.shape[0] if not isinstance(x_t, dict) else next(iter(x_t.values())).shape[0]
        )
        if self.batch_mode:
            num_cfg_samples = (
                int(random.random() < self.ratio_cfg_samples_in_self_consistency_target)
                * batch_size
            )
        else:
            num_cfg_samples = int(
                batch_size * self.ratio_cfg_samples_in_self_consistency_target
            )  # Configurable ratio for CFG
        num_cond_only_samples = batch_size - num_cfg_samples  # Remaining for conditional-only
        use_fm_in_shortcut_target = random.random() < self.fm_in_shortcut_target_prob

        # Step 1: Get velocity predictions at current time t
        # Forward all samples through conditional model
        s_t_cond = self.reverse_fn(
            x_t,
            t * self.time_scale,
            *args_conditionals,
            d=d * self.time_scale if not use_fm_in_shortcut_target else d * self.time_scale * 0,
            p_unconditional=0.0,
            **kwargs_conditionals,
        )

        # Handle CFG and conditional-only parts
        if num_cfg_samples > 0:
            # Forward first num_cfg_samples through unconditional model
            if isinstance(x_t, dict):
                x_t_cfg = {k: v[:num_cfg_samples] for k, v in x_t.items()}
            else:
                x_t_cfg = x_t[:num_cfg_samples]

            s_t_uncond = self.reverse_fn(
                x_t_cfg,
                t[:num_cfg_samples] * self.time_scale,
                *(
                    arg[:num_cfg_samples] if not self.batch_mode and torch.is_tensor(arg) else arg
                    for arg in args_conditionals
                ),
                d=(
                    d[:num_cfg_samples] * self.time_scale
                    if not use_fm_in_shortcut_target
                    else d[:num_cfg_samples] * self.time_scale * 0
                ),
                p_unconditional=1.0,
                **{
                    k: v[:num_cfg_samples] if not self.batch_mode and torch.is_tensor(v) else v
                    for k, v in kwargs_conditionals.items()
                },
            )

            # Apply CFG blending for first num_cfg_samples using our standard formula
            s_t_cfg = tree_tensor_map(
                lambda cond, uncond: (1 + self_consistency_cfg_strength) * cond
                - self_consistency_cfg_strength * uncond,
                tree_tensor_map(lambda x: x[:num_cfg_samples], s_t_cond),
                s_t_uncond,
            )

            # Combine CFG results with conditional-only results for remaining samples
            if num_cond_only_samples > 0:
                s_t = tree_tensor_map(
                    lambda cfg, cond: torch.cat([cfg, cond[num_cfg_samples:]], dim=0),
                    s_t_cfg,
                    s_t_cond,
                )
            else:
                # All samples use CFG
                s_t = s_t_cond
                if isinstance(s_t_cond, dict):
                    for modality in self.cfg_modalities:
                        s_t[modality] = s_t_cfg[modality]
                else:
                    s_t = s_t_cfg
        else:
            # All samples use conditional-only (fallback for very small batches)
            s_t = s_t_cond

        # Step 2: Take a step of size d using current velocity
        x_td = tree_tensor_map(lambda x, v: x + v * d[..., None, None], x_t, s_t)

        # Step 3: Get velocity predictions at time t+d
        # Forward all samples through conditional model at t+d
        s_td_cond = self.reverse_fn(
            x_td,
            (t + d) * self.time_scale,
            *args_conditionals,
            d=d * self.time_scale if not use_fm_in_shortcut_target else d * self.time_scale * 0,
            p_unconditional=0.0,
            **kwargs_conditionals,
        )

        # Handle CFG and conditional-only parts at t+d
        if num_cfg_samples > 0:
            # Forward first num_cfg_samples through unconditional model at t+d
            if isinstance(x_td, dict):
                x_td_cfg = {k: v[:num_cfg_samples] for k, v in x_td.items()}
            else:
                x_td_cfg = x_td[:num_cfg_samples]

            s_td_uncond = self.reverse_fn(
                x_td_cfg,
                (t + d)[:num_cfg_samples] * self.time_scale,
                *(
                    arg[:num_cfg_samples] if not self.batch_mode and torch.is_tensor(arg) else arg
                    for arg in args_conditionals
                ),
                d=(
                    d[:num_cfg_samples] * self.time_scale
                    if not use_fm_in_shortcut_target
                    else d[:num_cfg_samples] * self.time_scale * 0
                ),
                p_unconditional=1.0,
                **{
                    k: v[:num_cfg_samples] if not self.batch_mode and torch.is_tensor(v) else v
                    for k, v in kwargs_conditionals.items()
                },
            )

            # Apply CFG blending for first num_cfg_samples at t+d using our standard formula
            s_td_cfg = tree_tensor_map(
                lambda cond, uncond: (1 + self_consistency_cfg_strength) * cond
                - self_consistency_cfg_strength * uncond,
                tree_tensor_map(lambda x: x[:num_cfg_samples], s_td_cond),
                s_td_uncond,
            )

            # Combine CFG results with conditional-only results for remaining samples at t+d
            if num_cond_only_samples > 0:
                s_td = tree_tensor_map(
                    lambda cfg, cond: torch.cat([cfg, cond[num_cfg_samples:]], dim=0),
                    s_td_cfg,
                    s_td_cond,
                )
            else:
                # All samples use CFG
                s_td = s_td_cond
                if isinstance(s_td_cond, dict):
                    for modality in self.cfg_modalities:
                        s_td[modality] = s_td_cfg[modality]
                else:
                    s_td = s_td_cfg
        else:
            # All samples use conditional-only (fallback for very small batches)
            s_td = s_td_cond

        # Step 4: Compute self-consistency target as average of two velocities
        s_target = tree_tensor_map(lambda a, b: (a + b).detach() / 2, s_t, s_td)

        return s_target

    def _generate_t_and_d(self, x1):
        """
        Generate t and d together according to shortcut models paper.

        According to the paper: "During training, we first sample d, then sample t only at the discrete
        points for which the shortcut model will be queried, i.e. multiples of d. We train the
        self-consistency objective only at these timesteps."

        This ensures that when d > 0 (self-consistency samples), t is sampled at multiples of d.
        When d = 0 (flow matching samples), t can be sampled normally.
        """
        first_tensor = optree.tree_flatten(x1)[0][0]
        batch_size = first_tensor.shape[0]
        device = first_tensor.device

        # First sample d
        d = self._generate_d(x1)

        # Then sample t based on d
        t = torch.zeros(batch_size, device=device)

        # For flow matching samples (d = 0), sample t normally
        flow_matching_mask = d == 0
        if flow_matching_mask.any():
            num_flow_samples = flow_matching_mask.sum().item()
            t_flow = self.training_time_sampler_fn(
                size=(num_flow_samples,),
                generator=self.random_generator,
            ).to(device)
            t[flow_matching_mask] = t_flow

        # For self-consistency samples (d > 0), sample t at multiples of d
        self_consistency_mask = d > 0
        if self_consistency_mask.any():
            d_nonzero = d[self_consistency_mask]
            # Sample how many multiples of d to use for each sample
            # We want t to be k*d where k is a random integer such that t ∈ [0, 1-d]
            # This ensures t + d ≤ 1
            max_multiples = torch.floor((1.0 - d_nonzero) / d_nonzero).long()
            # Ensure max_multiples is at least 0 to avoid empty range
            max_multiples = torch.clamp(max_multiples, min=0)

            # For each sample, randomly choose k from [0, max_multiples] - vectorized
            # Generate random values [0, 1) for all samples
            random_vals = torch.rand_like(d_nonzero)
            # Scale to [0, max_multiples + 1) and floor to get integers [0, max_multiples]
            k_values = torch.floor(random_vals * (max_multiples.float() + 1))
            # Compute t = k * d for all samples
            t_self_consistency = k_values * d_nonzero

            t[self_consistency_mask] = t_self_consistency

        return t, d

    def loss(self, x1: torch.Tensor, *args_conditionals, **kwargs_conditionals):
        """Compute shortcut model loss with mixed flow matching and self-consistency objectives"""
        t = self._generate_t(x1)
        d = self._generate_d(x1)
        x0 = self._generate_x0(x1)
        x_t = self._generate_xt(x0, x1, t)

        # Determine which samples use flow matching vs  self-consistency
        flow_matching_indices = (
            (d == 0).nonzero(as_tuple=False).squeeze(-1)
        )  # 75% of the time use d=0 (flow matching), 25% use self-consistency
        self_consistency_indices = (d > 0).nonzero(as_tuple=False).squeeze(-1)
        d[d == 0] = torch.rand_like(d[d == 0]) * self.fm_eps_max

        # Clear autocast cache for gradient computation
        torch.clear_autocast_cache()

        # Get model prediction
        s = self.reverse_fn(
            x_t,
            t * self.time_scale,
            *args_conditionals,
            d=2 * d * self.time_scale,
            **kwargs_conditionals,
        )

        # Compute component losses separately by selecting relevant indices
        flow_matching_loss_val = torch.tensor(0.0, device=d.device, dtype=torch.float32)
        self_consistency_loss_val = torch.tensor(0.0, device=d.device, dtype=torch.float32)

        # Flow matching component (for d=0 samples)
        if len(flow_matching_indices) > 0:
            # Select samples where d=0 and compute flow matching target only for these samples
            x0_flow = tree_tensor_map(lambda x: x[flow_matching_indices], x0)
            x1_flow = tree_tensor_map(lambda x: x[flow_matching_indices], x1)
            s_flow = tree_tensor_map(lambda x: x[flow_matching_indices], s)

            # Compute flow matching target only for selected samples
            flow_matching_target = self._generate_target(x0_flow, x1_flow)

            flow_matching_loss = optree.tree_broadcast_map(
                lambda fn, weight, pred, targ: weight * fn(pred, targ),
                self.loss_fn,
                self.loss_weights,
                s_flow,
                flow_matching_target,
            )
            flow_matching_loss_val = sum(optree.tree_flatten(flow_matching_loss)[0])

        # Shortcut self-consistency component (for d>0 samples)
        if len(self_consistency_indices) > 0:
            # Select samples where d>0 and compute self-consistency target only for these samples
            x_t_shortcut = tree_tensor_map(lambda x: x[self_consistency_indices], x_t)
            t_shortcut = t[self_consistency_indices]
            d_shortcut = d[self_consistency_indices]
            s_shortcut = tree_tensor_map(lambda x: x[self_consistency_indices], s)

            # Create conditional arguments for selected samples
            if self.batch_mode:
                args_conditionals_shortcut = args_conditionals
                kwargs_conditionals_shortcut = kwargs_conditionals
            else:
                args_conditionals_shortcut = tuple(
                    (
                        tree_tensor_map(lambda x: x[self_consistency_indices], arg)
                        if torch.is_tensor(arg)
                        else arg
                    )
                    for arg in args_conditionals
                )
                kwargs_conditionals_shortcut = {
                    k: (
                        tree_tensor_map(lambda x: x[self_consistency_indices], v)
                        if torch.is_tensor(v)
                        else v
                    )
                    for k, v in kwargs_conditionals.items()
                }

            # Compute self-consistency target only for selected samples
            self_consistency_target = self.compute_self_consistency_target(
                x_t_shortcut,
                t_shortcut,
                d_shortcut,
                *args_conditionals_shortcut,
                **kwargs_conditionals_shortcut,
            )

            self_consistency_loss = optree.tree_broadcast_map(
                lambda fn, weight, pred, targ: weight * fn(pred, targ),
                self.loss_fn,
                self.loss_weights,
                s_shortcut,
                self_consistency_target,
            )
            self_consistency_loss_val = sum(optree.tree_flatten(self_consistency_loss)[0])

        # Total loss is the sum of both components (linear combination)
        total_loss = flow_matching_loss_val + self.shortcut_loss_weight * self_consistency_loss_val

        # Create detailed loss breakdown
        detail_losses = {
            "flow_matching_loss": flow_matching_loss_val,
            "self_consistency_loss": self_consistency_loss_val,
        }
        return total_loss, detail_losses

    def _prepare_t_and_d(self, steps=None):
        """Prepare time sequence and step size for inference"""
        steps = self.inference_steps if steps is None else steps
        t_seq = np.linspace(0, 1, steps + 1)

        if self.no_shortcut:
            d = 0
        else:
            # Use uniform step size for inference
            d = 1 / steps

        if self.rescale_t:
            t_seq = t_seq / (1 + (self.rescale_t - 1) * (1 - t_seq))

        if self.reversed_timestamp:
            t_seq = 1 - t_seq

        return t_seq, d

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        """Generate samples using shortcut model"""
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq, d = self._prepare_t_and_d()

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            d,
            *args_conditionals,
            **kwargs_conditionals,
        ):

            yield t, x_t, v, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        d,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        """Generate dynamics for ODE solver"""
        t = torch.tensor([t * self.time_scale], device=_get_device(x_t), dtype=torch.float32)
        d = torch.tensor([d * self.time_scale], device=_get_device(x_t), dtype=torch.float32)

        output = self.reverse_fn(x_t, t, *args_conditionals, d=d, **kwargs_conditionals)
        return output

    def generate(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):
        for _, xt, v, _ in self.generate_iter(
            x_shape,
            x_device,
            *args_conditionals,
            **kwargs_conditionals,
        ):

            pass
        return xt


class ShortCut_faster(ShortCut):
    def __init__(
        self,
        no_shortcut=False,
        self_consistency_prob=0.25,
        shortcut_loss_weight=1.0,
        self_consistency_cfg_strength=3.0,
        ratio_cfg_samples_in_self_consistency_target=0.5,
        fm_in_shortcut_target_prob=0.0,
        fm_eps_max=0,
        batch_mode=False,
        cfg_modalities=["shape"],
        **kwargs,
    ):

        super().__init__(**kwargs)

        self.faster_dic = None
        self.current = None
        self.ss_params = None
        self.ss_trace = None

    @staticmethod
    def _tree_rel_l1(current, previous, eps=1e-6):
        """Mean relative L1 over every tensor leaf in a pytree."""
        current_leaves = _pytree.tree_leaves(current)
        previous_leaves = _pytree.tree_leaves(previous)
        values = [
            (a.float() - b.float()).abs().mean() / b.float().abs().mean().clamp_min(eps)
            for a, b in zip(current_leaves, previous_leaves)
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
        ]
        if not values:
            raise ValueError("DiCache probe/output does not contain tensor leaves")
        return torch.stack(values).mean()

    def _probe_model(self):
        """Return the SS DiT wrapper below CFG, if it exposes a partial forward."""
        model = getattr(self.reverse_fn, "backbone", None)
        return model if callable(getattr(model, "forward_probe", None)) else None

    def _full_forward_with_probe(self, x_t, t, d, args_conditionals, kwargs_conditionals):
        """Run one full conditional forward and capture its m-th block output.

        Audit mode must follow the vanilla sampling trajectory.  A forward hook
        obtains the shallow feature from that same full pass, avoiding both a
        cache reuse and an additional probe-only model evaluation.
        """
        block_index = max(
            0, min(self.dicache_probe_depth, len(self.dicache_probe_model.blocks)) - 1
        )
        final_block_index = len(self.dicache_probe_model.blocks) - 1
        captured = {}

        def clone_tree(output):
            return _pytree.tree_map(
                lambda value: value.detach().clone() if isinstance(value, torch.Tensor) else value,
                output,
            )

        def capture_first_probe(_module, _inputs, output):
            # CFG evaluates the conditional branch first; retain only that probe.
            if "probe_hidden" not in captured:
                captured["probe_hidden"] = clone_tree(output)

        def capture_final_hidden(_module, _inputs, output):
            if "final_hidden" not in captured:
                captured["final_hidden"] = clone_tree(output)

        def capture_model_output(_module, _inputs, output):
            # Wrapper's first call is the conditional branch before CFG blending.
            if "conditional_output" not in captured:
                captured["conditional_output"] = clone_tree(output)

        handles = [
            self.dicache_probe_model.blocks[block_index].register_forward_hook(capture_first_probe),
            self.dicache_probe_model.blocks[final_block_index].register_forward_hook(
                capture_final_hidden
            ),
            self.dicache_probe_model.register_forward_hook(capture_model_output),
        ]
        try:
            velocity = self.reverse_fn(x_t, t, *args_conditionals, d=d, **kwargs_conditionals)
        finally:
            for handle in handles:
                handle.remove()
        required = {"probe_hidden", "final_hidden", "conditional_output"}
        if required - captured.keys():
            raise RuntimeError(
                f"DiCache audit missing captures: {sorted(required - captured.keys())}"
            )
        return velocity, captured

    def forward(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):
        self.verbose = os.getenv("FASTSAM3D_VERBOSE") == "1"
        self.quick_eval_mode = bool(self.ss_params.get("ss_quick_eval_mode", True))
        self.dicache_probe_depth = int(self.ss_params.get("ss_dicache_probe_depth", 1))
        self.dicache_threshold = float(self.ss_params.get("ss_dicache_threshold", 0.10))
        self.dicache_dynamic_threshold = bool(
            self.ss_params.get("ss_dicache_dynamic_threshold", True)
        )
        self.dicache_threshold_beta = float(self.ss_params.get("ss_dicache_threshold_beta", 0.5))
        if not 0.0 < self.dicache_threshold_beta <= 1.0:
            raise ValueError("ss_dicache_threshold_beta must be in (0, 1]")
        self.dicache_warmup = int(self.ss_params.get("ss_dicache_warmup", 2))
        self.dicache_audit = bool(self.ss_params.get("ss_dicache_audit", False))
        self.dicache_audit_dir = self.ss_params.get("ss_dicache_audit_dir", "./outputs/ss_audit")
        self.dicache_online_dir = self.ss_params.get(
            "ss_dicache_online_dir", "./outputs/ss_extrapolation_online"
        )
        self.structure_stability = {
            "enabled": bool(self.ss_params.get("ss_structure_stability_enabled", True)),
            "weight": float(self.ss_params.get("ss_structure_stability_weight", 1.0)),
            "occupancy_threshold": float(
                self.ss_params.get("ss_structure_occupancy_threshold", 0.0)
            ),
        }
        if self.structure_stability["weight"] < 0.0:
            raise ValueError("ss_structure_stability_weight must be non-negative")
        if self.structure_stability["enabled"] and getattr(self, "decoder", None) is None:
            raise RuntimeError(
                "SS structure stability requires ss_generator.decoder to be assigned"
            )
        self.ss_structure_prev_occupancy = None
        self.ss_structure_prev_step = None
        self.ss_decoder_benchmark_enabled = bool(
            self.ss_params.get("ss_decoder_benchmark_enabled", False)
        )
        self.ss_decoder_benchmark_mode = str(
            self.ss_params.get("ss_decoder_benchmark_mode", "all_steps")
        )
        if self.ss_decoder_benchmark_mode not in {"all_steps", "full_steps", "cached_steps"}:
            raise ValueError(
                "ss_decoder_benchmark_mode must be one of: all_steps, full_steps, cached_steps"
            )
        self.ss_decoder_benchmark_dir = self.ss_params.get(
            "ss_decoder_benchmark_dir", "./outputs/ss_decoder_benchmark"
        )
        self.ss_decoder_benchmark_records = []
        self.ss_decoder_benchmark_generator_wall_ms = None
        if self.ss_decoder_benchmark_enabled and getattr(self, "decoder", None) is None:
            raise RuntimeError("SS decoder benchmark requires ss_generator.decoder to be assigned")
        self.dicache_damping = {
            "enabled": bool(self.ss_params.get("ss_dicache_damping_enabled", True)),
            "prediction_mode": self.ss_params.get(
                "ss_dicache_prediction_mode",
                (
                    "erde"
                    if self.ss_params.get("ss_dicache_damping_enabled", True)
                    else "naive_extrapolation"
                ),
            ),
            "risk_mode": self.ss_params.get("ss_dicache_risk_mode", "erde"),
            "fixed_damping": float(self.ss_params.get("ss_dicache_fixed_damping", 0.5)),
        }
        self.explicit_full_steps = tuple(
            sorted({int(step) for step in (self.ss_params.get("ss_full_steps") or [])})
        )
        invalid_full_steps = [
            step for step in self.explicit_full_steps if step < 0 or step >= self.inference_steps
        ]
        if invalid_full_steps:
            raise ValueError(
                f"Invalid ss_full_steps {invalid_full_steps}; valid range is 0..{self.inference_steps - 1}"
            )
        self.use_explicit_full_schedule = bool(self.explicit_full_steps)
        if self.use_explicit_full_schedule and self.explicit_full_steps[0] != 0:
            raise ValueError(
                "ss_full_steps must include step 0 so DiCache can initialize its total-residual cache"
            )
        self.dicache_probe_model = self._probe_model() if self.dicache_audit else None
        backbone = getattr(self.reverse_fn, "backbone", None)
        if backbone is None:
            raise RuntimeError("SS block-wise DiCache requires a backbone below reverse_fn")
        self.dicache_probe_depth = max(1, min(self.dicache_probe_depth, backbone.num_blocks))
        if self.dicache_audit and self.dicache_probe_model is None:
            raise RuntimeError(
                "SS audit requires the sparse-structure wrapper with forward_probe()"
            )

        # Direct DiCache only needs the small state below.  The historical
        # Faster/Taylor cache hierarchy is not part of this inference path.
        self.faster_dic = {
            "dicache": {
                "threshold": self.dicache_threshold,
                "current_threshold": self.dicache_threshold,
                "accumulated_error": 0.0,
                "last_probe_delta": None,
                "last_effective_probe_delta": None,
                "last_gamma": None,
                "last_damping_lambda": None,
                "last_damping_factor": None,
                "last_damping_variation": None,
                "last_damping_curvature": None,
                "last_damping_horizon": None,
                "last_variation_risk": None,
                "last_curvature_risk": None,
                "last_damping_risk": None,
                "structure_g_a": 1.0,
                "structure_iou": None,
                "structure_step_change": None,
                "structure_anchor_gap": None,
                "structure": self.structure_stability,
                "damping": self.dicache_damping,
                "branches": {},
            },
        }
        self.current = {"step": 0}
        self.blockwise_runtime = {
            "enabled": not self.dicache_audit,
            "state": self.faster_dic,
            "current": self.current,
            "probe_depth": self.dicache_probe_depth,
        }
        backbone.blockwise_taylor_runtime = self.blockwise_runtime

        if self.dicache_audit:
            # Full-pass-only Figure-3 audit state; absent from normal inference.
            self.dicache_audit_history = {
                "input": [],
                "probe_hidden": [],
                "final_hidden": [],
                "conditional_output": [],
            }
            self.dicache_audit_prev_input = None
            self.dicache_audit_prev_probe = None
            self.dicache_audit_prev_final_hidden = None
            self.dicache_audit_prev_conditional_output = None
        self.ss_trace = {
            "computed": [],
            "skipped": [],
            "records": [],
        }
        if self.ss_decoder_benchmark_enabled and torch.cuda.is_available():
            torch.cuda.synchronize(torch.device(x_device))
        generator_wall_start = time.perf_counter()
        # Residual branches and occupancy maps are only needed while this sample is running.
        try:
            result = self.generate(x_shape, x_device, *args_conditionals, **kwargs_conditionals)
        finally:
            backbone.blockwise_taylor_runtime = None
            self.faster_dic["dicache"]["branches"].clear()
            self.ss_structure_prev_occupancy = None
            if self.dicache_audit:
                self.dicache_audit_prev_input = None
                self.dicache_audit_prev_probe = None
                self.dicache_audit_prev_final_hidden = None
                self.dicache_audit_prev_conditional_output = None
        if self.ss_decoder_benchmark_enabled and torch.cuda.is_available():
            torch.cuda.synchronize(_get_device(result))
        self.ss_decoder_benchmark_generator_wall_ms = (
            time.perf_counter() - generator_wall_start
        ) * 1000.0
        computed = len(self.ss_trace["computed"])
        skipped = len(self.ss_trace["skipped"])
        print(f"[Fast-SAM3Dv2][SS] computed={computed}, cached={skipped}", flush=True)
        if self.dicache_audit:
            self._save_dicache_audit()
        if self.ss_decoder_benchmark_enabled:
            self._save_ss_decoder_benchmark()
        if not self.quick_eval_mode:
            self._save_dicache_online_trace()

        return result

    def _save_dicache_online_trace(self):
        """Persist online-only damping decisions for every SS sampling step."""
        os.makedirs(self.dicache_online_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.dicache_online_dir, f"ss_extrapolation_online_{stamp}.json")
        payload = {
            "mode": "online_damping_trace",
            "probe_depth": self.dicache_probe_depth,
            "structure_stability": self.structure_stability,
            "damping": self.dicache_damping,
            "full_steps_config": list(self.explicit_full_steps),
            "records": self.ss_trace["records"],
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(
            f"[Fast-SAM3Dv2][SS] online damping trace saved | records={len(self.ss_trace['records'])} | path={path}",
            flush=True,
        )

    def _dicache_threshold_at_step(self, step_idx: int) -> float:
        """SpeCa-style exponential threshold, aligned to this sampler's 0→T-1 direction."""
        if not self.dicache_dynamic_threshold or self.inference_steps <= 1:
            return self.dicache_threshold
        remaining_ratio = (self.inference_steps - 1 - step_idx) / (self.inference_steps - 1)
        return self.dicache_threshold * (self.dicache_threshold_beta**remaining_ratio)

    def _should_benchmark_ss_decoder(self, step_type: str) -> bool:
        if not self.ss_decoder_benchmark_enabled:
            return False
        if self.ss_decoder_benchmark_mode == "all_steps":
            return True
        if self.ss_decoder_benchmark_mode == "full_steps":
            return step_type == "full"
        return step_type != "full"

    @torch.no_grad()
    def _update_structure_stability(self, x_t, velocity, normalized_t: float, step_idx: int):
        """Update the anchor-wise structural gain from decoded endpoint occupancy.

        Only full DiT steps enter this path.  The symmetric voxel flips are
        represented by Jaccard change, then converted to an equivalent
        per-step change so a longer anchor interval does not inflate g_a by
        construction.  The resulting gain scales future shallow-probe errors.
        """
        if not self.structure_stability["enabled"] or self.current.get("type") != "full":
            return None
        # With a three-step warmup, step 0 cannot produce a useful IoU and its
        # gain is not consumed by steps 1 or 2.  The last two warmup anchors are
        # sufficient to initialize the first structure-aware cache decision.
        first_useful_anchor = max(0, self.dicache_warmup - 2)
        if self.ss_structure_prev_occupancy is None and step_idx < first_useful_anchor:
            return None
        # A structure gain computed at the terminal step has no future cache
        # decision that can consume it, so avoid the decoder entirely.
        if step_idx >= self.inference_steps - 1:
            return None

        shape = x_t["shape"] if isinstance(x_t, dict) else x_t
        shape_velocity = velocity["shape"] if isinstance(velocity, dict) else velocity
        if shape.ndim != 3 or shape.shape[-2:] != (4096, 8):
            raise RuntimeError(f"Expected SS shape latent [B, 4096, 8], got {tuple(shape.shape)}")

        remaining_time = max(0.0, 1.0 - float(normalized_t))
        endpoint_latent = shape + remaining_time * shape_velocity
        decoder_input = (
            endpoint_latent.permute(0, 2, 1)
            .contiguous()
            .view(endpoint_latent.shape[0], 8, 16, 16, 16)
        )
        decoded_logits = self.decoder(decoder_input)
        occupancy = decoded_logits > self.structure_stability["occupancy_threshold"]

        previous = self.ss_structure_prev_occupancy
        if previous is None:
            anchor_gap = None
            structure_iou = None
            step_change = 0.0
            g_a = 1.0
        else:
            anchor_gap = max(1, int(step_idx) - int(self.ss_structure_prev_step))
            intersection = torch.logical_and(occupancy, previous).sum(dtype=torch.float32)
            union = torch.logical_or(occupancy, previous).sum(dtype=torch.float32)
            iou_tensor = torch.where(
                union > 0.0, intersection / union.clamp_min(1.0), torch.ones_like(union)
            )
            structure_iou = float(iou_tensor.item())
            # If S is the anchor-to-anchor IoU over k steps, S**(1/k) is
            # its equivalent per-step stability.  One minus it is change.
            step_change = 1.0 - max(0.0, min(1.0, structure_iou)) ** (1.0 / anchor_gap)
            g_a = 1.0 + self.structure_stability["weight"] * step_change

        self.ss_structure_prev_occupancy = occupancy.detach()
        self.ss_structure_prev_step = int(step_idx)
        dicache = self.faster_dic["dicache"]
        dicache["structure_g_a"] = float(g_a)
        dicache["structure_iou"] = structure_iou
        dicache["structure_step_change"] = float(step_change)
        dicache["structure_anchor_gap"] = anchor_gap

        record = {
            "g_a": float(g_a),
            "iou": structure_iou,
            "step_change": float(step_change),
            "anchor_gap": anchor_gap,
        }
        del decoded_logits, decoder_input, endpoint_latent
        return record

    @torch.no_grad()
    def _benchmark_ss_decoder(self, x_t, velocity, normalized_t: float, step_idx: int):
        """Measure the exact cost of adding SS decoding inside a denoising step.

        CUDA work is synchronized on both boundaries.  CUDA events separately
        report endpoint-latent preparation and decoder execution, while wall
        time captures the real blocking overhead a topology-based scheduler
        would add before it can make a CPU-visible refresh decision.
        """
        step_type = str(self.current.get("type", "unknown"))
        if not self._should_benchmark_ss_decoder(step_type):
            return None

        shape = x_t["shape"] if isinstance(x_t, dict) else x_t
        shape_velocity = velocity["shape"] if isinstance(velocity, dict) else velocity
        if not isinstance(shape, torch.Tensor) or not shape.is_cuda:
            raise RuntimeError("SS decoder benchmark requires CUDA shape latents")
        if shape.ndim != 3 or shape.shape[-2:] != (4096, 8):
            raise RuntimeError(f"Expected SS shape latent [B, 4096, 8], got {tuple(shape.shape)}")

        device = shape.device
        torch.cuda.synchronize(device)
        total_start = torch.cuda.Event(enable_timing=True)
        decoder_start = torch.cuda.Event(enable_timing=True)
        decoder_end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()

        total_start.record()
        remaining_time = max(0.0, 1.0 - float(normalized_t))
        endpoint_latent = shape + remaining_time * shape_velocity
        decoder_input = (
            endpoint_latent.permute(0, 2, 1)
            .contiguous()
            .view(endpoint_latent.shape[0], 8, 16, 16, 16)
        )
        decoder_start.record()
        decoded_logits = self.decoder(decoder_input)
        decoder_end.record()
        decoder_end.synchronize()

        wall_ms = (time.perf_counter() - wall_start) * 1000.0
        prep_cuda_ms = total_start.elapsed_time(decoder_start)
        decoder_cuda_ms = decoder_start.elapsed_time(decoder_end)
        total_cuda_ms = total_start.elapsed_time(decoder_end)
        record = {
            "step": int(step_idx),
            "step_type": step_type,
            "t": float(normalized_t),
            "is_first_call": not self.ss_decoder_benchmark_records,
            "prep_cuda_ms": float(prep_cuda_ms),
            "decoder_cuda_ms": float(decoder_cuda_ms),
            "total_cuda_ms": float(total_cuda_ms),
            "blocking_wall_ms": float(wall_ms),
            "output_shape": list(decoded_logits.shape),
        }
        self.ss_decoder_benchmark_records.append(record)
        print(
            "[Fast-SAM3Dv2][SS-Decoder-Bench] "
            f"step={step_idx:02d} type={step_type} t={normalized_t:.4f} | "
            f"prep_cuda={prep_cuda_ms:.3f} ms | decoder_cuda={decoder_cuda_ms:.3f} ms | "
            f"total_cuda={total_cuda_ms:.3f} ms | blocking_wall={wall_ms:.3f} ms",
            flush=True,
        )
        del decoded_logits, decoder_input, endpoint_latent
        return record

    @staticmethod
    def _timing_stats(values):
        values = [float(value) for value in values]
        if not values:
            return {"count": 0, "total_ms": 0.0, "mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0}
        ordered = sorted(values)
        p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
        return {
            "count": len(values),
            "total_ms": float(sum(values)),
            "mean_ms": float(statistics.fmean(values)),
            "median_ms": float(statistics.median(values)),
            "p95_ms": float(ordered[p95_index]),
            "min_ms": float(ordered[0]),
            "max_ms": float(ordered[-1]),
        }

    def _save_ss_decoder_benchmark(self):
        records = self.ss_decoder_benchmark_records
        if not records:
            print("[Fast-SAM3Dv2][SS-Decoder-Bench] no decoder calls matched the selected mode")
            return

        cuda_stats = self._timing_stats(record["total_cuda_ms"] for record in records)
        decoder_stats = self._timing_stats(record["decoder_cuda_ms"] for record in records)
        wall_stats = self._timing_stats(record["blocking_wall_ms"] for record in records)
        measured_generator_ms = float(self.ss_decoder_benchmark_generator_wall_ms or 0.0)
        estimated_without_decoder_ms = max(measured_generator_ms - wall_stats["total_ms"], 0.0)
        overhead_vs_estimated_baseline_pct = (
            100.0 * wall_stats["total_ms"] / estimated_without_decoder_ms
            if estimated_without_decoder_ms > 0.0
            else None
        )
        payload = {
            "mode": self.ss_decoder_benchmark_mode,
            "inference_steps": int(self.inference_steps),
            "measurement": {
                "cuda_synchronized": True,
                "includes_endpoint_latent_construction": True,
                "artificial_warmup_calls": 0,
                "first_call_reported_separately": True,
            },
            "records": records,
            "summary": {
                "total_cuda": cuda_stats,
                "decoder_cuda": decoder_stats,
                "blocking_wall": wall_stats,
                "generator_with_benchmark_wall_ms": measured_generator_ms,
                "estimated_generator_without_decoder_ms": estimated_without_decoder_ms,
                "estimated_overhead_vs_baseline_pct": overhead_vs_estimated_baseline_pct,
            },
        }
        os.makedirs(self.ss_decoder_benchmark_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(
            self.ss_decoder_benchmark_dir,
            f"ss_decoder_benchmark_{self.ss_decoder_benchmark_mode}_{stamp}.json",
        )
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        overhead_text = (
            "NA"
            if overhead_vs_estimated_baseline_pct is None
            else f"{overhead_vs_estimated_baseline_pct:.3f}%"
        )
        print(
            "[Fast-SAM3Dv2][SS-Decoder-Bench] summary | "
            f"calls={wall_stats['count']} | first_call={records[0]['blocking_wall_ms']:.3f} ms | "
            f"decoder_cuda_mean={decoder_stats['mean_ms']:.3f} ms | "
            f"decoder_cuda_median={decoder_stats['median_ms']:.3f} ms | "
            f"blocking_total={wall_stats['total_ms']:.3f} ms | "
            f"generator_total={measured_generator_ms:.3f} ms | "
            f"estimated_overhead={overhead_text} | path={path}",
            flush=True,
        )

    def _save_dicache_audit(self):
        """Write the full-pass DiCache validation trace as JSON."""
        history = self.dicache_audit_history
        if not history["final_hidden"]:
            print("[Fast-SAM3Dv2][SS] Skipping audit with fewer than two steps.")
            return
        os.makedirs(self.dicache_audit_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = os.path.join(self.dicache_audit_dir, f"ss_dicache_figure3_{stamp}")
        with open(prefix + ".json", "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
        print(f"[Fast-SAM3Dv2][SS] DiCache audit saved to {prefix}.json")

    def generate(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):
        for _, xt, v, _ in self.generate_iter(
            x_shape,
            x_device,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            pass
        return xt

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq, d = self._prepare_t_and_d()

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            d,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, v, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        d,
        *args_conditionals,
        **kwargs_conditionals,
    ):

        normalized_t = float(t)
        t = torch.tensor([t * self.time_scale], device=_get_device(x_t), dtype=torch.float32)
        d = torch.tensor([d * self.time_scale], device=_get_device(x_t), dtype=torch.float32)

        step_idx = int(self.current["step"])
        self.current["time_value"] = normalized_t
        dicache = self.faster_dic["dicache"]
        structure_g_a_used = float(dicache.get("structure_g_a", 1.0))
        audit_features = probe_feature = None
        probe_scheduled = False
        self.current.pop("dicache_reason", None)
        self.faster_dic["dicache"]["last_gamma"] = None
        self.faster_dic["dicache"]["last_damping_lambda"] = None
        self.faster_dic["dicache"]["last_damping_factor"] = None
        self.faster_dic["dicache"]["last_damping_variation"] = None
        self.faster_dic["dicache"]["last_damping_curvature"] = None
        self.faster_dic["dicache"]["last_damping_horizon"] = None
        self.faster_dic["dicache"]["last_variation_risk"] = None
        self.faster_dic["dicache"]["last_curvature_risk"] = None
        self.faster_dic["dicache"]["last_damping_risk"] = None
        self.faster_dic["dicache"]["last_effective_probe_delta"] = None
        self.faster_dic["dicache"]["current_threshold"] = self._dicache_threshold_at_step(step_idx)
        if self.dicache_audit:
            self.current["type"] = "full"
            reason = "audit_full_baseline"
        elif self.use_explicit_full_schedule and step_idx in self.explicit_full_steps:
            self.current["type"] = "full"
            self.faster_dic["dicache"]["accumulated_error"] = 0.0
            reason = "preset_full_step"
        elif self.use_explicit_full_schedule:
            # An explicit schedule owns the refresh decision.  We still run
            # the shallow probe to drive DCTA alignment, but it cannot cause
            # an additional threshold refresh.
            self.current["type"] = "faster"
            reason = "preset_cache_step"
        elif step_idx < self.dicache_warmup:
            self.current["type"] = "full"
            reason = "warmup_full"
        else:
            # First run the DiCache shallow prefix.  The m-th hidden feature
            # then decides whether the remaining blocks are exact or forecast.
            self.current["type"] = "probe"
            reason = "probe_pending"
            probe_scheduled = True

        if self.current["type"] == "full":
            if self.dicache_audit:
                v, audit_features = self._full_forward_with_probe(
                    x_t, t, d, args_conditionals, kwargs_conditionals
                )
                probe_feature = audit_features["probe_hidden"]
            else:
                # Every block and the output head are real on a refresh step.
                v = self.reverse_fn(x_t, t, *args_conditionals, d=d, **kwargs_conditionals)
            self.ss_trace["computed"].append(step_idx)
        else:
            # This remains a full wrapper call: it executes blocks [0, m),
            # then DiCache either resumes the remaining blocks or directly
            # reconstructs the final hidden from its cached total residual.
            # project_output always maps that final hidden to velocity.
            v = self.reverse_fn(x_t, t, *args_conditionals, d=d, **kwargs_conditionals)
            if self.current["type"] == "full":
                self.ss_trace["computed"].append(step_idx)
            else:
                self.ss_trace["skipped"].append(step_idx)

        if probe_scheduled:
            reason = self.current.get("dicache_reason", reason)

        decoder_benchmark_record = self._benchmark_ss_decoder(x_t, v, normalized_t, step_idx)
        structure_record = self._update_structure_stability(x_t, v, normalized_t, step_idx)

        if self.dicache_audit:
            # Audit mode forces should_compute=True, hence x_t, v, and the hook
            # feature all originate from a pure full-computation baseline.
            if self.dicache_audit_prev_final_hidden is not None:
                self.dicache_audit_history["input"].append(
                    float(self._tree_rel_l1(x_t, self.dicache_audit_prev_input).cpu())
                )
                self.dicache_audit_history["probe_hidden"].append(
                    float(self._tree_rel_l1(probe_feature, self.dicache_audit_prev_probe).cpu())
                )
                self.dicache_audit_history["final_hidden"].append(
                    float(
                        self._tree_rel_l1(
                            audit_features["final_hidden"], self.dicache_audit_prev_final_hidden
                        ).cpu()
                    )
                )
                self.dicache_audit_history["conditional_output"].append(
                    float(
                        self._tree_rel_l1(
                            audit_features["conditional_output"],
                            self.dicache_audit_prev_conditional_output,
                        ).cpu()
                    )
                )
            self.dicache_audit_prev_input = x_t
            self.dicache_audit_prev_probe = probe_feature
            self.dicache_audit_prev_final_hidden = audit_features["final_hidden"]
            self.dicache_audit_prev_conditional_output = audit_features["conditional_output"]

        if self.verbose:
            print(
                f"[Fast-SAM3Dv2][SS] step={step_idx}, type={self.current['type']}, reason={reason}",
                flush=True,
            )
        if self.quick_eval_mode:
            self.current["step"] += 1
            return v

        record = {
            "step": step_idx,
            "type": self.current["type"],
            "reason": reason,
            "t": float(t.item()),
            "d": float(d.item()),
        }
        probe_delta = dicache["last_probe_delta"] if not self.dicache_audit else None
        effective_probe_delta = (
            dicache["last_effective_probe_delta"] if not self.dicache_audit else None
        )
        accumulated_error = dicache["accumulated_error"] if not self.dicache_audit else None
        record["probe_delta"] = probe_delta
        record["effective_probe_delta"] = effective_probe_delta
        record["accumulated_error"] = accumulated_error
        record["threshold"] = dicache["current_threshold"]
        record["probe_curvature"] = (
            dicache["branches"].get("conditional", {}).get("last_probe_curvature")
        )
        record["damping_variation"] = dicache.get("last_damping_variation")
        record["damping_curvature"] = dicache.get("last_damping_curvature")
        record["damping_horizon"] = dicache.get("last_damping_horizon")
        record["gamma"] = dicache.get("last_gamma")
        record["damping_lambda"] = dicache.get("last_damping_lambda")
        record["damping_factor"] = dicache.get("last_damping_factor")
        record["voxel_structure_iou"] = dicache.get("structure_iou")
        record["voxel_structure_risk"] = dicache.get("structure_step_change")
        record["structure_anchor_gap"] = dicache.get("structure_anchor_gap")
        record["variation_risk"] = dicache.get("last_variation_risk")
        record["curvature_risk"] = dicache.get("last_curvature_risk")
        record["damping_risk"] = dicache.get("last_damping_risk")
        record["structure_g_a_used"] = structure_g_a_used
        record["structure_g_a"] = dicache.get("structure_g_a", 1.0)
        if structure_record is not None:
            record["structure_anchor"] = structure_record
        if decoder_benchmark_record is not None:
            record["decoder_benchmark"] = {
                key: decoder_benchmark_record[key]
                for key in ("prep_cuda_ms", "decoder_cuda_ms", "total_cuda_ms", "blocking_wall_ms")
            }
        self.ss_trace["records"].append(record)
        self.current["step"] += 1
        return v


class ShortCut_easy(ShortCut):
    def __init__(
        self,
        no_shortcut=False,
        self_consistency_prob=0.25,
        shortcut_loss_weight=1.0,
        self_consistency_cfg_strength=3.0,
        ratio_cfg_samples_in_self_consistency_target=0.5,
        fm_in_shortcut_target_prob=0.0,
        fm_eps_max=0,
        batch_mode=False,
        cfg_modalities=["shape"],
        **kwargs,
    ):

        super().__init__(**kwargs)

        solver_method = "euler_easy_ss"
        solver_kwargs = {}
        solver_kwargs.setdefault("thresh", 2.0)
        solver_kwargs.setdefault("ret_steps", 4)
        self._solver_method, self._solver = self._get_solver(solver_method, solver_kwargs)

        self.decoder = None

    def forward(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):

        result = self.generate(
            x_shape,
            x_device,
            *args_conditionals,
            **kwargs_conditionals,
        )

        self.k_map = self._solver.k_map.squeeze(0)

        return result

    def generate(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):
        for _, xt, v, _ in self.generate_iter(
            x_shape,
            x_device,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            pass
        return xt

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        """Generate samples using shortcut model"""
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq, d = self._prepare_t_and_d()

        self.k_map = None

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            d,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, v, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        d,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        """Generate dynamics for ODE solver"""
        t = torch.tensor([t * self.time_scale], device=_get_device(x_t), dtype=torch.float32)
        d = torch.tensor([d * self.time_scale], device=_get_device(x_t), dtype=torch.float32)

        v = self.reverse_fn(x_t, t, *args_conditionals, d=d, **kwargs_conditionals)
        return v


class ShortCut_taylorseer(ShortCut):
    def __init__(
        self,
        no_shortcut=False,
        self_consistency_prob=0.25,
        shortcut_loss_weight=1.0,
        self_consistency_cfg_strength=3.0,
        ratio_cfg_samples_in_self_consistency_target=0.5,
        fm_in_shortcut_target_prob=0.0,
        fm_eps_max=0,
        batch_mode=False,
        cfg_modalities=["shape"],
        **kwargs,
    ):

        super().__init__(**kwargs)

        self.decoder = None
        self.taylor_dic, self.current = taylor_init(self.inference_steps)

        self.k_map_shape = None
        self.prev_v_true = None
        self.prev_v = None

    def forward(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):

        self.taylor_dic, self.current = taylor_init(self.inference_steps)
        result = self.generate(
            x_shape,
            x_device,
            *args_conditionals,
            **kwargs_conditionals,
        )

        return result

    def generate(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):
        for _, xt, v, _ in self.generate_iter(
            x_shape,
            x_device,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            pass
        print(
            f"[Fast-SAM3Dv2][SS Taylor] computed={len(self.current['activated_steps'])}/{self.current['step']}"
        )
        return xt

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        """Generate samples using shortcut model"""
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq, d = self._prepare_t_and_d()

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            d,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, v, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        d,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        """Generate dynamics for ODE solver"""
        t = torch.tensor([t * self.time_scale], device=_get_device(x_t), dtype=torch.float32)
        d = torch.tensor([d * self.time_scale], device=_get_device(x_t), dtype=torch.float32)

        taylor_cal_type(self.taylor_dic, self.current)
        self.current["stream"] = "final"
        self.current["layer"] = "final"
        self.current["module"] = "final"
        taylor_cache_init(self.taylor_dic, self.current)

        v = {}

        if self.current["type"] == "full":
            v = self.reverse_fn(x_t, t, *args_conditionals, d=d, **kwargs_conditionals)

            if self.prev_v_true is not None:
                prev_v_shape = self.prev_v_true["shape"]

                if prev_v_shape is not None:
                    v_shape = v["shape"]
                    v_shape = torch.norm(v_shape, p=2, dim=2, keepdim=True)
                    accel_shape = self.normalize_map(
                        torch.norm(v_shape - prev_v_shape, p=2, dim=2, keepdim=True)
                    )
                    accel_weight = getattr(self, "ACCELERATION_WEIGHT", 0.3)
                    current_k_map_shape = (accel_weight * accel_shape) + (
                        (1.0 - accel_weight) * v_shape
                    )

                    if self.k_map_shape is None:
                        self.k_map_shape = current_k_map_shape
                    else:
                        self.k_map_shape = 0.8 * self.k_map_shape + 0.2 * current_k_map_shape

            self.prev_v_true = v
            self.prev_v = v

            derivative_approximation(self.taylor_dic, self.current, v)

        elif self.current["type"] == "taylor":
            v = taylor_formula(self.taylor_dic, self.current, self.prev_v_true)
            self.prev_v = v

        self.current["step"] += 1
        return v

    def normalize_map(self, m):
        m_min = m.min()
        m_max = m.max()
        return (m - m_min) / (m_max - m_min + 1e-6)
