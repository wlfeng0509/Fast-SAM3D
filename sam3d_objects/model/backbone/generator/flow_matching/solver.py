# Copyright (c) Meta Platforms, Inc. and affiliates.
import os

import numpy as np
import optree
import torch

from sam3d_objects.acceleration.step_cache import faster_cal_type, faster_init
from sam3d_objects.data.utils import tree_tensor_map
from ..damping import unified_damping


def linear_approximation_step(x_t, dt, velocity):

    x_tp1 = tree_tensor_map(lambda x, v: x + v * dt, x_t, velocity)
    return x_tp1


def gradient(output, x, create_graph: bool = False):
    tensors, pyspec = optree.tree_flatten(x, is_leaf=lambda x: isinstance(x, torch.Tensor))
    grad_outputs = [torch.ones_like(output).detach() for _ in tensors]
    grads = torch.autograd.grad(
        output,
        tensors,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
    )
    return optree.tree_unflatten(pyspec, grads)


class ODESolver:
    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        raise NotImplementedError

    def solve_iter(self, dynamics_fn, x_init, times, *args, **kwargs):
        x_t = x_init
        for t0, t1 in zip(times[:-1], times[1:]):
            dt = t1 - t0
            x_t, v = self.step(dynamics_fn, x_t, t0, dt, *args, **kwargs)
            yield x_t, t0, v

    def solve(self, dynamics_fn, x_init, times, *args, **kwargs):
        for (
            x_t,
            _,
            _,
        ) in self.solve_iter(dynamics_fn, x_init, times, *args, **kwargs):
            pass
        return x_t


# https://en.wikipedia.org/wiki/Euler_method
class Euler(ODESolver):
    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):

        velocity = dynamics_fn(x_t, t, *args, **kwargs)
        x_tp1 = linear_approximation_step(x_t, dt, velocity)
        return x_tp1, velocity


# https://arxiv.org/abs/2505.05470
class SDE(ODESolver):
    def __init__(self, **kwargs):
        super().__init__()
        self.sde_strength = kwargs.get("sde_strength", 0.1)

    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        velocity = dynamics_fn(x_t, t, *args, **kwargs)
        sigma = torch.as_tensor(1 - t)
        dt = torch.as_tensor(dt, device=sigma.device)
        denominator = (1 - sigma).clamp(min=dt.abs())
        std_dev_t = torch.sqrt(sigma / denominator) * self.sde_strength
        # Cancel sigma before division so a reversed schedule can start at t=1.
        correction = self.sde_strength**2 / (2 * denominator)

        def compute_mean(x, v):
            drift_term = x * (correction * dt)
            velocity_term = v * (1 + correction * (1 - sigma)) * dt
            return x + drift_term + velocity_term

        prev_sample_mean = tree_tensor_map(compute_mean, x_t, velocity)

        # Generate noise and compute final sample using tree_tensor_map
        def add_noise(mean_val):
            variance_noise = torch.randn_like(mean_val)
            return mean_val + std_dev_t * torch.sqrt(dt.abs()) * variance_noise

        prev_sample = tree_tensor_map(add_noise, prev_sample_mean)

        return prev_sample, velocity


# https://en.wikipedia.org/wiki/Midpoint_method
class Midpoint(ODESolver):
    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        half_dt = 0.5 * dt

        x_mid, _ = Euler.step(self, dynamics_fn, x_t, t, half_dt, *args, **kwargs)

        velocity_mid = dynamics_fn(x_mid, t + half_dt, *args, **kwargs)
        x_tp1 = linear_approximation_step(x_t, dt, velocity_mid)
        return x_tp1, velocity_mid


# https://en.wikipedia.org/wiki/Runge%E2%80%93Kutta_methods
class RungeKutta4(ODESolver):

    def k1(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        return dynamics_fn(x_t, t, *args, **kwargs)

    def k2(self, dynamics_fn, x_t, t, dt, k1, *args, **kwargs):
        x_k1 = linear_approximation_step(x_t, dt * 0.5, k1)
        return dynamics_fn(x_k1, t + dt * 0.5, *args, **kwargs)

    def k3(self, dynamics_fn, x_t, t, dt, k2, *args, **kwargs):
        x_k2 = linear_approximation_step(x_t, dt * 0.5, k2)
        return dynamics_fn(x_k2, t + dt * 0.5, *args, **kwargs)

    def k4(self, dynamics_fn, x_t, t, dt, k3, *args, **kwargs):
        x_k3 = linear_approximation_step(x_t, dt, k3)
        return dynamics_fn(x_k3, t + dt, *args, **kwargs)

    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        k1 = self.k1(dynamics_fn, x_t, t, dt, *args, **kwargs)
        k2 = self.k2(dynamics_fn, x_t, t, dt, k1, *args, **kwargs)
        k3 = self.k3(dynamics_fn, x_t, t, dt, k2, *args, **kwargs)
        k4 = self.k4(dynamics_fn, x_t, t, dt, k3, *args, **kwargs)

        def compute_velocity(k1, k2, k3, k4):
            return (k1 + 2 * k2 + 2 * k3 + k4) / 6

        velocity_k = tree_tensor_map(compute_velocity, k1, k2, k3, k4)
        x_tp1 = linear_approximation_step(x_t, dt, velocity_k)
        return x_tp1, velocity_k


class Euler_faster_slat(ODESolver):
    def __init__(self, thresh=0.0, dir_weight=0.5, ret_steps=1, full_steps=25, carving_ratio=0.0):

        super().__init__()
        self.thresh = thresh
        self.dir_weight = dir_weight
        self.ret_steps = ret_steps
        self.full_steps = full_steps
        self.carving_ratio = carving_ratio
        self.step_cache_enabled = True
        self.step_cache_mode = "last"
        self.fixed_damping = 0.5
        self.risk_mode = "erde"
        self.force_compute_steps = []
        self.token_cache_enabled = False
        self._force_compute_steps = frozenset()

        self.verbose = False
        self.faster_dic = None
        self.current = None
        self.slat_trace = None

    @staticmethod
    def _new_damped_predict_state():
        """State updated only by real full-denoiser evaluations."""
        return {
            "anchor_count": 0,
            "last_full_time": None,
            "last_full_velocity": None,
            "last_full_slope": None,
            "last_full_interval": None,
            "variation": None,
            "curvature": None,
            "last_lambda": None,
            "last_risk": None,
            "last_horizon": None,
            "last_alpha": None,
            "last_damping": None,
            "prediction_mode": None,
            "risk_mode": None,
        }

    @staticmethod
    def _update_damped_predict_anchor(state, velocity, time_value, eps=1e-6):
        """Update first/second-order statistics from a true full step only."""
        current_velocity = velocity.detach()
        last_velocity = state["last_full_velocity"]
        last_time = state["last_full_time"]
        if last_velocity is not None:
            interval = float(time_value) - float(last_time)
            if abs(interval) <= eps:
                raise RuntimeError("SLaT damped_predict received duplicate full-step timestamps")
            delta_velocity = current_velocity - last_velocity
            current_slope = delta_velocity / interval
            last_slope = state["last_full_slope"]
            reductions = [
                delta_velocity.float().abs().mean(),
                current_velocity.float().abs().mean(),
                last_velocity.float().abs().mean(),
            ]
            if last_slope is not None:
                reductions.extend(
                    [
                        (current_slope.float() - last_slope.float()).abs().mean(),
                        current_slope.float().abs().mean(),
                        last_slope.float().abs().mean(),
                    ]
                )
            values = torch.stack(reductions).detach().cpu().tolist()
            state["variation"] = values[0] / max(values[1] + values[2], eps)
            state["curvature"] = (
                values[3] / max(values[4] + values[5], eps) if last_slope is not None else None
            )
            state["last_full_slope"] = current_slope.detach()
            state["last_full_interval"] = interval

        state["last_full_velocity"] = current_velocity
        state["last_full_time"] = float(time_value)
        state["anchor_count"] += 1
        state["last_lambda"] = None
        state["last_risk"] = None
        state["last_horizon"] = None
        state["last_alpha"] = None
        state["last_damping"] = None
        state["prediction_mode"] = None
        state["risk_mode"] = None

    @staticmethod
    def _damped_predict_velocity(
        state,
        time_value,
        prediction_mode="erde",
        risk_mode="erde",
        fixed_damping=0.5,
        eps=1e-6,
    ):
        """Interpolate from exact last reuse toward first-order extrapolation.

        q = (t - t_j) / (t_j - t_{j-1})
        slope_j = (v_j - v_{j-1}) / (t_j - t_{j-1})
        rho = |q| * ||v_j-v_{j-1}||_1 / (||v_j||_1+||v_{j-1}||_1+eps)
        curvature = ||slope_j-slope_{j-1}||_1
                    / (||slope_j||_1+||slope_{j-1}||_1+eps)
        lambda = 1 / (1 + rho + |q|^2 * curvature)
        v_hat = v_j + lambda * (t-t_j) * slope_j
        """
        last_velocity = state["last_full_velocity"]
        if last_velocity is None:
            raise RuntimeError("SLaT damped_predict requires an earlier full compute step.")
        slope = state["last_full_slope"]
        interval = state["last_full_interval"]
        if slope is None or interval is None:
            # One anchor contains no direction information, so the safe
            # variable-order fallback is exact last-velocity reuse.
            state["last_lambda"] = 0.0
            state["last_risk"] = None
            state["last_horizon"] = None
            state["last_alpha"] = 0.0
            state["last_damping"] = 1.0
            state["prediction_mode"] = prediction_mode
            state["risk_mode"] = risk_mode
            return last_velocity

        delta_time = float(time_value) - float(state["last_full_time"])
        q = delta_time / float(interval)
        horizon = abs(q)
        variation = float(state["variation"] or 0.0)
        curvature = float(state["curvature"] or 0.0)
        damping_lambda, risk_components = unified_damping(
            variation,
            curvature,
            horizon,
            prediction_mode=prediction_mode,
            risk_mode=risk_mode,
            fixed_damping=fixed_damping,
        )
        risk = risk_components["total_risk"]
        alpha = damping_lambda * delta_time
        velocity = torch.add(last_velocity, slope, alpha=alpha)
        state["last_lambda"] = damping_lambda
        state["last_risk"] = risk
        state["last_horizon"] = horizon
        state["last_alpha"] = alpha
        state["last_damping"] = risk_components["damping"]
        state["prediction_mode"] = risk_components["prediction_mode"]
        state["risk_mode"] = risk_components["risk_mode"]
        return velocity

    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):

        step_idx = int(self.current["step"])
        if not self.step_cache_enabled:
            should_calc = True
            self.current["type"] = "full"
            self.current["reason"] = "step_cache_disabled"
            self.current["current_error"] = None
            self.current["accumulated_error"] = 0
        elif self._force_compute_steps:
            should_calc = step_idx in self._force_compute_steps
            self.current["type"] = "full" if should_calc else "faster"
            self.current["reason"] = (
                "force_compute_step" if should_calc else "not_in_force_compute_steps"
            )
            self.current["current_error"] = None
            self.current["accumulated_error"] = 0
            if should_calc:
                self.faster_dic["cache"]["error"] = 0
                self.faster_dic["faster_counter"] = 0
                self.current.setdefault("activated_steps", []).append(step_idx)
            else:
                self.faster_dic["faster_counter"] += 1
        else:
            should_calc = faster_cal_type(self.faster_dic, self.current, x_t)
        token_cached = 0
        token_updated = 0
        token_total = int(x_t.shape[1]) if len(x_t.shape) > 1 else 0
        if should_calc:
            if (
                self.token_cache_enabled
                and self.current["is_token_active"]
                and self.current["use_token"]
            ):
                coords_scores = self.stability_tracker.coords_scores
                self.current["cached_indices"], self.current["fast_update_indices"] = (
                    self.stability_tracker.update_and_select_combined(
                        self.faster_dic["cache"]["prev_v"],
                        self.current["num_to_skip"],
                        t=0,
                        coords_scores=coords_scores,
                        spatial_weight=0.3,
                    )
                )
                token_cached = (
                    int(self.current["cached_indices"].numel())
                    if self.current["cached_indices"] is not None
                    else 0
                )
                token_updated = (
                    int(self.current["fast_update_indices"].numel())
                    if self.current["fast_update_indices"] is not None
                    else 0
                )

                step_args_list = list(args)
                x_input = (
                    x_t[:, self.current["fast_update_indices"], :]
                    if self.current["is_token_active"]
                    else x_t
                )

                if len(step_args_list) > 1:
                    full_coords = self.full_coords_backup
                    idx_np = self.current["fast_update_indices"].detach().cpu().numpy()
                    cropped_coords = full_coords[idx_np].astype(np.int32)
                    step_args_list[1] = cropped_coords

                step_args = tuple(step_args_list)
                step_kwargs = dict(kwargs)
                sparse_scores = step_kwargs.get("sparse_attention_coords_scores")
                if sparse_scores is not None:
                    sparse_scores = torch.as_tensor(sparse_scores)
                    score_indices = self.current["fast_update_indices"].to(
                        device=sparse_scores.device
                    )
                    step_kwargs["sparse_attention_coords_scores"] = sparse_scores.index_select(
                        0, score_indices
                    )
                velocity = dynamics_fn(x_input, t, *step_args, **step_kwargs)

            else:

                velocity = dynamics_fn(x_t, t, *args, **kwargs)

            if (
                self.token_cache_enabled
                and self.current["is_token_active"]
                and self.current["use_token"]
            ):
                final_v_tokens = self.faster_dic["cache"]["prev_v"].clone()
                final_v_tokens[:, self.current["fast_update_indices"], :] = velocity.to(
                    final_v_tokens.dtype
                )
                velocity = final_v_tokens

            if self.step_cache_enabled and self.step_cache_mode in {
                "reuse",
                "naive_extrapolation",
                "fixed_damp",
                "erde",
            }:
                self._update_damped_predict_anchor(
                    self.faster_dic["damped_predict"],
                    velocity,
                    self.current["time_value"],
                )

            prev_x = self.faster_dic["cache"]["prev_x"]
            prev_prev_x = self.faster_dic["cache"]["prev_prev_x"]
            prev_v = self.faster_dic["cache"]["prev_v"]
            k = self.faster_dic["cache"]["k"]

            if prev_x is not None and prev_prev_x is not None:
                output_change = (velocity - prev_v).abs().mean()
                prev_input_change = (prev_x - prev_prev_x).abs().mean() + 1e-8
                current_k = output_change / prev_input_change

                if k is None:
                    self.faster_dic["cache"]["k"] = current_k
                else:
                    self.faster_dic["cache"]["k"] = 0.7 * k + 0.3 * current_k

            if prev_x is not None:
                self.faster_dic["cache"]["prev_prev_x"] = prev_x
            self.faster_dic["cache"]["prev_x"] = x_t.detach().clone()
            self.faster_dic["cache"]["prev_v"] = velocity.detach().clone()
            if self.step_cache_mode == "predicet":
                self.faster_dic["cache"]["easy"] = velocity - x_t
        else:
            if self.step_cache_mode == "reuse":
                velocity = self.faster_dic["cache"]["prev_v"]
                if velocity is None:
                    raise RuntimeError(
                        "SLaT last-velocity reuse requires an earlier full compute step."
                    )
            elif self.step_cache_mode == "predicet":
                velocity = x_t + self.faster_dic["cache"]["easy"]
            else:
                velocity = self._damped_predict_velocity(
                    self.faster_dic["damped_predict"],
                    self.current["time_value"],
                    prediction_mode=self.step_cache_mode,
                    risk_mode=self.risk_mode,
                    fixed_damping=self.fixed_damping,
                )

            self.faster_dic["cache"]["prev_x"] = x_t.detach().clone()
            self.faster_dic["cache"]["prev_v"] = velocity.detach().clone()

        x_tp1 = linear_approximation_step(x_t, dt, velocity)
        if should_calc:
            self.slat_trace["computed"].append(step_idx)
        else:
            self.slat_trace["skipped"].append(step_idx)

        record = {
            "step": step_idx,
            "type": self.current["type"],
            "reason": self.current.get("reason"),
            "current_error": self.current.get("current_error"),
            "accumulated_error": self.current.get("accumulated_error"),
            "token_active": bool(self.current.get("is_token_active", False)),
            "token_reason": self.current.get("token_reason"),
            "token_requested_skip": int(self.current.get("num_to_skip") or 0),
            "token_cached": token_cached,
            "token_updated": token_updated,
            "token_total": token_total,
        }
        damped_state = self.faster_dic["damped_predict"]
        record["damping_anchor_count"] = int(damped_state["anchor_count"])
        record["damping_variation"] = damped_state["variation"]
        record["damping_curvature"] = damped_state["curvature"]
        record["damping_horizon"] = damped_state["last_horizon"]
        record["damping_risk"] = damped_state["last_risk"]
        record["damping_lambda"] = damped_state["last_lambda"]
        record["damping_alpha"] = damped_state["last_alpha"]
        record["damping_factor"] = damped_state["last_damping"]
        record["prediction_mode"] = self.step_cache_mode
        record["risk_mode"] = self.risk_mode
        self.slat_trace["records"].append(record)
        self.slat_trace["token_cached_total"] += token_cached
        self.slat_trace["token_updated_total"] += token_updated

        if self.verbose:
            print(
                f"[Fast-SAM3Dv2][SLaT] step={step_idx}, type={record['type']}, "
                f"reason={record['reason']}, token_cached={token_cached}/{token_total}",
                flush=True,
            )
        self.current["step"] += 1

        return x_tp1, velocity

    def solve_iter(self, dynamics_fn, x_init, times, LEADER, stability_tracker, *args, **kwargs):

        self.faster_dic, self.current = faster_init(self.full_steps)
        mode_aliases = {
            "predicet": "predicet",
            "predict": "predicet",
            "reuse": "reuse",
            "last": "reuse",
            "naive_extrapolation": "naive_extrapolation",
            "naive": "naive_extrapolation",
            "fixed_damp": "fixed_damp",
            "fixed": "fixed_damp",
            "erde": "erde",
            "damped_predict": "erde",
            "damped": "erde",
        }
        try:
            self.step_cache_mode = mode_aliases[str(self.step_cache_mode).lower()]
        except KeyError as exc:
            raise ValueError(
                "slat_step_cache_mode must be one of: reuse, "
                "naive_extrapolation, fixed_damp, erde."
            ) from exc
        try:
            force_compute_steps = [int(step) for step in (self.force_compute_steps or [])]
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "slat_force_compute_steps must be a list of integer step indices."
            ) from exc
        invalid_steps = [
            step for step in force_compute_steps if step < 0 or step >= self.full_steps
        ]
        if invalid_steps:
            raise ValueError(
                f"slat_force_compute_steps contains invalid indices {invalid_steps}; "
                f"valid range is 0 to {self.full_steps - 1}."
            )
        # Disabling step cache is authoritative: compute every denoising step
        # even when a forced schedule remains in the configuration.
        self._force_compute_steps = (
            frozenset(force_compute_steps) if self.step_cache_enabled else frozenset()
        )
        if self._force_compute_steps and 0 not in self._force_compute_steps:
            raise ValueError(
                "slat_force_compute_steps must include step 0 for last-velocity reuse."
            )
        self.verbose = os.getenv("FASTSAM3D_VERBOSE") == "1"
        self.faster_dic["faster_enabled"] = self.step_cache_enabled
        self.faster_dic["thresh"] = self.thresh
        self.faster_dic["dir_weight"] = self.dir_weight
        self.faster_dic["first_enhance"] = self.ret_steps
        self.faster_dic["damped_predict"] = self._new_damped_predict_state()
        self.slat_trace = {
            "computed": [],
            "skipped": [],
            "records": [],
            "token_cached_total": 0,
            "token_updated_total": 0,
        }

        self.LEADER = LEADER
        self.stability_tracker = stability_tracker
        if not self.token_cache_enabled:
            self.current["use_token"] = False

        self.full_coords_backup = args[1] if len(args) > 1 else None

        N = x_init.shape[1]
        LEADER.total_tokens = N
        LEADER.schedule_is_set = True

        if isinstance(times, torch.Tensor):
            time_values = times.detach().float().cpu().tolist()
        else:
            time_values = [float(value) for value in times]

        x_t = x_init
        try:
            for step_index, (t0, t1) in enumerate(zip(times[:-1], times[1:])):

                cache = self.faster_dic["cache"]
                self.current["is_token_active"] = False
                self.current["num_to_skip"] = 0
                self.current["token_reason"] = "token_disabled"
                current_step = LEADER.current_step

                if not self.current["use_token"]:
                    self.current["token_reason"] = "token_cache_disabled"
                elif cache["prev_v"] is None:
                    self.current["token_reason"] = "missing_prev_velocity"
                elif current_step < LEADER.full_sampling_steps:
                    self.current["token_reason"] = "token_warmup"
                else:
                    self.current["num_to_skip"] = int(self.carving_ratio * N)
                    if self.current["num_to_skip"] > 0 and self.current["num_to_skip"] < N:
                        self.current["is_token_active"] = True
                        self.current["token_reason"] = "stable_token_cache_enabled"
                    elif self.current["num_to_skip"] <= 0:
                        self.current["token_reason"] = "token_ratio_zero"
                    else:
                        self.current["token_reason"] = "token_ratio_requests_all_tokens"

                dt = t1 - t0
                self.current["time_value"] = time_values[step_index]
                x_t, v = self.step(dynamics_fn, x_t, t0, dt, *args, **kwargs)

                LEADER.increase_step()
                yield x_t, t0, v

        finally:
            # Keep the scalar trace but allow the last denoising states to be reclaimed.
            self.faster_dic["cache"].clear()
            self.faster_dic["damped_predict"].clear()
            self.full_coords_backup = None
            self.current["cached_indices"] = None
            self.current["fast_update_indices"] = None

        computed = len(self.slat_trace["computed"])
        skipped = len(self.slat_trace["skipped"])
        print(f"[Fast-SAM3Dv2][SLaT] computed={computed}, cached={skipped}, tokens={N}", flush=True)


class Euler_easy_slat(ODESolver):
    def __init__(self, thresh=0.10, ret_steps=3, full_steps=25):
        """Cache velocity residuals after ret_steps until accumulated error reaches thresh."""
        super().__init__()
        self.thresh = thresh
        self.ret_steps = ret_steps
        self.full_steps = full_steps

        self.accumulated_error = 0.0
        self.k = None
        self.prev_x = None
        self.prev_v = None
        self.prev_prev_x = None
        self.cache = None

        self.skipped_steps = 0
        self.total_steps_run = 0

        self.calc_steps_list = []

    def reset_state(self):
        self.accumulated_error = 0.0
        self.k = None
        self.prev_x = None
        self.prev_v = None
        self.prev_prev_x = None
        self.cache = None
        self.skipped_steps = 0
        self.total_steps_run = 0
        self.calc_steps_list = []

    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        self.total_steps_run += 1
        current_step_idx = self.total_steps_run - 1

        should_calc = True
        cutoff_steps = self.full_steps - 1

        if current_step_idx < self.ret_steps or current_step_idx >= cutoff_steps:
            should_calc = True
            self.accumulated_error = 0
        else:

            if self.prev_x is not None and self.prev_v is not None:

                input_change = (x_t - self.prev_x).abs().mean()

                if self.k is not None:

                    output_norm = self.prev_v.abs().mean() + 1e-6

                    pred_change = self.k * (input_change / output_norm)
                    self.accumulated_error += pred_change

                    if self.accumulated_error < self.thresh:
                        should_calc = False
                    else:
                        should_calc = True
                        self.accumulated_error = 0
                else:
                    should_calc = True

            else:
                should_calc = True

        if should_calc:

            velocity = dynamics_fn(x_t, t, *args, **kwargs)
            self.calc_steps_list.append(current_step_idx)

            if self.prev_v is not None and self.prev_x is not None:

                output_change = (velocity - self.prev_v).abs().mean()

                if self.prev_prev_x is not None:
                    prev_input_change = (self.prev_x - self.prev_prev_x).abs().mean() + 1e-8

                    current_k = output_change / prev_input_change

                    if self.k is None:
                        self.k = current_k
                    else:
                        self.k = 0.5 * self.k + 0.5 * current_k

            self.prev_prev_x = self.prev_x
            self.prev_x = x_t.detach().clone()
            self.prev_v = velocity.detach().clone()

            self.cache = velocity - x_t

        else:

            self.skipped_steps += 1

            velocity = x_t + self.cache

            self.prev_x = x_t.detach().clone()
            self.prev_v = velocity.detach().clone()

        x_tp1 = linear_approximation_step(x_t, dt, velocity)

        return x_tp1, velocity

    def solve_iter(self, dynamics_fn, x_init, times, *args, **kwargs):
        self.reset_state()
        self.full_steps = len(times)

        x_t = x_init
        for t0, t1 in zip(times[:-1], times[1:]):
            dt = t1 - t0

            x_t, v = self.step(dynamics_fn, x_t, t0, dt, *args, **kwargs)
            yield x_t, t0, v

        real_runs = self.total_steps_run - self.skipped_steps
        print(f"[Fast-SAM3Dv2][SLaT Easy] computed={real_runs}, cached={self.skipped_steps}")


class Euler_easy_ss(ODESolver):

    def __init__(self, thresh=1.0, ret_steps=6, full_steps=25):
        """Apply the error threshold jointly across sparse structure and pose features."""
        super().__init__()
        self.thresh = thresh
        self.ret_steps = ret_steps
        self.full_steps = full_steps

        self.accumulated_error = 1.5
        self.k = None
        self.k_map = None

        self.prev_x = None
        self.prev_v = None
        self.prev_prev_x = None

        self.easy_cache = {}

        self.skipped_step_indices = []

        self.current = {"step": 0, "activated_steps": []}

    def reset_state(self):
        self.accumulated_error = 0.0
        self.k = None
        self.k_map = None

        self.prev_x = None
        self.prev_v = None
        self.prev_prev_x = None

        self.easy_cache = {}

        self.skipped_step_indices = []
        self.current = {"step": 0, "activated_steps": []}

    def _compute_dict_diff_mean(self, d1, d2):
        """Mean absolute change with equal weight per modality."""
        diffs = []

        for k in d1.keys():
            diff = (d1[k] - d2[k]).abs().mean()
            diffs.append(diff)
        return torch.stack(diffs).mean()

    def _compute_dict_norm_mean(self, d):
        """Mean absolute value with equal weight per modality."""
        norms = []
        for v in d.values():
            norms.append(v.abs().mean())
        return torch.stack(norms).mean()

    def _dict_clone(self, d):
        return {k: v.detach().clone() for k, v in d.items()}

    def compute_dict_diff(self, d1, d2):

        return {k: d1[k] - d2[k] for k in d1.keys()}

    def compute_dict_add(self, d1, d2):

        return {k: d1[k] + d2[k] for k in d1.keys()}

    def step(self, dynamics_fn, x_t, t, dt, *args, **kwargs):
        current_step_idx = self.current.get("step", 0)

        should_calc = True
        cutoff_steps = self.full_steps - 1

        if current_step_idx < self.ret_steps or current_step_idx >= cutoff_steps:
            should_calc = True
            self.accumulated_error = 0
        else:
            if self.prev_x is not None and self.prev_v is not None:
                input_change = self._compute_dict_diff_mean(x_t, self.prev_x)
                if self.k is not None:
                    output_norm = self._compute_dict_norm_mean(self.prev_v) + 1e-6
                    pred_change = self.k * (input_change / output_norm)

                    self.accumulated_error += pred_change

                    if self.accumulated_error >= self.thresh:

                        should_calc = True
                        self.accumulated_error = 0
                    else:
                        should_calc = False

                else:
                    should_calc = True
                    self.accumulated_error = 0
            else:
                should_calc = True
                self.accumulated_error = 0

        if should_calc:
            velocity = dynamics_fn(x_t, t, *args, **kwargs)

            if self.prev_v is not None and self.prev_prev_x is not None:

                output_change = self._compute_dict_diff_mean(velocity, self.prev_v) + 1e-8

                prev_input_change = (
                    self._compute_dict_diff_mean(self.prev_x, self.prev_prev_x) + 1e-8
                )

                current_k = output_change / prev_input_change

                self.k = current_k if self.k is None else 0.7 * self.k + 0.3 * current_k

            # Combine normalized velocity and acceleration to track per-token importance.
            if "shape" in velocity:
                curr_v = velocity["shape"]

                l2_scores = torch.norm(curr_v, p=2, dim=2, keepdim=True)

                if self.prev_v is not None and "shape" in self.prev_v:
                    prev_v = self.prev_v["shape"]
                    accel_scores = torch.norm(curr_v - prev_v, p=2, dim=2, keepdim=True)
                else:
                    accel_scores = torch.zeros_like(l2_scores)

                def normalize_map(m):
                    m_min = m.min()
                    m_max = m.max()
                    return (m - m_min) / (m_max - m_min + 1e-6)

                l2_norm_map = normalize_map(l2_scores)
                accel_norm_map = normalize_map(accel_scores)

                accel_weight = getattr(self, "ACCELERATION_WEIGHT", 0.7)

                current_k_map = (accel_weight * accel_norm_map) + (
                    (1.0 - accel_weight) * l2_norm_map
                )

                if self.k_map is None:
                    self.k_map = current_k_map
                else:

                    self.k_map = 0.9 * self.k_map + 0.1 * current_k_map

            self.prev_prev_x = self.prev_x
            self.prev_x = self._dict_clone(x_t)
            self.prev_v = self._dict_clone(velocity)

            self.easy_cache = self.compute_dict_diff(velocity, x_t)

            # derivative_approximation_end(self.cache_dic, self.current, velocity)
            self.current["activated_steps"].append(self.current["step"])

        else:

            velocity = self.compute_dict_add(x_t, self.easy_cache)

            self.skipped_step_indices.append(current_step_idx)
            self.prev_x = self._dict_clone(x_t)
            self.prev_v = self._dict_clone(velocity)

        self.current["step"] += 1

        x_tp1 = linear_approximation_step(x_t, dt, velocity)
        return x_tp1, velocity

    def solve_iter(self, dynamics_fn, x_init, times, *args, **kwargs):
        self.reset_state()
        self.full_steps = len(times)

        x_t = x_init

        for t0, t1 in zip(times[:-1], times[1:]):
            dt = t1 - t0
            x_t, v = self.step(dynamics_fn, x_t, t0, dt, *args, **kwargs)
            yield x_t, t0, v

        cached = len(self.skipped_step_indices)
        computed = self.current["step"] - cached
        print(f"[Fast-SAM3Dv2][SS Easy] computed={computed}, cached={cached}")
