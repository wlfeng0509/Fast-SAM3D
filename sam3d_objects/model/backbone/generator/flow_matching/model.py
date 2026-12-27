# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import Callable, Sequence, Union
import torch
from functools import partial
import optree
import math

from sam3d_objects.acceleration.taylor_slat import (
    derivative_approximation,
    taylor_cal_type,
    taylor_cache_init,
    taylor_formula,
    taylor_init,
)
from sam3d_objects.acceleration.tokens.leader import TokenLeader
from sam3d_objects.acceleration.tokens.config import parse_token_args
from sam3d_objects.acceleration.tokens.selection import AdvancedStabilityTracker
from sam3d_objects.model.backbone.generator.base import Base
from sam3d_objects.data.utils import right_broadcasting
from sam3d_objects.data.utils import tree_tensor_map, tree_reduce_unique
from sam3d_objects.model.backbone.generator.flow_matching.solver import (
    ODESolver,
    Euler,
    Euler_faster_slat,
    Euler_easy_ss,
    Euler_easy_slat,
    Midpoint,
    RungeKutta4,
    gradient,
    SDE,
)

# default sampler in flow matching
uniform_sampler = torch.rand


# https://arxiv.org/pdf/2403.03206
def lognorm_sampler(mean=0.0, std=1.0, **kwargs):
    logit = torch.randn(**kwargs) * std + mean
    return torch.nn.functional.sigmoid(logit)


# for backwards compatibility; please do not use this
def rev_lognorm_sampler(mean=0.0, std=1.0, **kwargs):
    logit = torch.randn(**kwargs) * std + mean
    return 1 - torch.nn.functional.sigmoid(logit)


# https://arxiv.org/pdf/2210.02747
class FlowMatching(Base):
    SOLVER_METHODS = {
        "euler": Euler,
        "euler_faster_slat": Euler_faster_slat,
        "euler_easy_slat": Euler_easy_slat,
        "euler_easy_ss": Euler_easy_ss,
        "midpoint": Midpoint,
        "rk4": RungeKutta4,
        "sde": SDE,
    }

    def __init__(
        self,
        reverse_fn: Callable,
        sigma_min: float = 0.0,
        inference_steps: int = 100,
        time_scale: float = 1000.0,  # scale [0,1]-time before passing to `reverse_fn`
        training_time_sampler_fn: Callable = partial(
            lognorm_sampler,
            mean=0,
            std=1,
        ),
        reversed_timestamp=False,
        rescale_t=1.0,
        loss_fn=partial(torch.nn.functional.mse_loss, reduction="mean"),
        loss_weights=1.0,
        solver_method: Union[str, ODESolver] = "euler",
        solver_kwargs: dict = {},
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.reverse_fn = reverse_fn
        self.sigma_min = sigma_min
        self.inference_steps = inference_steps
        self.time_scale = time_scale
        self.training_time_sampler_fn = training_time_sampler_fn
        self.reversed_timestamp = reversed_timestamp
        self.rescale_t = rescale_t
        self.loss_fn = loss_fn
        self.loss_weights = loss_weights
        self._solver_method, self._solver = self._get_solver(solver_method, solver_kwargs)

    def _get_solver(self, solver_method, solver_kwargs):
        if solver_method in FlowMatching.SOLVER_METHODS:
            solver = FlowMatching.SOLVER_METHODS[solver_method](**solver_kwargs)
        elif isinstance(solver_method, ODESolver):
            solver = solver_method
            solver_method = f"custom[{solver.__class__.__name__}]"
        else:
            raise ValueError(
                f"Invalid solver `{solver_method}`, should be in {set(self.SOLVER_METHODS.keys())} or an ODESolver instance"
            )
        return solver_method, solver

    def _generate_noise_tensor(self, x_shape, x_device):
        return torch.randn(
            x_shape,
            device=x_device,
        )

    def _generate_noise(self, x_shape, x_device):
        def is_shape(maybe_shape):
            return isinstance(maybe_shape, Sequence) and all(
                (isinstance(s, int) and s >= 0) for s in maybe_shape
            )

        return optree.tree_map(
            partial(self._generate_noise_tensor, x_device=x_device),
            x_shape,
            is_leaf=is_shape,
            none_is_leaf=False,
        )

    def _generate_x0_tensor(self, x1: torch.Tensor):
        x0 = self._generate_noise_tensor(x1.shape, x1.device)
        return x0

    def _generate_xt_tensor(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
        # equation (22)
        tb = right_broadcasting(t.to(x1.device), x1)
        x_t = (1 - (1 - self.sigma_min) * tb) * x0 + tb * x1

        return x_t

    def _generate_target_tensor(self, x0: torch.Tensor, x1: torch.Tensor):
        # equation (23)
        target = x1 - (1 - self.sigma_min) * x0

        return target

    def _generate_x0(self, x1):
        return tree_tensor_map(self._generate_x0_tensor, x1)

    def _generate_xt(self, x0, x1, t):
        return tree_tensor_map(
            partial(self._generate_xt_tensor, t=t),
            x0,
            x1,
        )

    def _generate_target(self, x0, x1):
        return tree_tensor_map(
            self._generate_target_tensor,
            x0,
            x1,
        )

    def _generate_t(self, x1):
        first_tensor = optree.tree_flatten(x1)[0][0]
        batch_size = first_tensor.shape[0]
        device = first_tensor.device

        t = self.training_time_sampler_fn(
            size=(batch_size,),
            generator=self.random_generator,
        ).to(device)

        return t

    def loss(self, x1: torch.Tensor, *args_conditionals, **kwargs_conditionals):
        t = self._generate_t(x1)
        x0 = self._generate_x0(x1)
        x_t = self._generate_xt(x0, x1, t)
        target = self._generate_target(x0, x1)

        prediction = self.reverse_fn(
            x_t,
            t * self.time_scale,
            *args_conditionals,
            **kwargs_conditionals,
        )

        # broadcast & and compute loss
        loss = optree.tree_broadcast_map(
            lambda fn, weight, pred, targ: weight * fn(pred, targ),
            self.loss_fn,
            self.loss_weights,
            prediction,
            target,
        )

        total_loss = sum(optree.tree_flatten(loss)[0])

        # Create detailed loss breakdown
        detail_losses = {
            "flow_matching_loss": total_loss,
        }
        if isinstance(loss, dict):
            detail_losses.update(loss)
        return total_loss, detail_losses

    def _prepare_t(self, steps=None):

        steps = self.inference_steps if steps is None else steps
        t_seq = torch.linspace(0, 1, steps + 1)

        if self.rescale_t:
            t_seq = t_seq / (1 + (self.rescale_t - 1) * (1 - t_seq))

        if self.reversed_timestamp:
            t_seq = 1 - t_seq

        return t_seq

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        *args_conditionals,
        **kwargs_conditionals,
    ):

        output = self.reverse_fn(
            x_t, t * self.time_scale, *args_conditionals, **kwargs_conditionals
        )
        return output

    def _log_p0(self, x0):
        x0 = self._tree_flatten(x0)
        inside_exp = -(x0**2).sum(dim=1) / 2
        return inside_exp - math.log(2 * math.pi) / 2 * x0.shape[1]

    def log_likelihood(
        self,
        x1,
        solver=None,
        steps=None,
        z_samples=1,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        device = tree_reduce_unique(lambda tensor: tensor.device, x1)
        t_seq = self._prepare_t(steps).to(device)
        t_seq = 1 - t_seq  # from x1 to x0
        solver = self._solver if solver is None else self._get_solver(solver)[1]

        x_0 = solver.solve(
            partial(self._log_likelihood_dynamics, device=device, z_samples=z_samples),
            {"x": x1, "log_p": 0.0},
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        )

        log_p1 = x_0["log_p"] + self._log_p0(x_0["x"])

        return log_p1

    def _log_likelihood_dynamics(
        self,
        state,
        t,
        device,
        z_samples,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        t = torch.tensor([t * self.time_scale], device=device, dtype=torch.float32)
        x_t = state["x"]

        with torch.set_grad_enabled(True):
            tree_tensor_map(lambda x,: x.requires_grad_(True), x_t)
            velocity = self.reverse_fn(
                x_t,
                t,
                *args_conditionals,
                **kwargs_conditionals,
            )

            # compute the divergence estimate
            div = self._compute_hutchinson_divergence(velocity, x_t, z_samples)

        tree_tensor_map(lambda x,: x.requires_grad_(False), x_t)
        velocity = tree_tensor_map(lambda x: x.detach(), velocity)

        return {"x": velocity, "log_p": div.detach()}

    def _tree_flatten(self, tree):
        flat_x = tree_tensor_map(lambda x: x.flatten(start_dim=1), tree)
        flat_x, _ = optree.tree_flatten(
            flat_x,
            is_leaf=lambda x: isinstance(x, torch.Tensor),
        )
        flat_x = torch.cat(flat_x, dim=1)
        return flat_x

    def _compute_hutchinson_divergence(self, velocity, x_t, z_samples):
        flat_velocity = self._tree_flatten(velocity)
        flat_velocity = flat_velocity.unsqueeze(-1)

        z = torch.randn(
            flat_velocity.shape[:-1] + (z_samples,),
            dtype=flat_velocity.dtype,
            device=flat_velocity.device,
        )
        z = z < 0
        z = z * 2.0 - 1.0
        z = z / math.sqrt(z_samples)

        # compute Hutchinson divergence estimator E[z^T D_x(vt) z] = E[D_x(z^T vt) z)]
        vt_dot_z = torch.einsum("ijk,ijk->ik", flat_velocity, z)
        grad_vt_dot_z = [
            gradient(vt_dot_z[..., i], x_t, create_graph=(z_samples > 1)) for i in range(z_samples)
        ]
        grad_vt_dot_z = [self._tree_flatten(g) for g in grad_vt_dot_z]
        grad_vt_dot_z = torch.stack(grad_vt_dot_z, dim=-1)
        div = torch.einsum("ijk,ijk->i", grad_vt_dot_z, z)
        return div


def _get_device(x):
    device = tree_reduce_unique(lambda tensor: tensor.device, x)
    return device


class ConditionalFlowMatching(FlowMatching):
    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)

        noise_override = None
        if "noise_override" in kwargs_conditionals:
            noise_override = kwargs_conditionals["noise_override"]
            del kwargs_conditionals["noise_override"]
            if noise_override is not None:
                if type(x_0) == dict:
                    x_0.update(noise_override)
                else:
                    x_0 = noise_override

        for x_t, t in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            if noise_override is not None:
                if type(noise_override) == dict:
                    x_t.update(noise_override)
                else:
                    x_t = noise_override
            yield t, x_t, ()


class FlowMatching_faster(FlowMatching):

    def __init__(
        self,
        reverse_fn,
        thresh=1.0,
        ret_steps=2,
        solver_method="euler_faster_slat",
        solver_kwargs=None,
        **kwargs,
    ):

        if solver_kwargs is None:
            solver_kwargs = {}

        self.LEADER = TokenLeader()
        self.stability_tracker = AdvancedStabilityTracker()
        self.args = parse_token_args()
        self.coords_scores = None
        self.map_tokens = None

        self.slat_params = None

        super().__init__(
            reverse_fn=reverse_fn,
            solver_method=solver_method,
            solver_kwargs=solver_kwargs,
            **kwargs,
        )

    def _init_token_state(self, x_t_shape, device, args, model):
        self.LEADER.set_parameters(args)
        if hasattr(model, "dtype"):
            self.model_dtype = model.dtype
        elif hasattr(model, "parameters"):
            try:
                self.model_dtype = next(model.parameters()).dtype
            except StopIteration:
                pass

        if (self.slat_params or {}).get("slat_token_cache_enabled", False):
            self.stability_tracker.reset(
                device=device, num_tokens=x_t_shape[1], latent_channels=x_t_shape[2]
            )
            self.stability_tracker.coords_scores = self.coords_scores

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)
        slat_params = self.slat_params or {}
        self._solver.thresh = slat_params.get("slat_thresh", self._solver.thresh)
        self._solver.ret_steps = slat_params.get("slat_warmup", self._solver.ret_steps)
        self._solver.step_cache_enabled = slat_params.get("slat_step_cache_enabled", True)
        self._solver.step_cache_mode = slat_params.get("slat_step_cache_mode", "last")
        self._solver.fixed_damping = float(slat_params.get("slat_fixed_damping", 0.5))
        self._solver.risk_mode = slat_params.get("slat_risk_mode", "erde")
        self._solver.force_compute_steps = slat_params.get("slat_force_compute_steps", [])
        self._solver.token_cache_enabled = slat_params.get("slat_token_cache_enabled", False)
        self._solver.carving_ratio = (
            slat_params.get("slat_token_ratio", self._solver.carving_ratio)
            if self._solver.token_cache_enabled
            else 0.0
        )
        sparse_attention_config = {
            "enabled": slat_params.get("slat_sparse_attention_enabled", False),
            "mode": "fft_random_block",
            "block_size": slat_params.get("slat_sparse_block_size", 128),
            "physical_reorder_once": slat_params.get("slat_sparse_physical_reorder_once", True),
            "block_score_aggregation": slat_params.get(
                "slat_sparse_block_score_aggregation", "rms_energy"
            ),
            "global_candidate_blocks": slat_params.get(
                "slat_sparse_global_candidate_blocks", "all"
            ),
            "global_sampling": slat_params.get("slat_sparse_global_sampling", "rank_linear"),
            "local_blocks_per_query": slat_params.get("slat_sparse_local_blocks_per_query", 1),
            "global_blocks_per_query": slat_params.get("slat_sparse_global_blocks_per_query", 1),
            "random_seed": slat_params.get("slat_sparse_random_seed", 0),
            "dynamic_block_size": {
                "enabled": slat_params.get("slat_sparse_dynamic_block_size_enabled", True),
                "target_density": slat_params.get("slat_sparse_dynamic_target_density", 0.22),
                "max_density": slat_params.get("slat_sparse_dynamic_max_density", 0.30),
                "min_block_size": slat_params.get("slat_sparse_dynamic_min_block_size", 64),
                "max_block_size": slat_params.get("slat_sparse_dynamic_max_block_size", 256),
                "block_alignment": slat_params.get("slat_sparse_dynamic_block_alignment", 16),
                "min_num_blocks": slat_params.get("slat_sparse_dynamic_min_num_blocks", 4),
                "max_num_blocks": slat_params.get("slat_sparse_dynamic_max_num_blocks", 32),
                "min_average_kv_tokens": slat_params.get(
                    "slat_sparse_dynamic_min_average_kv_tokens", 128
                ),
                "dense_fallback_tokens": slat_params.get(
                    "slat_sparse_dynamic_dense_fallback_tokens", 256
                ),
            },
            "token_stats": {
                "enabled": slat_params.get("slat_sparse_token_stats_enabled", False),
                "output_path": slat_params.get(
                    "slat_sparse_token_stats_output_path",
                    "./outputs/slat_attention_token_stats.jsonl",
                ),
            },
            "block_visualization": {
                "enabled": slat_params.get("slat_sparse_block_visualization_enabled", False),
                "output_dir": slat_params.get(
                    "slat_sparse_block_visualization_output_dir",
                    "./outputs/slat_block_visualization",
                ),
                "write_html": slat_params.get("slat_sparse_block_visualization_write_html", True),
                "write_json": slat_params.get("slat_sparse_block_visualization_write_json", True),
            },
        }
        kwargs_conditionals = dict(kwargs_conditionals)
        kwargs_conditionals["sparse_attention_config"] = sparse_attention_config
        kwargs_conditionals["sparse_attention_coords_scores"] = self.coords_scores

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            self.LEADER,
            self.stability_tracker,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        *args_conditionals,
        **kwargs_conditionals,
    ):

        output = self.reverse_fn(
            x_t, t * self.time_scale, *args_conditionals, **kwargs_conditionals
        )
        return output

    def generate(self, x_shape, x_device, *args_conditionals, **kwargs_conditionals):
        self._init_token_state(x_shape, x_device, self.args, self.reverse_fn)
        try:
            return super().generate(x_shape, x_device, *args_conditionals, **kwargs_conditionals)
        finally:
            self.stability_tracker.coords_scores = None
            self.stability_tracker.cached_streak_counter = None
            self.stability_tracker.prev_pred_v = None


class FlowMatching_easy(FlowMatching):
    """SLaT flow matching with the Easy residual solver."""

    def __init__(
        self,
        reverse_fn,
        thresh=1.0,
        ret_steps=2,
        solver_method="euler_easy_slat",
        solver_kwargs=None,
        **kwargs,
    ):

        if solver_kwargs is None:
            solver_kwargs = {}

        solver_kwargs.setdefault("thresh", 2.5)
        solver_kwargs.setdefault("ret_steps", 2)

        super().__init__(
            reverse_fn=reverse_fn,
            solver_method=solver_method,
            solver_kwargs=solver_kwargs,
            **kwargs,
        )

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        *args_conditionals,
        **kwargs_conditionals,
    ):

        return self.reverse_fn(x_t, t * self.time_scale, *args_conditionals, **kwargs_conditionals)


class FlowMatching_taylorseer(FlowMatching):
    """SLaT flow matching with TaylorSeer extrapolation."""

    def __init__(self, reverse_fn, solver_method="euler", solver_kwargs=None, **kwargs):

        super().__init__(reverse_fn=reverse_fn, solver_method=solver_method, **kwargs)
        self.taylor_dic, self.current = taylor_init(self.inference_steps)

    def generate_iter(
        self,
        x_shape,
        x_device,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        x_0 = self._generate_noise(x_shape, x_device)
        t_seq = self._prepare_t().to(x_device)
        self.taylor_dic, self.current = taylor_init(self.inference_steps)

        for x_t, t, v in self._solver.solve_iter(
            self._generate_dynamics,
            x_0,
            t_seq,
            *args_conditionals,
            **kwargs_conditionals,
        ):
            yield t, x_t, ()

    def _generate_dynamics(
        self,
        x_t,
        t,
        *args_conditionals,
        **kwargs_conditionals,
    ):
        taylor_cal_type(self.taylor_dic, self.current)
        self.current["stream"] = "final"
        self.current["layer"] = "final"
        self.current["module"] = "final"
        taylor_cache_init(self.taylor_dic, self.current)

        if self.current["type"] == "full":
            v = self.reverse_fn(x_t, t * self.time_scale, *args_conditionals, **kwargs_conditionals)
            derivative_approximation(self.taylor_dic, self.current, v)

        elif self.current["type"] == "taylor":
            v = taylor_formula(self.taylor_dic, self.current)

        self.current["step"] += 1
        return v
