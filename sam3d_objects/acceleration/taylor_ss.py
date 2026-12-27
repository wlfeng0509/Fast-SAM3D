import torch
import math
from typing import Dict, Union


_LAYOUT_FEATURE_KEYS = frozenset(
    {
        "6drotation_normalized",
        "scale",
        "translation",
        "translation_scale",
    }
)


def _clone_feature_tree(feature: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Detach a residual feature so the inference cache holds no graph."""
    return {name: value.detach() for name, value in feature.items()}


def _hermite_polynomial(x: float, order: int) -> float:
    if order == 0:
        return 1.0
    if order == 1:
        return 2.0 * x
    previous, current = 1.0, 2.0 * x
    for index in range(2, order + 1):
        previous, current = current, 2.0 * x * current - 2.0 * (index - 1) * previous
    return current


def _forecast_coefficient(distance: int, order: int, predictor: str, sigma: float) -> float:
    if predictor == "taylor":
        return distance**order / math.factorial(order)
    if predictor == "hicache":
        return sigma**order * _hermite_polynomial(sigma * distance, order) / math.factorial(order)
    raise ValueError(f"Unsupported block predictor: {predictor!r}")


def cache_layer_residual(
    runtime: Dict, block_idx: int, layer_name: str, feature: Dict[str, torch.Tensor]
):
    """Cache one expensive DiT branch residual, separated by CFG branch/block."""
    current, state = runtime["current"], runtime["state"]
    namespace = runtime.get("namespace", "conditional")
    layers = state.setdefault("block_cache", {}).setdefault(namespace, {}).setdefault(block_idx, {})
    previous = layers.get(layer_name)
    step = current["step"]
    distance = max(1, step - previous["step"]) if previous else 1
    factors = {0: _clone_feature_tree(feature)}
    if previous:
        for derivative_order in range(state.get("max_order", 1)):
            if derivative_order not in previous["factors"]:
                break
            factors[derivative_order + 1] = {
                name: (value - previous["factors"][derivative_order][name]) / distance
                for name, value in factors[derivative_order].items()
            }
    layers[layer_name] = {"step": step, "factors": factors}


def predict_layer_residual(
    runtime: Dict, block_idx: int, layer_name: str
) -> Dict[str, torch.Tensor]:
    """HiCache/Taylor forecast for a single residual branch of a DiT block."""
    current, state = runtime["current"], runtime["state"]
    namespace = runtime.get("namespace", "conditional")
    try:
        entry = state["block_cache"][namespace][block_idx][layer_name]
    except KeyError as exc:
        raise RuntimeError(
            f"No residual cache for block {block_idx}, branch {layer_name!r}; "
            "increase SS warmup or force a full step."
        ) from exc
    distance = current["step"] - entry["step"]
    shape_predictor = state.get("shape_predictor", "hicache")
    layout_predictor = state.get("layout_predictor", shape_predictor)
    sigma = state.get("hermite_sigma", 0.5)
    return {
        name: sum(
            _forecast_coefficient(
                distance,
                derivative_order,
                layout_predictor if name in _LAYOUT_FEATURE_KEYS else shape_predictor,
                sigma,
            )
            * factor[name]
            for derivative_order, factor in entry["factors"].items()
        )
        for name in entry["factors"][0]
    }


def taylor_init(num_steps, taylor_interval=3, max_order=1, first_enhance=2, end_enhance=24):
    """
    Initialize TaylorSeer state for the sparse-structure generator.
    """
    taylor_dic = {}
    taylor_state = {}
    taylor_state[-1] = {}

    taylor_dic["taylor_counter"] = 0
    taylor_state[-1]["final"] = {}
    taylor_state[-1]["final"]["final"] = {}
    taylor_state[-1]["final"]["final"]["final"] = {}

    taylor_dic["cache"] = taylor_state
    taylor_dic["taylor_interval"] = taylor_interval
    taylor_dic["max_order"] = max_order
    taylor_dic["first_enhance"] = first_enhance
    taylor_dic["end_enhance"] = end_enhance
    taylor_dic["taylor_enabled"] = True

    current = {}
    current["activated_steps"] = []
    current["step"] = 0
    current["num_steps"] = num_steps

    return taylor_dic, current


def taylor_cal_type(taylor_dic, current):
    """
    Determine whether this sparse-structure TaylorSeer step runs the model or predicts by Taylor expansion.
    """
    first_steps = current["step"] < taylor_dic["first_enhance"]
    end_steps = current["step"] >= taylor_dic["end_enhance"]

    if (
        first_steps
        or (taylor_dic["taylor_counter"] == taylor_dic["taylor_interval"] - 1)
        or end_steps
    ):
        current["type"] = "full"
        taylor_dic["taylor_counter"] = 0
        current["activated_steps"].append(current["step"])
    elif taylor_dic["taylor_enabled"]:
        taylor_dic["taylor_counter"] += 1
        current["type"] = "taylor"
    else:
        raise ValueError("Unsupported TaylorSeer calculation type")


def derivative_approximation(
    cache_dic: Dict, current: Dict, feature: Union[Dict[str, torch.Tensor], torch.Tensor]
):
    """Refresh the finite differences of every modality on a full step."""
    steps = current["activated_steps"]
    distance = steps[-1] - steps[-2] if len(steps) > 1 else 1
    if isinstance(feature, torch.Tensor):
        feature = {"default": feature}

    layer = cache_dic["cache"][-1].setdefault(current["layer"], {})
    previous = layer.get(current["module"]) or {}
    within_schedule = current["step"] < current["num_steps"] - cache_dic["first_enhance"] + 1
    updated = {}
    for key, value in feature.items():
        factors = {0: value}
        history = previous.get(key, {})
        for order in range(cache_dic["max_order"]):
            if not within_schedule or order not in history:
                break
            factors[order + 1] = (factors[order] - history[order]) / distance
        updated[key] = factors
    layer[current["module"]] = updated


def taylor_formula(
    cache_dic: Dict, current: Dict, prev_v: Dict
) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
    """Extrapolate shape and damp layout predictions toward their last exact velocities."""
    distance = current["step"] - current["activated_steps"][-1]
    module = cache_dic["cache"][-1][current["layer"]][current["module"]]

    def expand(factors):
        result = 0
        for order in range(len(factors)):
            result += (1 / math.factorial(order)) * factors[order] * (distance**order)
        return result

    if not isinstance(next(iter(module.values())), dict):
        return expand(module)
    output = {}
    for key, factors in module.items():
        if key == "shape":
            output[key] = expand(factors)
        elif key in _LAYOUT_FEATURE_KEYS:
            weight = 0.9
            output[key] = weight * prev_v[key] + (1.0 - weight) * expand(factors)
    return output


def taylor_cache_init(cache_dic: Dict, current: Dict):
    """Ensure that the current module has a cache before its first update."""
    layer = cache_dic["cache"][-1].setdefault(current["layer"], {})
    layer.setdefault(current["module"], {})
