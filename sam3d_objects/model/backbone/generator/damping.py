"""Shared ablation-friendly damping used by SS and SLaT cache predictors."""

from typing import Any, Dict, Tuple


def unified_damping(
    variation: float,
    curvature: float,
    horizon: float,
    enabled: bool = True,
    prediction_mode: str = None,
    risk_mode: str = "erde",
    fixed_damping: float = 0.5,
) -> Tuple[float, Dict[str, Any]]:
    """Return the extrapolation weight and its ablation audit components.

    ``damping`` weights the latest exact prediction while ``1 - damping``
    weights the extrapolation.  The returned value is therefore the latter so
    existing SS/SLaT interpolation call sites keep their original behavior.
    """
    h = max(abs(float(horizon)), 0.0)
    m = max(float(variation), 0.0)
    c = max(float(curvature), 0.0)

    prediction_aliases = {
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
    if prediction_mode is None:
        prediction_mode = "erde" if enabled else "naive_extrapolation"
    try:
        prediction_mode = prediction_aliases[str(prediction_mode).lower()]
    except KeyError as exc:
        raise ValueError(
            "prediction_mode must be one of: reuse, naive_extrapolation, " "fixed_damp, erde."
        ) from exc

    risk_aliases = {
        "none": "none",
        "zero": "none",
        "m_plus_c": "m_plus_c",
        "h_m": "h_m",
        "h2_c": "h2_c",
        "erde": "erde",
        "full": "erde",
    }
    try:
        risk_mode = risk_aliases[str(risk_mode).lower()]
    except KeyError as exc:
        raise ValueError("risk_mode must be one of: none, m_plus_c, h_m, h2_c, erde.") from exc

    if not 0.0 <= float(fixed_damping) <= 1.0:
        raise ValueError("fixed_damping must be in [0, 1].")

    if risk_mode == "none":
        variation_risk, curvature_risk = 0.0, 0.0
    elif risk_mode == "m_plus_c":
        variation_risk, curvature_risk = m, c
    elif risk_mode == "h_m":
        variation_risk, curvature_risk = h * m, 0.0
    elif risk_mode == "h2_c":
        variation_risk, curvature_risk = 0.0, h * h * c
    else:
        variation_risk, curvature_risk = h * m, h * h * c
    risk = variation_risk + curvature_risk

    if prediction_mode == "reuse":
        damping = 1.0
    elif prediction_mode == "naive_extrapolation":
        damping = 0.0
    elif prediction_mode == "fixed_damp":
        damping = float(fixed_damping)
    else:
        damping = risk / (1.0 + risk)
    extrapolation_weight = 1.0 - damping

    return extrapolation_weight, {
        "variation": m,
        "curvature": c,
        "horizon": h,
        "variation_risk": variation_risk,
        "curvature_risk": curvature_risk,
        "total_risk": risk,
        "prediction_mode": prediction_mode,
        "risk_mode": risk_mode,
        "damping": damping,
        "extrapolation_weight": extrapolation_weight,
    }
