"""Command-line options, checkpoint selection and exports shared by both demos."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = Path(os.getenv("FASTSAM3D_CHECKPOINTS", ROOT / "checkpoints")).expanduser().resolve()
MODULES = ("ss_faster", "slat_token", "mesh_aggregation")
PREDICTORS = ("reuse", "naive_extrapolation", "fixed_damp", "erde")
RISK_MODES = ("none", "m_plus_c", "h_m", "h2_c", "erde")


def parse_args(*, scene=False, argv=None):
    parser = argparse.ArgumentParser(
        description="Fast-SAM3Dv2 multi-object scene" if scene else "Fast-SAM3Dv2 single object"
    )
    if scene:
        parser.add_argument(
            "--image_dir",
            required=True,
            type=Path,
            help="Directory containing image.png and masks 0.png, 1.png, ...",
        )
        parser.add_argument("--objects_dir", type=Path, help="Also export each object as GLB here.")
    else:
        parser.add_argument("--image_path", required=True, type=Path, help="Path to the RGB image.")
        parser.add_argument(
            "--mask_index", type=int, default=14, help="Read <mask_index>.png next to the image."
        )
        parser.add_argument(
            "--warmup", type=int, default=0, help="Untimed runs before measurement."
        )
        parser.add_argument(
            "--repeat", type=int, default=1, help="Measured runs. Export the last result."
        )
        alternatives = parser.add_mutually_exclusive_group()
        alternatives.add_argument("--enable_taylor", action="store_true")
        alternatives.add_argument("--enable_easy", action="store_true")

    parser.add_argument("--tag", default="hf", help="Model directory under FASTSAM3D_CHECKPOINTS.")
    parser.add_argument(
        "--output_dir", type=Path, default=Path("outputs") / ("scene" if scene else "single")
    )
    parser.add_argument(
        "--config_dir",
        type=Path,
        default=ROOT / "configs",
        help="Directory containing the SS, SLaT and mesh YAML files.",
    )
    parser.add_argument("--seed", type=int, default=42)
    _add_acceleration_options(parser)
    args = parser.parse_args(argv)
    if not scene and (args.warmup < 0 or args.repeat < 1):
        parser.error("--warmup must be nonnegative and --repeat must be positive")

    # Set the cache location before importing PyTorch or initializing the models.
    os.environ.setdefault("TORCH_HOME", str(CHECKPOINTS / "torch-cache"))
    from accel_config import apply_accel_config_defaults

    apply_accel_config_defaults(args)
    alternative = getattr(args, "enable_easy", False) or getattr(args, "enable_taylor", False)
    for name in MODULES:
        enabled = args.enable_acceleration or getattr(args, f"enable_{name}")
        # An explicit opt-out takes precedence over both YAML and the all-on flag.
        if alternative or getattr(args, f"disable_{name}"):
            enabled = False
        setattr(args, f"enable_{name}", bool(enabled))
    return args


def _add_acceleration_options(parser):
    switches = parser.add_argument_group("Acceleration overrides")
    switches.add_argument(
        "--enable_acceleration",
        action="store_true",
        help="Enable all modules except those explicitly disabled.",
    )
    for name in MODULES:
        switches.add_argument(f"--enable_{name}", action="store_true", default=None)
        switches.add_argument(f"--disable_{name}", action="store_true")

    ss = parser.add_argument_group("Sparse structure")
    ss.add_argument("--ss_quick_eval_mode", action="store_true", default=None)
    ss.add_argument(
        "--ss_full_steps",
        type=int,
        nargs="*",
        help="Compute every SS block at these zero-based sampling steps.",
    )
    ss.add_argument("--ss_dicache_probe_depth", type=int)
    ss.add_argument("--ss_dicache_threshold", type=float)
    ss.add_argument("--ss_dicache_dynamic_threshold", action="store_true", default=None)
    ss.add_argument("--ss_dicache_threshold_beta", type=float)
    ss.add_argument("--ss_dicache_warmup", type=int)
    ss.add_argument("--ss_dicache_audit", action="store_true", default=None)
    ss.add_argument("--ss_dicache_audit_dir")
    ss.add_argument("--ss_structure_stability_enabled", action="store_true", default=None)
    ss.add_argument("--ss_structure_stability_weight", type=float)
    ss.add_argument("--ss_structure_occupancy_threshold", type=float)
    ss.add_argument("--ss_dicache_online_dir")
    ss.add_argument("--ss_dicache_damping_enabled", action="store_true", default=None)
    ss.add_argument("--ss_dicache_prediction_mode", choices=PREDICTORS)
    ss.add_argument("--ss_dicache_fixed_damping", type=float)
    ss.add_argument("--ss_dicache_risk_mode", choices=RISK_MODES)
    ss.add_argument("--ss_decoder_benchmark_enabled", action="store_true", default=None)
    ss.add_argument(
        "--ss_decoder_benchmark_mode", choices=("all_steps", "full_steps", "cached_steps")
    )
    ss.add_argument("--ss_decoder_benchmark_dir")

    slat = parser.add_argument_group("Structured latent")
    slat.add_argument("--slat_thresh", type=float)
    slat.add_argument("--slat_warmup", type=int)
    slat.add_argument("--slat_token_ratio", type=float)
    slat.add_argument("--slat_step_cache_mode", choices=PREDICTORS)
    slat.add_argument("--slat_fixed_damping", type=float)
    slat.add_argument("--slat_risk_mode", choices=RISK_MODES)

    mesh = parser.add_argument_group("Mesh")
    mesh.add_argument("--mesh_spectral_threshold_low", type=float)
    mesh.add_argument("--mesh_spectral_threshold_high", type=float)


def load_config(args):
    """Resolve generator variants while keeping weights in the shared model directory."""
    from omegaconf import OmegaConf

    workspace = CHECKPOINTS / args.tag
    config = OmegaConf.load(workspace / "pipeline.yaml")
    config.workspace_dir = str(workspace)
    moge = CHECKPOINTS / "moge-vitl" / "model.pt"
    if moge.is_file() and OmegaConf.select(config, "depth_model.model") is not None:
        config.depth_model.model.pretrained_model_name_or_path = str(moge)

    if getattr(args, "enable_taylor", False) or getattr(args, "enable_easy", False):
        variant = "taylorseer" if args.enable_taylor else "easy"
        config.ss_generator_config_path = f"ss_generator_{variant}.yaml"
        config.slat_generator_config_path = f"slat_generator_{variant}.yaml"
    else:
        if args.enable_ss_faster:
            config.ss_generator_config_path = "ss_generator_faster.yaml"
        if args.enable_slat_token:
            config.slat_generator_config_path = "slat_generator_faster.yaml"

    print(
        f"Acceleration: SS={args.enable_ss_faster}, SLaT={args.enable_slat_token}, "
        f"mesh={args.enable_mesh_aggregation}",
        flush=True,
    )
    return config


def save_visual_ply(gaussian, path):
    """Export the Gaussian centers and their DC colors as an RGB point cloud."""
    import numpy as np
    from plyfile import PlyData, PlyElement

    xyz = gaussian._xyz.detach().cpu().numpy()
    dc = gaussian._features_dc.detach().cpu().numpy().squeeze(1)
    rgb = np.clip(0.5 + 0.28209479177387814 * dc, 0, 1) * 255
    fields = [(axis, "f4") for axis in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")]
    points = np.empty(len(xyz), dtype=fields)
    points["x"], points["y"], points["z"] = xyz.T
    points["red"], points["green"], points["blue"] = rgb.T
    PlyData([PlyElement.describe(points, "vertex")]).write(str(path))
