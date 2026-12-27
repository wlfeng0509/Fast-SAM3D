"""Bind acceleration YAML values to the existing flat model arguments."""

from argparse import Namespace
from pathlib import Path

from omegaconf import OmegaConf


def load_accel_configs(config_dir):
    configs = {}
    for name in ("ss", "slat", "mesh"):
        path = Path(config_dir) / f"{name}_accel.yaml"
        configs[name] = OmegaConf.load(path) if path.is_file() else OmegaConf.create({})
    return configs


def apply_accel_config_defaults(args: Namespace):
    """Apply only missing values. In particular, retain explicit False, 0 and empty lists."""
    configs = load_accel_configs(getattr(args, "config_dir", "configs"))
    ss, slat, mesh = configs["ss"], configs["slat"], configs["mesh"]

    def fill(name, value):
        if value is not None and getattr(args, name, None) is None:
            setattr(args, name, value)

    def group(section, prefix, *keys):
        for key in keys:
            fill(prefix + key, section.get(key))

    fill("enable_ss_faster", ss.get("enabled"))
    fill("enable_slat_token", slat.get("enabled"))
    fill("enable_mesh_aggregation", mesh.get("enabled"))
    group(
        ss,
        "ss_",
        "quick_eval_mode",
        "full_steps",
        "dicache_probe_depth",
        "dicache_threshold",
        "dicache_dynamic_threshold",
        "dicache_threshold_beta",
        "dicache_warmup",
        "dicache_audit",
        "dicache_audit_dir",
        "structure_stability_enabled",
        "structure_stability_weight",
        "structure_occupancy_threshold",
        "dicache_online_dir",
        "dicache_damping_enabled",
        "dicache_prediction_mode",
        "dicache_fixed_damping",
        "dicache_risk_mode",
        "decoder_benchmark_enabled",
        "decoder_benchmark_mode",
        "decoder_benchmark_dir",
    )
    group(mesh, "mesh_", "spectral_threshold_low", "spectral_threshold_high")

    step_cache = slat.get("step_cache", {})
    token_cache = slat.get("token_cache", {})
    group(
        step_cache, "slat_", "thresh", "warmup", "fixed_damping", "risk_mode", "force_compute_steps"
    )
    group(step_cache, "slat_step_cache_", "enabled", "mode")
    fill("slat_token_cache_enabled", token_cache.get("enabled"))
    fill("slat_token_ratio", token_cache.get("token_ratio"))

    sparse = slat.get("sparse_attention", {})
    fill("slat_sparse_attention_enabled", sparse.get("enabled"))
    group(
        sparse,
        "slat_sparse_",
        "block_size",
        "physical_reorder_once",
        "global_candidate_blocks",
        "global_sampling",
        "local_blocks_per_query",
        "global_blocks_per_query",
        "random_seed",
    )
    group(sparse.get("block_score", {}), "slat_sparse_block_score_", "aggregation")
    dynamic = sparse.get("dynamic_block_size", {})
    fill("slat_sparse_dynamic_block_size_enabled", dynamic.get("enabled"))
    group(
        dynamic,
        "slat_sparse_dynamic_",
        "target_density",
        "max_density",
        "min_block_size",
        "max_block_size",
        "block_alignment",
        "min_num_blocks",
        "max_num_blocks",
        "min_average_kv_tokens",
        "dense_fallback_tokens",
    )
    group(sparse.get("token_stats", {}), "slat_sparse_token_stats_", "enabled", "output_path")
    group(
        sparse.get("block_visualization", {}),
        "slat_sparse_block_visualization_",
        "enabled",
        "output_dir",
        "write_html",
        "write_json",
    )

    args.accel_configs = configs
    return configs
