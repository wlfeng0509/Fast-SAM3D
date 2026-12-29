"""Run paired SAM3D inference and mesh evaluation from a Colab run manifest."""

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path
from statistics import mean


SURFACE_POINTS = 10_000
F_SCORE_THRESHOLD = 0.05
VOXEL_RESOLUTION = 32
BYTES_PER_MIB = 1024**2
PROGRESS_PREFIX = "BENCHMARK_PROGRESS "


def report_progress(mode, completed, total, sample=None):
    event = {"mode": mode, "completed": completed, "total": total, "sample": sample}
    print(PROGRESS_PREFIX + json.dumps(event), flush=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with tempfile.TemporaryDirectory(prefix=".write-", dir=path.parent) as staging:
        temporary_path = Path(staging) / path.name
        temporary_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
        temporary_path.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def prepare_input(sample, max_image_side, hfer_path):
    import numpy as np
    from PIL import Image

    with Image.open(sample["image"]) as source:
        image = source.convert("RGB")
    with Image.open(sample["mask"]) as source:
        alpha = source.convert("RGBA").getchannel("A")
        mask = alpha if alpha.getextrema()[0] < 255 else source.convert("L")
    if image.size != mask.size:
        raise ValueError(f"Image and mask have different sizes: {sample['id']}")

    threshold = 1 if mask.getextrema()[1] <= 1 else 128
    mask = mask.point(lambda pixel: 255 if pixel >= threshold else 0)
    if max_image_side is not None:
        image.thumbnail((max_image_side, max_image_side), Image.Resampling.LANCZOS)
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
    if not mask.getbbox():
        raise ValueError(f"Empty mask: {sample['id']}")

    rgba = image.copy()
    rgba.putalpha(mask)
    rgba.save(hfer_path)
    return np.asarray(image), np.asarray(mask) > 0


def sample_dir(run_dir, mode, sample):
    return run_dir / mode / sample["id"]


def is_complete(directory, save_ply):
    paths = [directory / "timing.json", directory / "splat-faster-0.glb"]
    if save_ply:
        paths.append(directory / "splat-faster-0.ply")
    return all(path.is_file() and path.stat().st_size > 0 for path in paths)


def sample_is_complete(run_dir, config, sample):
    return all(is_complete(sample_dir(run_dir, mode, sample), config["demo"]) for mode in config["modes"])


def next_batch(run_dir, config, batch_size):
    samples = config["samples"]
    if not samples:
        return None
    size = len(samples) if batch_size is None else batch_size
    for start in range(0, len(samples), size):
        stop = min(start + size, len(samples))
        if any(not sample_is_complete(run_dir, config, sample) for sample in samples[start:stop]):
            return start, stop
    return None


def run_batch(manifest, config, batch_size):
    run_dir = manifest.parent
    batch = next_batch(run_dir, config, batch_size)
    if batch is None:
        print(f"Đã có đủ kết quả cho {len(config['samples'])} mẫu trên Drive.")
        return

    start, stop = batch
    samples = config["samples"][start:stop]
    print(f"Chạy nhóm mẫu {start + 1}–{stop}/{len(config['samples'])}.", flush=True)
    for sample in samples:
        if not sample_is_complete(run_dir, config, sample):
            for key in sample.keys() - {"id"}:
                if not Path(sample[key]).is_file():
                    raise FileNotFoundError(f"{sample['id']} thiếu {key} tại {sample[key]}")

    for mode in config["modes"]:
        log_path = run_dir / mode / "inference.log"
        log_path.parent.mkdir(exist_ok=True)
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()), str(manifest),
            "run", "--mode", mode, "--sample-range", str(start), str(stop),
        ]
        with log_path.open("a", encoding="utf-8") as log, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        ) as process:
            recent_log = deque(maxlen=25)
            for line in process.stdout:
                if line.startswith(PROGRESS_PREFIX):
                    print(line, end="", flush=True)
                    continue
                log.write(line)
                log.flush()
                recent_log.append(line)
            if process.wait():
                print("".join(recent_log), end="", flush=True)
                raise RuntimeError(f"Mode {mode} dừng. Xem {log_path} rồi chạy lại với cùng RUN_NAME.")


def timing_rows(run_dir, config):
    for mode in config["modes"]:
        for sample in config["samples"]:
            directory = sample_dir(run_dir, mode, sample)
            if is_complete(directory, config["demo"]):
                yield read_json(directory / "timing.json")


def save_timings(run_dir, config):
    rows = list(timing_rows(run_dir, config))
    if rows:
        write_csv(run_dir / "timings.csv", rows)


def run_mode(run_dir, config, mode, samples=None):
    samples = config["samples"] if samples is None else samples
    pending = [sample for sample in samples if not is_complete(sample_dir(run_dir, mode, sample), config["demo"])]
    completed = len(samples) - len(pending)
    report_progress(mode, completed, len(samples))
    if not pending:
        print(f"{mode}: {len(samples)} mẫu đã có trên Drive.")
        return

    import torch

    hardware = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    hardware_path = run_dir / "inference_environment.json"
    if hardware_path.exists():
        if read_json(hardware_path) != hardware:
            raise RuntimeError("Run này dùng GPU hoặc phiên bản Torch/CUDA khác. Đặt RUN_NAME mới để đo tốc độ.")
    else:
        write_json(hardware_path, hardware)

    torch.hub.set_dir(config["hub_dir"])
    from infer import add_acceleration_arguments, load_inference, save_visual_ply
    from fft.fft2d import calculate_hfer_robust
    from sam3d_objects.model.ss_quantization import WeightOnlyInt8Linear

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tag", default=config["tag"])
    add_acceleration_arguments(parser)
    args = parser.parse_args(config["modes"][mode])
    inference = load_inference(args)
    inference.get_params(args)
    ss_generator = inference._pipeline.models["ss_generator"]
    ss_bytes = sum(tensor.numel() * tensor.element_size() for tensor in ss_generator.parameters())
    ss_bytes += sum(tensor.numel() * tensor.element_size() for tensor in ss_generator.buffers())
    config_metrics = {
        "ss_generator_mib": round(ss_bytes / BYTES_PER_MIB, 3),
        "ss_int8_layers": sum(isinstance(layer, WeightOnlyInt8Linear) for layer in ss_generator.modules()),
    }
    if args.ss_int8 and not config_metrics["ss_int8_layers"]:
        raise RuntimeError("SS INT8 was requested but no quantized layers are active")

    with tempfile.TemporaryDirectory() as scratch:
        hfer_path = Path(scratch) / "masked.png"
        if not config["demo"]:
            print(f"{mode}: warm-up trên {samples[0]['id']}.")
            image, mask = prepare_input(samples[0], config["max_image_side"], hfer_path)
            inference.get_hfer(calculate_hfer_robust(str(hfer_path)))
            inference(image, mask, seed=config["seed"])
            torch.cuda.synchronize()

        for index, sample in enumerate(pending, 1):
            directory = sample_dir(run_dir, mode, sample)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "timing.json").unlink(missing_ok=True)
            (directory / "metrics.json").unlink(missing_ok=True)
            print(f"{mode} [{index}/{len(pending)} còn lại] {sample['id']}", flush=True)
            report_progress(mode, completed, len(samples), sample["id"])
            image, mask = prepare_input(sample, config["max_image_side"], hfer_path)
            inference.get_hfer(calculate_hfer_robust(str(hfer_path)))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            allocated_before = torch.cuda.memory_allocated()
            started = time.perf_counter()
            output = inference(image, mask, seed=config["seed"])
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            peak_allocated = torch.cuda.max_memory_allocated()

            with tempfile.TemporaryDirectory(prefix=".output-", dir=directory) as staging:
                glb = Path(staging) / "splat-faster-0.glb"
                output["glb"].export(glb)
                glb.replace(directory / glb.name)
                if config["demo"]:
                    ply = Path(staging) / "splat-faster-0.ply"
                    save_visual_ply(output["gs"], str(ply))
                    ply.replace(directory / ply.name)
            del output
            write_json(directory / "timing.json", {
                "sample_id": sample["id"], "mode": mode, "seed": config["seed"],
                "inference_seconds": round(seconds, 6),
                "pre_inference_allocated_mib": round(allocated_before / BYTES_PER_MIB, 3),
                "peak_inference_allocated_mib": round(peak_allocated / BYTES_PER_MIB, 3),
                **config_metrics,
            })
            completed += 1
            report_progress(mode, completed, len(samples))
            print(f"{mode} {sample['id']}: {seconds:.2f}s", flush=True)


def load_unit_mesh(path):
    import numpy as np
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Invalid or empty mesh: {path}")
    extent = max(mesh.extents)
    if not np.isfinite(extent) or extent <= 0 or mesh.area <= 0:
        raise ValueError(f"Degenerate mesh: {path}")
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1 / extent)
    return mesh


def align_points(predicted, target):
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from trimesh.registration import icp

    # Rank axis-aligned initial poses cheaply, then refine the best candidates.
    coarse = predicted[::10]
    target_tree = cKDTree(target)
    rotations = Rotation.create_group("O").as_matrix()
    ranked = sorted(rotations, key=lambda rotation: target_tree.query(coarse @ rotation.T)[0].mean())
    candidates = []
    for rotation in ranked[:3]:
        initial = np.eye(4)
        initial[:3, :3] = rotation
        matrix, _, cost = icp(coarse, target, initial=initial, scale=False, reflection=False, max_iterations=30)
        candidates.append((cost, matrix))
    _, best_matrix = min(candidates, key=lambda candidate: candidate[0])
    return best_matrix, target_tree


def voxel_iou(predicted, target):
    import numpy as np

    lower = np.minimum(predicted.bounds[0], target.bounds[0])
    upper = np.maximum(predicted.bounds[1], target.bounds[1])
    pitch = (upper - lower).max() * (1 + 1e-6) / VOXEL_RESOLUTION
    origin = (lower + upper) / 2 - pitch * (VOXEL_RESOLUTION - 1) / 2

    def occupancy(mesh):
        mesh = mesh.copy()
        mesh.apply_translation(-origin)
        points = mesh.voxelized(pitch=pitch).fill().points
        indices = np.rint(points / pitch).astype(int)
        valid = ((indices >= 0) & (indices < VOXEL_RESOLUTION)).all(axis=1)
        grid = np.zeros((VOXEL_RESOLUTION,) * 3, dtype=bool)
        grid[tuple(indices[valid].T)] = True
        return grid

    pred_grid, target_grid = occupancy(predicted), occupancy(target)
    union = np.count_nonzero(pred_grid | target_grid)
    if not union:
        raise ValueError("No occupied voxels in either mesh")
    return np.count_nonzero(pred_grid & target_grid) / union


def score_mesh(predicted_path, target_mesh, target_points, seed):
    from scipy.spatial import cKDTree
    from trimesh.sample import sample_surface
    from trimesh.transformations import transform_points

    predicted = load_unit_mesh(predicted_path)
    source_points, _ = sample_surface(predicted, SURFACE_POINTS, seed=seed)
    matrix, target_tree = align_points(source_points, target_points)
    source_points = transform_points(source_points, matrix)
    predicted.apply_transform(matrix)
    forward = target_tree.query(source_points)[0]
    backward = cKDTree(source_points).query(target_points)[0]
    precision = (forward <= F_SCORE_THRESHOLD).mean()
    recall = (backward <= F_SCORE_THRESHOLD).mean()
    f_score = 200 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "chamfer_distance": float((forward**2).mean() + (backward**2).mean()),
        "f1_at_0_05": float(f_score),
        "volumetric_iou": float(voxel_iou(predicted, target_mesh)),
    }


def evaluate(run_dir, config):
    complete = [sample for sample in config["samples"] if sample_is_complete(run_dir, config, sample)]
    if not complete:
        raise RuntimeError("Chưa có mẫu nào hoàn tất tất cả cấu hình. Hãy chạy cell 5.")
    print(f"Tổng hợp {len(complete)}/{len(config['samples'])} mẫu đã hoàn tất.", flush=True)

    from trimesh.sample import sample_surface

    rows = []
    for index, sample in enumerate(complete, 1):
        directories = [sample_dir(run_dir, mode, sample) for mode in config["modes"]]
        if any(not (directory / "metrics.json").is_file() for directory in directories):
            target_mesh = load_unit_mesh(sample["mesh"])
            target_points, _ = sample_surface(target_mesh, SURFACE_POINTS, seed=config["seed"])
            print(f"Scoring [{index}/{len(complete)}] {sample['id']}", flush=True)
            for directory in directories:
                path = directory / "metrics.json"
                if not path.is_file():
                    values = score_mesh(directory / "splat-faster-0.glb", target_mesh, target_points, config["seed"])
                    write_json(path, values)
        for directory in directories:
            rows.append({**read_json(directory / "timing.json"), **read_json(directory / "metrics.json")})

    write_csv(run_dir / "metrics_per_sample.csv", rows)
    summary = summarize_metrics(rows, config["modes"])
    write_csv(run_dir / "summary.csv", summary)
    print((run_dir / "summary.csv").read_text(encoding="utf-8"))


def summarize_metrics(rows, modes):
    averages = {}
    for mode in modes:
        group = [row for row in rows if row["mode"] == mode]
        averages[mode] = {"samples": len(group)}
        for key in (
            "inference_seconds", "chamfer_distance", "f1_at_0_05", "volumetric_iou",
            "pre_inference_allocated_mib", "peak_inference_allocated_mib",
            "ss_generator_mib", "ss_int8_layers",
        ):
            if all(key in row for row in group):
                averages[mode][key] = mean(row[key] for row in group)
        if "peak_inference_allocated_mib" in averages[mode]:
            averages[mode]["max_inference_allocated_mib"] = max(
                row["peak_inference_allocated_mib"] for row in group
            )

    summary = []
    for mode, values in averages.items():
        reference_mode = {"baseline_int8": "baseline", "fast_int8": "fast"}.get(mode, "baseline")
        reference = averages.get(reference_mode, {})
        baseline_seconds = averages.get("baseline", {}).get("inference_seconds")
        peak_key = "peak_inference_allocated_mib"
        summary.append({
            "mode": mode, **values,
            "speedup_vs_baseline": baseline_seconds / values["inference_seconds"] if baseline_seconds else "",
            "reference_mode": reference_mode if reference else "",
            "speedup_vs_reference": reference["inference_seconds"] / values["inference_seconds"] if reference else "",
            "peak_mib_delta_vs_reference": values[peak_key] - reference[peak_key]
            if peak_key in values and peak_key in reference else "",
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("action", choices=("batch", "run", "evaluate"))
    parser.add_argument("--mode")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sample-range", nargs=2, type=int, metavar=("START", "STOP"))
    args = parser.parse_args()
    config = read_json(args.manifest)
    run_dir = args.manifest.parent
    if args.action == "batch":
        if args.batch_size is not None and args.batch_size < 1:
            parser.error("--batch-size must be positive")
        run_batch(args.manifest, config, args.batch_size)
        save_timings(run_dir, config)
    elif args.action == "run":
        if args.mode not in config["modes"]:
            parser.error("--mode must be enabled in the run manifest")
        samples = config["samples"]
        if args.sample_range is not None:
            start, stop = args.sample_range
            if not 0 <= start < stop <= len(samples):
                parser.error("--sample-range must specify a nonempty slice of the run manifest")
            samples = samples[start:stop]
        run_mode(run_dir, config, args.mode, samples)
        if args.sample_range is None:
            save_timings(run_dir, config)
    else:
        if config["demo"]:
            parser.error("Mesh evaluation requires a Toys4K run with ground-truth meshes")
        evaluate(run_dir, config)


if __name__ == "__main__":
    main()
