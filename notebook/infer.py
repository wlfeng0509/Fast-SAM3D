"""Reconstruct one masked object and optionally profile repeated inference."""

import statistics
import time

from cli import load_config, parse_args, save_visual_ply


def run_inference(model, image, mask, args):
    """Measure synchronized inference, excluding initialization, warmup and file I/O."""
    import torch

    for _ in range(args.warmup):
        model(image, mask, seed=args.seed)

    times = []
    peak_allocated = peak_reserved = 0
    for index in range(args.repeat):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = model(image, mask, seed=args.seed)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        times.append(seconds)
        allocated = torch.cuda.max_memory_allocated() / 2**20
        reserved = torch.cuda.max_memory_reserved() / 2**20
        peak_allocated = max(peak_allocated, allocated)
        peak_reserved = max(peak_reserved, reserved)
        print(
            f"Run {index+1}/{args.repeat}: {seconds:.4f} s, "
            f"peak allocated {allocated:.1f} MiB, peak reserved {reserved:.1f} MiB",
            flush=True,
        )
        if index + 1 < args.repeat:
            del result

    if args.repeat > 1:
        print(
            f"Median {statistics.median(times):.4f} s, mean {statistics.mean(times):.4f} s, "
            f"peak allocated {peak_allocated:.1f} MiB, peak reserved {peak_reserved:.1f} MiB"
        )
    return result


def main():
    args = parse_args()
    config = load_config(args)
    from inference import Inference, load_image, load_single_mask
    from sam3d_objects.acceleration.spectrum_2d import calculate_hfer_robust

    image = load_image(args.image_path)
    mask = load_single_mask(args.image_path.parent, index=args.mask_index)
    mask_path = args.image_path.with_name(f"{args.mask_index}.png")
    model = Inference(config, compile=False, args=args)
    model.get_hfer(calculate_hfer_robust(str(mask_path)))
    model.get_params(args)
    result = run_inference(model, image, mask, args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir / f"splat-faster-{args.mask_index}"
    save_visual_ply(result["gs"], base.with_suffix(".ply"))
    result["glb"].export(str(base.with_suffix(".glb")))
    print(f"Saved {base}.ply and {base}.glb")


if __name__ == "__main__":
    main()
