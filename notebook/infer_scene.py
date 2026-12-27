"""Reconstruct the objects of a single scene and render their merged point cloud."""

import time

from cli import load_config, parse_args, save_visual_ply


def save_video(scene, output_dir, name):
    import imageio.v2 as imageio
    from inference import render_video

    print("Rendering video...", flush=True)
    frames = render_video(scene, r=2.5, fov=60, resolution=1024)["color"]
    gif_path = output_dir / f"{name}.gif"
    imageio.mimsave(gif_path, frames, format="GIF", duration=1000 / 30, loop=0)
    print(f"GIF saved to: {gif_path}", flush=True)

    mp4_path = output_dir / f"{name}.mp4"
    try:
        imageio.mimsave(
            mp4_path, frames, fps=30, quality=8, macro_block_size=None, pixelformat="yuv420p"
        )
        print(f"MP4 saved to: {mp4_path}", flush=True)
    except Exception as error:
        print(f"MP4 export failed, GIF is available: {error}", flush=True)


def main():
    args = parse_args(scene=True)
    config = load_config(args)
    from inference import (
        Inference,
        load_hfers,
        load_image,
        load_masks,
        make_scene,
        ready_gaussian_for_video_rendering,
    )

    image = load_image(args.image_dir / "image.png")
    masks = load_masks(args.image_dir)
    if not masks:
        raise FileNotFoundError(f"No numbered masks found in {args.image_dir}, expected 0.png")
    hfers = load_hfers(args.image_dir, range(len(masks)))
    model = Inference(config, compile=False, args=args)
    if args.objects_dir:
        args.objects_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    start = time.perf_counter()
    for i, (mask, hfer) in enumerate(zip(masks, hfers)):
        print(f"Processing object {i+1}/{len(masks)}...", flush=True)
        model.get_hfer(hfer)
        model.get_params(args)
        result = model(image, mask, seed=args.seed)
        if args.objects_dir and result.get("glb") is not None:
            path = args.objects_dir / f"object_{i:03d}.glb"
            result["glb"].export(str(path))
            print(f"Object GLB saved to: {path}", flush=True)

        # Discard the mesh, point map and sampling intermediates before the next object.
        outputs.append(
            {key: result[key] for key in ("gaussian", "rotation", "translation", "scale")}
        )
        del result

    print(f"Object reconstruction and export took {time.perf_counter() - start:.2f} s")
    print("Compositing scene...", flush=True)
    scene = make_scene(*outputs, in_place=True)
    del outputs, model
    scene = ready_gaussian_for_video_rendering(scene, in_place=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = args.image_dir.resolve().name
    ply_path = args.output_dir / f"{name}_scene.ply"
    save_visual_ply(scene, ply_path)
    print(f"Saved colored PLY to {ply_path}", flush=True)
    save_video(scene, args.output_dir, name)


if __name__ == "__main__":
    main()
