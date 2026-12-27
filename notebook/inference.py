# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Shared SAM 3D Objects inference, mask loading and scene composition."""

import builtins
import math
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Callable, List, Optional, Union

import numpy as np
from hydra.utils import get_method, instantiate
from omegaconf import DictConfig, ListConfig
from PIL import Image

# Prefer this checkout over any installed version of sam3d_objects.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if "CONDA_PREFIX" in os.environ:
    os.environ.setdefault("CUDA_HOME", os.environ["CONDA_PREFIX"])
os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import torch

from sam3d_objects.acceleration.spectrum_2d import calculate_hfer_robust
from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap


__all__ = ["Inference"]

WHITELIST_FILTERS = [
    lambda target: target.split(".", 1)[0] in {"sam3d_objects", "torch", "torchvision", "moge"},
]

BLACKLIST_FILTERS = [
    lambda target: get_method(target)
    in {
        builtins.exec,
        builtins.eval,
        builtins.__import__,
        os.kill,
        os.system,
        os.putenv,
        os.remove,
        os.removedirs,
        os.rmdir,
        os.fchdir,
        os.setuid,
        os.fork,
        os.forkpty,
        os.killpg,
        os.rename,
        os.renames,
        os.truncate,
        os.replace,
        os.unlink,
        os.fchmod,
        os.fchown,
        os.chmod,
        os.chown,
        os.chroot,
        os.fchdir,
        os.lchown,
        os.getcwd,
        os.chdir,
        shutil.rmtree,
        shutil.move,
        shutil.chown,
        subprocess.Popen,
        builtins.help,
    },
]


class Inference:

    def __init__(self, config: DictConfig, compile: bool = False, args=None):

        config.rendering_engine = "pytorch3d"  # overwrite to disable nvdiffrast
        config.compile_model = compile
        check_hydra_safety(config, WHITELIST_FILTERS, BLACKLIST_FILTERS)

        self._pipeline: InferencePipelinePointMap = instantiate(config)

    def get_hfer(self, hfer):
        self.hfer_2d = hfer
        self._pipeline.hfer_2d = hfer

    def get_params(self, args):
        for prefix in ("ss", "slat", "mesh"):
            params = {k: v for k, v in vars(args).items() if k.startswith(prefix + "_")}
            setattr(self._pipeline, prefix + "_params", params)
        self._pipeline.enable_mesh = args.enable_mesh_aggregation

    def merge_mask_to_rgba(self, image, mask):
        image = np.asarray(image)
        mask = np.asarray(mask, dtype=bool).astype(np.uint8) * 255
        mask = mask[..., None]
        # embed mask in alpha channel
        rgba_image = np.concatenate([image[..., :3], mask], axis=-1)
        return rgba_image

    def __call__(
        self,
        image: Union[Image.Image, np.ndarray],
        mask: Union[Image.Image, np.ndarray],
        seed: Optional[int] = None,
        pointmap=None,
    ) -> dict:

        image = self.merge_mask_to_rgba(image, mask)

        return self._pipeline.run(
            image,
            None,
            seed,
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            with_layout_postprocess=True,
            use_vertex_color=True,
            stage1_inference_steps=None,
            pointmap=pointmap,
        )


def _yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, rs, fovs):
    import utils3d

    is_list = isinstance(yaws, list)
    if not is_list:
        yaws = [yaws]
        pitchs = [pitchs]
    if not isinstance(rs, list):
        rs = [rs] * len(yaws)
    if not isinstance(fovs, list):
        fovs = [fovs] * len(yaws)
    extrinsics = []
    intrinsics = []
    for yaw, pitch, r, fov in zip(yaws, pitchs, rs, fovs):
        fov = torch.deg2rad(torch.tensor(float(fov))).cuda()
        yaw = torch.tensor(float(yaw)).cuda()
        pitch = torch.tensor(float(pitch)).cuda()
        orig = (
            torch.tensor(
                [
                    torch.sin(yaw) * torch.cos(pitch),
                    torch.sin(pitch),
                    torch.cos(yaw) * torch.cos(pitch),
                ]
            ).cuda()
            * r
        )
        extr = utils3d.torch.extrinsics_look_at(
            orig,
            torch.tensor([0, 0, 0]).float().cuda(),
            torch.tensor([0, 1, 0]).float().cuda(),
        )
        intr = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
        extrinsics.append(extr)
        intrinsics.append(intr)
    if not is_list:
        extrinsics = extrinsics[0]
        intrinsics = intrinsics[0]
    return extrinsics, intrinsics


def render_video(
    sample,
    resolution=512,
    bg_color=(0, 0, 0),
    num_frames=300,
    r=2.0,
    fov=40,
    pitch_deg=0,
    yaw_start_deg=-90,
    **kwargs,
):

    from sam3d_objects.model.backbone.tdfy_dit.utils import render_utils

    yaws = (torch.linspace(0, 2 * torch.pi, num_frames) + math.radians(yaw_start_deg)).tolist()
    pitch = [math.radians(pitch_deg)] * num_frames

    extr, intr = _yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, r, fov)

    return render_utils.render_frames(
        sample,
        extr,
        intr,
        {"resolution": resolution, "bg_color": bg_color, "backend": "gsplat"},
        **kwargs,
    )


def ready_gaussian_for_video_rendering(scene_gs, in_place=False, fix_alignment=False):
    if fix_alignment:
        scene_gs = _fix_gaussian_alignment(scene_gs, in_place=in_place)
    return normalized_gaussian(scene_gs, in_place=in_place or fix_alignment)


def _fix_gaussian_alignment(scene_gs, in_place=False):
    if not in_place:
        scene_gs = deepcopy(scene_gs)

    device = scene_gs._xyz.device
    dtype = scene_gs._xyz.dtype
    scene_gs._xyz = (
        scene_gs._xyz
        @ torch.tensor(
            [
                [-1, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
            ],
            device=device,
            dtype=dtype,
        ).T
    )
    return scene_gs


def normalized_gaussian(scene_gs, in_place=False, outlier_percentile=None):
    if not in_place:
        scene_gs = deepcopy(scene_gs)

    orig_xyz = scene_gs.get_xyz
    orig_scale = scene_gs.get_scaling

    active_mask = (scene_gs.get_opacity > 0.9).squeeze()
    inv_scale = (orig_xyz[active_mask].max(dim=0)[0] - orig_xyz[active_mask].min(dim=0)[0]).max()
    norm_scale = orig_scale / inv_scale
    norm_xyz = orig_xyz / inv_scale

    if outlier_percentile is None:
        lower_bound_xyz = torch.min(norm_xyz[active_mask], dim=0)[0]
        upper_bound_xyz = torch.max(norm_xyz[active_mask], dim=0)[0]
    else:
        lower_bound_xyz = torch.quantile(
            norm_xyz[active_mask],
            outlier_percentile,
            dim=0,
        )
        upper_bound_xyz = torch.quantile(
            norm_xyz[active_mask],
            1.0 - outlier_percentile,
            dim=0,
        )

    center = (lower_bound_xyz + upper_bound_xyz) / 2
    norm_xyz = norm_xyz - center
    scene_gs.from_xyz(norm_xyz)
    scene_gs.mininum_kernel_size /= inv_scale.item()
    scene_gs.from_scaling(norm_scale)
    return scene_gs


def make_scene(*outputs, in_place=False):
    from pytorch3d.transforms import quaternion_invert, quaternion_multiply, quaternion_to_matrix
    from sam3d_objects.data.dataset.tdfy.transforms_3d import compose_transform

    if not outputs:
        raise ValueError("Scene composition needs at least one reconstructed object.")

    gaussians = []
    minimum_kernel_size = float("inf")
    for output in outputs:
        gaussian = output["gaussian"][0]
        if not in_place:
            gaussian = deepcopy(gaussian)

        # Transform positions directly, without creating a colored Pointclouds wrapper.
        rotation, scale = output["rotation"], output["scale"]
        sx, sy, sz = scale[0].tolist()
        if not sx == sy == sz:
            raise ValueError("Scene composition expects isotropic object scale.")
        transform = compose_transform(
            scale=scale, rotation=quaternion_to_matrix(rotation), translation=output["translation"]
        )
        gaussian.from_xyz(transform.transform_points(gaussian.get_xyz.unsqueeze(0))[0])
        gaussian.from_rotation(
            quaternion_multiply(quaternion_invert(rotation), gaussian.get_rotation)
        )
        adjusted_scale = gaussian.get_scaling * scale
        gaussian.mininum_kernel_size *= sx
        gaussian.from_scaling(adjusted_scale.clamp_min(gaussian.mininum_kernel_size * 1.1))
        minimum_kernel_size = min(minimum_kernel_size, gaussian.mininum_kernel_size)
        gaussians.append(gaussian)

    # Concatenate each field once to avoid quadratic copying in large scenes.
    scene_gs = gaussians[0]
    scene_gs.mininum_kernel_size = minimum_kernel_size
    if len(gaussians) > 1:
        for key in ("_xyz", "_features_dc", "_scaling", "_rotation", "_opacity"):
            setattr(scene_gs, key, torch.cat([getattr(g, key) for g in gaussians], dim=0))
    return scene_gs


def check_target(
    target: str,
    whitelist_filters: List[Callable],
    blacklist_filters: List[Callable],
):
    if any(filt(target) for filt in whitelist_filters):
        if not any(filt(target) for filt in blacklist_filters):
            return
    raise RuntimeError(
        f"target '{target}' is not allowed to be hydra instantiated, if this is a mistake, please do modify the whitelist_filters / blacklist_filters"
    )


def check_hydra_safety(
    config: DictConfig,
    whitelist_filters: List[Callable],
    blacklist_filters: List[Callable],
):
    to_check = [config]
    while len(to_check) > 0:
        node = to_check.pop()
        if isinstance(node, DictConfig):
            to_check.extend(list(node.values()))
            if "_target_" in node:
                check_target(node["_target_"], whitelist_filters, blacklist_filters)
        elif isinstance(node, ListConfig):
            to_check.extend(list(node))


def load_image(path):
    with Image.open(path) as image:
        return np.array(image, dtype=np.uint8)


def load_mask(path):
    mask = load_image(path)
    if mask.ndim == 3:
        mask = mask[..., -1]
    return mask > 0


def load_single_mask(folder_path, index=0, extension=".png"):
    return load_mask(Path(folder_path) / f"{index}{extension}")


def _mask_paths(folder_path, indices_list, extension):
    folder = Path(folder_path)
    if indices_list:
        for idx in indices_list:
            path = folder / f"{idx}{extension}"
            if not path.is_file():
                raise FileNotFoundError(path)
            yield path
    else:
        idx = 0
        while (path := folder / f"{idx}{extension}").is_file():
            yield path
            idx += 1


def load_masks(folder_path, indices_list=None, extension=".png"):
    return [load_mask(p) for p in _mask_paths(folder_path, indices_list, extension)]


def load_hfers(folder_path, indices_list=None, extension=".png"):
    return [
        calculate_hfer_robust(str(p)) for p in _mask_paths(folder_path, indices_list, extension)
    ]
