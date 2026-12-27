"""Inference-only helpers. All caches belong to one pipeline or one request."""

import os
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path

import torch
from omegaconf import OmegaConf


def generator_config(workspace, filename):
    """Support both the original SAM 3D YAML and explicit accelerated variants."""
    path = Path(workspace) / filename
    if path.exists() or not path.name.endswith("_generator_faster.yaml"):
        return OmegaConf.load(path)
    base = path.with_name(path.name.replace("_faster.yaml", ".yaml"))
    config = OmegaConf.load(base)
    generator = config.module.generator.backbone
    target = generator._target_
    if target.rsplit(".", 1)[-1] not in {"ShortCut", "FlowMatching"}:
        raise ValueError(f"Unknown base generator {target!r} in {base}")
    generator._target_ = target + "_faster"
    return config


@torch.no_grad()
def share_frozen_backbones(embedders):
    """Alias identical frozen encoders only. Keep projections and token readouts separate."""
    from sam3d_objects.model.backbone.dit.embedder.dino import Dino

    if os.getenv("FASTSAM3D_SHARE_DINO", "1") == "0":
        return
    candidates = {}
    for embedder in embedders.values():
        if embedder is None:
            continue
        for layer in embedder.modules():
            if not isinstance(layer, Dino):
                continue
            net = layer.backbone
            if net.training or any(p.requires_grad for p in net.parameters()):
                continue
            key = (type(net), layer.backbone_spec)
            ref = candidates.setdefault(key, net)
            if ref is net:
                continue
            state, previous = net.state_dict(), ref.state_dict()
            if state.keys() != previous.keys() or not state:
                continue
            pairs = [(v, previous[k]) for k, v in state.items()]
            if not all(
                a.shape == b.shape and a.dtype == b.dtype and a.device == b.device for a, b in pairs
            ):
                continue
            # One host synchronization per encoder, independent of layer count.
            if torch.stack([(a == b).all() for a, b in pairs]).all().item():
                layer.backbone = ref


def cached_dino_features(module, image, cache, name):
    """Reuse DINO features between SS and SLaT only for identical model inputs."""
    key = (
        id(module.backbone),
        name,
        module.resize_input_size,
        module.normalize_images,
        image.dtype,
        image.device,
        torch.get_autocast_dtype(image.device.type),
        torch.is_autocast_enabled(image.device.type),
    )
    entry = cache.get(key)
    if entry is not None and torch.equal(entry[0], image):
        return entry[1]
    features = module.backbone.forward_features(module._preprocess_input(image))
    cache[key] = (image, features)
    return features


_feature_cache = ContextVar("dinov2_features", default=None)


@contextmanager
def feature_cache(enabled=True):
    """Each invocation owns its tensors, even in concurrent demo sessions."""
    token = _feature_cache.set({} if enabled else None)
    try:
        yield
    finally:
        _feature_cache.reset(token)
