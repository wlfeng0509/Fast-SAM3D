"""Frequency saliency for active SS voxels, evaluated on their original device."""

from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _highpass(shape, radius, device):
    # Work in native FFT order, including negative frequencies after Nyquist.
    axes = [torch.fft.fftfreq(n, d=1 / n, device=device).square() for n in shape]
    z, y, x = axes
    return (z[:, None, None] + y[None, :, None] + x[None, None, :]) >= radius**2


def voxel_scores(ss, filter_radius=8):
    """Compute normalized high-frequency magnitudes and the high-frequency ratio."""
    if ss.ndim != 5 or ss.shape[:2] != (1, 1):
        raise ValueError("Expected a single SS grid [1, 1, D, H, W].")
    with torch.autocast(device_type=ss.device.type, enabled=False):
        dense = ss[0, 0].float().clamp_min(0)
        indices = dense.nonzero()
        if not indices.numel():
            raise ValueError("No occupied voxels. Check the image and foreground mask.")
        spectrum = torch.fft.fftn(dense)
        mask = _highpass(dense.shape, filter_radius, dense.device)
        amplitude = spectrum.abs()
        total = amplitude.sum()
        fraction = torch.where(total > 1e-6, (amplitude * mask).sum() / total, 0.0)
        spatial = torch.fft.ifftn(spectrum * mask).abs()
        scores = spatial[tuple(indices.unbind(1))]
        lo, hi = torch.aminmax(scores)
        scores = torch.where(hi > lo, (scores - lo) / (hi - lo), scores)
        coords = torch.nn.functional.pad(indices.int(), (1, 0))
        return coords, torch.cat((scores[:, None], indices.float()), dim=1), fraction.item()
