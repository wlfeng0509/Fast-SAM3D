"""Verify the on-device SS spectrum against the centered NumPy transform."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sam3d_objects.acceleration.spectrum_3d import voxel_scores


def reference(dense, radius):
    dense = dense.clip(min=0)
    indices = np.argwhere(dense > 0)
    frequencies = np.fft.fftshift(np.fft.fftn(dense))
    z, y, x = np.ogrid[tuple(slice(n) for n in dense.shape)]
    distance2 = sum((axis - n // 2) ** 2 for axis, n in zip((z, y, x), dense.shape))
    filtered = frequencies * (distance2 >= radius**2)
    ratio = np.abs(filtered).sum() / np.abs(frequencies).sum()
    highpass = np.abs(np.fft.ifftn(np.fft.ifftshift(filtered)))
    scores = highpass[tuple(indices.T)]
    if scores.max() > scores.min():
        scores = (scores - scores.min()) / np.ptp(scores)
    return indices, scores, ratio


class SpectrumTests(unittest.TestCase):
    def check_device(self, device):
        rng = np.random.default_rng(42)
        for shape, radius in [((64, 64, 64), 8), ((9, 11, 13), 3)]:
            dense = rng.normal(size=shape).astype(np.float32) - 1.0
            indices, scores, expected = reference(dense, radius)
            coords, features, ratio = voxel_scores(
                torch.from_numpy(dense).to(device)[None, None], radius
            )
            self.assertEqual(coords.device.type, device)
            self.assertEqual(features.device.type, device)
            self.assertFalse(bool(coords[:, 0].any()))
            np.testing.assert_array_equal(coords[:, 1:].cpu(), indices)
            np.testing.assert_array_equal(features[:, 1:].cpu(), indices)
            np.testing.assert_allclose(features[:, 0].cpu(), scores, atol=3e-6, rtol=2e-5)
            self.assertAlmostEqual(ratio, expected, places=5)

    def test_cpu(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda(self):
        self.check_device("cuda")

    def test_empty_input(self):
        with self.assertRaisesRegex(ValueError, "No occupied voxels"):
            voxel_scores(torch.zeros(1, 1, 4, 4, 4))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
