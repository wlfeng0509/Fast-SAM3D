"""Compare compact surface extraction with the complete voxel grid on small inputs."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1]
        / "sam3d_objects/model/backbone/tdfy_dit/representations/mesh"
    ),
)
from utils_cube import (
    construct_dense_grid,
    get_defomed_verts,
    get_dense_attrs,
    sparse_cube2verts,
    surface_grid,
)
from flexicubes.flexicubes import FlexiCubes


class SurfaceTests(unittest.TestCase):
    def compare(self, coords, attrs, weights, res):
        grid, cubes = construct_dense_grid(res, coords.device)
        pos, values, _ = sparse_cube2verts(coords, attrs, training=False)
        values = get_dense_attrs(pos, values, res + 1)
        full = get_dense_attrs(coords, weights, res, False)
        compact, vals, selected, cells, ids = surface_grid(coords, attrs, weights, res)
        expected = (values[cubes, 0] < 0).sum(dim=1)
        torch.testing.assert_close(ids, ((expected > 0) & (expected < 8)).nonzero().flatten())
        torch.testing.assert_close(compact[cells].long(), grid[cubes[ids]])
        torch.testing.assert_close(vals[cells], values[cubes[ids]])
        torch.testing.assert_close(selected, full[ids])

        fc = FlexiCubes(device=coords.device)

        def decode(v, a, w, c, ids=None):
            return fc(
                get_defomed_verts(v, a[:, 1:4], res),
                a[:, 0],
                c,
                res,
                beta=w[:, :12],
                alpha=w[:, 12:20],
                gamma_f=w[:, 20],
                voxelgrid_colors=a[:, 4:],
                cell_ids=ids,
            )

        dense = decode(grid, values, full, cubes)
        sparse = decode(compact, vals, selected, cells, ids)
        for a, b in zip(dense, sparse):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

    def test_surface(self):
        for seed, density in enumerate([0, 0.04, 0.25, 0.85, 1.0]):
            torch.manual_seed(seed)
            res = 9
            coords = (torch.rand((res,) * 3) < density).nonzero().int()
            self.compare(coords, torch.randn(len(coords), 8, 10), torch.randn(len(coords), 21), res)

    def test_boundary_and_no_surface(self):
        coords = torch.tensor([[0, 0, 0], [3, 3, 3], [5, 5, 5]], dtype=torch.int)
        attrs = torch.ones(3, 8, 10)
        weights = torch.randn(3, 21)
        self.compare(coords, attrs, weights, 6)
        attrs[:, :, 0] = -1
        self.compare(coords, attrs, weights, 6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
