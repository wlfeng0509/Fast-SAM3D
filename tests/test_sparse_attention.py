"""Run with Python directly to exercise block attention without model weights."""

import importlib.util
import statistics
import sys
import unittest
from pathlib import Path

import torch

ATTENTION = (
    Path(__file__).resolve().parents[1]
    / "sam3d_objects/model/backbone/tdfy_dit/modules/sparse/attention"
)
sys.path.insert(0, str(ATTENTION))  # Run without importing spconv.
from block_sparse import block_sparse_attention, build_fft_random_block_layout
from block_sparse.ops import pack_kv, try_normalize_qk_
from masked_sdpa import masked_sdpa

sys.path.pop(0)
CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
TRITON = CUDA and importlib.util.find_spec("triton") is not None
FLASH = CUDA and importlib.util.find_spec("flash_attn") is not None


def make_layout(n=77, size=13, **kwargs):
    rng = torch.Generator().manual_seed(229)
    coords = torch.randint(0, 32, (n, 4), generator=rng)
    coords[:, 0] = 0
    return build_fft_random_block_layout(
        coords,
        torch.rand(n, generator=rng),
        num_layers=3,
        block_size=size,
        local_blocks_per_query=2,
        global_blocks_per_query=1,
        global_candidate_blocks=8,
        random_seed=40,
        **kwargs,
    )


def reference(features, layout, index):
    """Build a dense mask using the selected *block IDs*, ignoring packed indices."""
    layer = layout["layer_layouts"][index]
    order = layout["sorted_indices"]
    queries, keys, values = features[order].float().unbind(1)
    logits = torch.einsum("ihd,jhd->hij", queries, keys) * queries.shape[-1] ** -0.5
    allowed = torch.zeros(features.size(0), features.size(0), dtype=torch.bool)
    offsets = layout["q_offsets"]
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        selected = (
            [i] + layer["local_block_ids"][i].tolist() + layer["global_block_ids"][i].tolist()
        )
        assert len(set(selected)) == 4
        for j in selected:
            allowed[start:end, offsets[j] : offsets[j + 1]] = True
    scores = logits.masked_fill(~allowed.to(logits.device), -torch.inf).softmax(-1)
    return torch.einsum("hij,jhd->ihd", scores, values)[layout["inverse_indices"]]


class SparseAttentionTests(unittest.TestCase):
    def test_ragged_blocks_and_morton_order(self):
        for sampling in ("rank_linear", "max_linear"):
            layout = make_layout(global_sampling=sampling)
            data = torch.randn(77, 3, 2, 8)
            order = layout["sorted_indices"]
            for i in range(3):
                want = reference(data, layout, i)
                actual = block_sparse_attention(data, layout, i)
                torch.testing.assert_close(actual, want)
                sorted_out = block_sparse_attention(data[order], layout, i, presorted=True)
                torch.testing.assert_close(sorted_out, want[order])

    def test_packed_rows(self):
        layout = make_layout(80, 10, backend="flash_attn")
        data = torch.randn(80, 3, 4, 32)
        for layer in layout["layer_layouts"]:
            expected = data.index_select(0, layer["kv_indices"].long())[:, 1:].contiguous()
            torch.testing.assert_close(pack_kv(data, layer), expected, rtol=0, atol=0)
            del layer["kv_rows"]
            torch.testing.assert_close(pack_kv(data, layer), expected, rtol=0, atol=0)

    def test_unsupported_device_falls_back(self):
        layout = make_layout(kernel="auto")
        data = torch.randn(77, 3, 2, 8, requires_grad=True)
        with self.assertWarnsRegex(UserWarning, "switching to packed"):
            out = block_sparse_attention(data, layout, 1)
        self.assertEqual(layout["kernel"], "packed")
        with self.assertRaisesRegex(RuntimeError, "Triton inference requires"):
            block_sparse_attention(data, make_layout(kernel="triton"), 1)
        torch.testing.assert_close(out, reference(data, layout, 1))
        out.sum().backward()
        self.assertTrue(torch.isfinite(data.grad).all())

    def test_single_and_multiple_sequences(self):
        q = torch.randn(1, 8, 2, 32)
        k, v = torch.randn(2, 1, 12, 2, 32)
        batched = masked_sdpa(q, k, v, [3, 5], [5, 7])
        first = masked_sdpa(q[:, :3], k[:, :5], v[:, :5], [3], [5])
        last = masked_sdpa(q[:, 3:], k[:, 5:], v[:, 5:], [5], [7])
        torch.testing.assert_close(batched, torch.cat([first, last]))

    @unittest.skipUnless(FLASH, "Requires CUDA and FlashAttention")
    def test_flash(self):
        data = torch.randn(519, 3, 4, 64, device="cuda", dtype=torch.float16)
        layout = make_layout(519, 75, backend="flash_attn", device="cuda")
        actual = block_sparse_attention(data, layout, 1)
        torch.testing.assert_close(
            actual.float(), reference(data, layout, 1), atol=0.001, rtol=0.002
        )

    @unittest.skipUnless(TRITON, "Requires Ampere or newer CUDA GPU and Triton")
    @torch.no_grad()
    def test_fused_normalization(self):
        layout = make_layout(519, 75, kernel="auto", device="cuda")
        data = torch.randn(519, 3, 4, 64, device="cuda", dtype=torch.float16)
        data[0] = 0
        source = data.clone()
        qw, kw = torch.randn(2, 4, 64, device="cuda")
        self.assertTrue(try_normalize_qk_(data, layout, qw, kw))
        for i, gamma in enumerate((qw, kw)):
            expected = torch.nn.functional.normalize(source[:, i].float(), dim=-1) * gamma * 8
            torch.testing.assert_close(data[:, i].float(), expected, atol=0.0002, rtol=0.001)
        torch.testing.assert_close(data[:, 2], source[:, 2], atol=0, rtol=0)
        output = block_sparse_attention(data, layout, 1)
        self.assertEqual(layout["kernel"], "triton")
        torch.testing.assert_close(
            output.float(), reference(data, layout, 1), atol=0.001, rtol=0.002
        )

    @unittest.skipUnless(TRITON, "Requires Ampere or newer CUDA GPU and Triton")
    def test_triton(self):
        from block_sparse._triton import indexed_attention

        layout = make_layout(519, 75, kernel="triton", device="cuda")
        for dtype, dim, tolerance in [
            (torch.float16, 64, 0.001),
            (torch.bfloat16, 128, 0.006),
        ]:
            data = torch.randn(519, 3, 4, dim, device="cuda", dtype=dtype)
            actual = block_sparse_attention(data, layout, 2)
            direct = indexed_attention(
                data[layout["sorted_indices"]], layout, layout["layer_layouts"][2]
            )
            torch.testing.assert_close(actual, direct[layout["inverse_indices"]], rtol=0, atol=0)
            torch.testing.assert_close(
                actual.float(),
                reference(data, layout, 2),
                atol=tolerance,
                rtol=tolerance,
            )


@torch.inference_mode()
def benchmark():
    """Report median warm latency and extra *allocated* bytes for a single layer."""
    if not FLASH:
        print("Skipping benchmark. CUDA with FlashAttention is required.")
        return
    import flash_attn

    data = torch.randn(2068, 3, 16, 64, dtype=torch.float16, device="cuda")
    print("Synthetic SLaT tensor", tuple(data.shape), data.dtype)
    layout = make_layout(2068, 112, device="cuda", backend="flash_attn")
    layer = layout["layer_layouts"][0]
    indices = layer["kv_indices"].long()

    def original():
        q = data[:, 0].contiguous()
        kv = data.index_select(0, indices)[:, 1:].contiguous()
        return flash_attn.flash_attn_varlen_kvpacked_func(
            q,
            kv,
            layout["cu_seqlens_q"],
            layer["cu_seqlens_kv"],
            layout["max_seqlen_q"],
            layer["max_seqlen_kv"],
        )

    runs = {
        "original": original,
        "packed": lambda: block_sparse_attention(data, layout, 0, presorted=True),
    }
    if TRITON:
        indexed = make_layout(2068, 112, device="cuda", kernel="triton")
        runs["triton"] = lambda: block_sparse_attention(data, indexed, 0, presorted=True)
    expected = original()
    for name, run in runs.items():
        error = (run() - expected).abs().max().item()
        for _ in range(5):
            run()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        times = []
        for _ in range(7):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                run()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) / 20)
        extra = (torch.cuda.max_memory_allocated() - before) / (1024**2)
        print(
            f"{name}: {statistics.median(times):.4f} ms, {extra:.2f} MiB, max abs error {error:.6g}"
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)
    measure = "--benchmark" in sys.argv
    if measure:
        sys.argv.remove("--benchmark")
    if not unittest.main(exit=False).result.wasSuccessful():
        sys.exit(1)
    if measure:
        benchmark()
