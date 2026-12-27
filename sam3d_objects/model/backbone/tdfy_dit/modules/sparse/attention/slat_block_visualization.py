import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict

import torch


_COUNTER_LOCK = threading.Lock()
_NEXT_COUNTER = {}
_NUMBERED_FILE = re.compile(r"^(\d+)_\d{8}_\d{6}_\d{6}_slat_blocks\.")


def _next_artifact_stem(output_dir: Path) -> str:
    resolved = str(output_dir.resolve())
    with _COUNTER_LOCK:
        if resolved not in _NEXT_COUNTER:
            highest = 0
            for path in output_dir.iterdir():
                match = _NUMBERED_FILE.match(path.name)
                if match:
                    highest = max(highest, int(match.group(1)))
            _NEXT_COUNTER[resolved] = highest + 1
        number = _NEXT_COUNTER[resolved]
        _NEXT_COUNTER[resolved] += 1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{number:06d}_{timestamp}_slat_blocks"


def _to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu")
    return torch.as_tensor(value, device="cpu")


@torch.no_grad()
def write_slat_block_visualization(
    layout: Dict,
    coords: torch.Tensor,
    config: Dict,
):
    """Write one numbered HTML/JSON artifact for a newly built sparse layout."""
    visualization = config.get("block_visualization", {}) or {}
    if not bool(visualization.get("enabled", False)):
        return None
    write_html = bool(visualization.get("write_html", True))
    write_json = bool(visualization.get("write_json", True))
    if not write_html and not write_json:
        return None

    output_dir = Path(
        visualization.get(
            "output_dir", "./outputs/slat_block_visualization"
        )
    ).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _next_artifact_stem(output_dir)

    coords_cpu = _to_cpu(coords).to(dtype=torch.int64)
    order = _to_cpu(layout["sorted_indices"]).to(dtype=torch.long)
    lengths = tuple(int(v) for v in layout["block_lengths"])
    num_tokens = int(coords_cpu.shape[0])
    num_blocks = len(lengths)
    sorted_block_ids = torch.repeat_interleave(
        torch.arange(num_blocks, dtype=torch.long, device="cpu"),
        torch.tensor(lengths, dtype=torch.long, device="cpu"),
    )
    block_ids = torch.empty(num_tokens, dtype=torch.long, device="cpu")
    block_ids.index_copy_(0, order, sorted_block_ids)

    block_scores = _to_cpu(layout["block_scores"]).float()
    block_centroids = _to_cpu(layout["block_centroids"]).float()
    importance_order = _to_cpu(layout["importance_order"]).to(dtype=torch.long)
    importance_rank = torch.empty(num_blocks, dtype=torch.long, device="cpu")
    importance_rank[importance_order] = torch.arange(
        num_blocks, dtype=torch.long, device="cpu"
    )
    candidate_count = int(layout["global_candidate_blocks"])
    candidate_ids = set(int(v) for v in importance_order[:candidate_count].tolist())

    blocks = []
    for block_id in range(num_blocks):
        blocks.append(
            {
                "block_id": block_id,
                "token_count": lengths[block_id],
                "score": float(block_scores[block_id]),
                "centroid_xyz": [
                    float(v) for v in block_centroids[block_id].tolist()
                ],
                "importance_rank": int(importance_rank[block_id]),
                "is_global_candidate": block_id in candidate_ids,
            }
        )

    layers = []
    for layer_index, layer in enumerate(layout["layer_layouts"]):
        layers.append(
            {
                "layer_index": layer_index,
                "local_block_ids": _to_cpu(layer["local_block_ids"])
                .to(dtype=torch.long)
                .tolist(),
                "global_block_ids": _to_cpu(layer["global_block_ids"])
                .to(dtype=torch.long)
                .tolist(),
            }
        )

    record = {
        "artifact_id": stem,
        "created_at": datetime.now().astimezone().isoformat(),
        "mode": layout["mode"],
        "num_tokens": num_tokens,
        "num_blocks": num_blocks,
        "block_lengths": list(lengths),
        "local_blocks_per_query": int(layout["local_blocks_per_query"]),
        "global_blocks_per_query": int(layout["global_blocks_per_query"]),
        "global_candidate_blocks": candidate_count,
        "block_score_aggregation": layout["block_score_aggregation"],
        "global_sampling": layout["global_sampling"],
        "attention_density": float(layout["attention_density"]),
        "kv_materialization_ratio": float(layout["kv_materialization_ratio"]),
        "blocks": blocks,
        "layers": layers,
    }

    written = {}
    if write_json:
        json_path = output_dir / f"{stem}.json"
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
        written["json"] = str(json_path.resolve())

    if write_html:
        import plotly.graph_objects as go

        xyz = coords_cpu[:, 1:].float()
        token_scores = block_scores.index_select(0, block_ids)
        hover = [
            (
                f"token={index}<br>block={int(block_ids[index])}"
                f"<br>block_score={float(token_scores[index]):.6f}"
            )
            for index in range(num_tokens)
        ]
        center_hover = [
            (
                f"block={block['block_id']}<br>tokens={block['token_count']}"
                f"<br>score={block['score']:.6f}"
                f"<br>rank={block['importance_rank']}"
                f"<br>global_candidate={block['is_global_candidate']}"
            )
            for block in blocks
        ]
        figure = go.Figure()
        figure.add_trace(
            go.Scatter3d(
                x=xyz[:, 0].tolist(),
                y=xyz[:, 1].tolist(),
                z=xyz[:, 2].tolist(),
                mode="markers",
                name="post-patch tokens",
                marker={
                    "size": 2.5,
                    "color": token_scores.tolist(),
                    "colorscale": "Turbo",
                    "colorbar": {"title": "Block FFT score"},
                    "opacity": 0.72,
                },
                text=hover,
                hovertemplate="%{text}<br>x=%{x}<br>y=%{y}<br>z=%{z}<extra></extra>",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=block_centroids[:, 0].tolist(),
                y=block_centroids[:, 1].tolist(),
                z=block_centroids[:, 2].tolist(),
                mode="markers+text",
                name="block centers",
                marker={
                    "size": 7,
                    "color": block_scores.tolist(),
                    "colorscale": "Turbo",
                    "line": {"color": "white", "width": 1},
                },
                text=[str(i) for i in range(num_blocks)],
                textposition="top center",
                customdata=center_hover,
                hovertemplate="%{customdata}<extra></extra>",
            )
        )
        figure.update_layout(
            title=(
                f"SLaT balanced blocks | tokens={num_tokens}, blocks={num_blocks}, "
                f"density={layout['attention_density']:.2%}"
            ),
            scene={
                "xaxis_title": "X",
                "yaxis_title": "Y",
                "zaxis_title": "Z",
                "aspectmode": "data",
            },
            margin={"l": 0, "r": 0, "b": 0, "t": 55},
        )
        html_path = output_dir / f"{stem}.html"
        figure.write_html(str(html_path), include_plotlyjs="cdn")
        written["html"] = str(html_path.resolve())

    print(
        "[Fast-SAM3Dv2][SLaT][BlockVisualization] "
        + ", ".join(f"{kind}={path}" for kind, path in written.items()),
        flush=True,
    )
    return written
