"""Flatten the Fara1.5-27B OptiQ weights into a directory `vllm-mlx` can load.

`mlx-community/Fara1.5-27B-OptiQ-4bit` keeps the (unquantized, BF16) vision
tower in a SUBDIRECTORY — `optiq/optiq_vision.safetensors` — and the shard index
points there. `vllm-mlx` only scans top-level `*.safetensors`, so loading the
snapshot directly dies with:

    ValueError: Missing 333 parameters: vision_tower.blocks.0.attn.proj.bias, ...

This builds a sibling directory of SYMLINKS (0 bytes on disk, no 20 GB copy)
with the vision shard hoisted to the top level, and rewrites the index to match.
Idempotent — safe to re-run.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO = "models--mlx-community--Fara1.5-27B-OptiQ-4bit"
VISION_SHARD = "model-00005-of-00005.safetensors"


def find_snapshot() -> Path:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    snapshots = hub / REPO / "snapshots"
    if not snapshots.is_dir():
        raise SystemExit(
            f"weights not found under {snapshots}\n"
            f"download first:  hf download mlx-community/Fara1.5-27B-OptiQ-4bit"
        )
    candidates = sorted(snapshots.iterdir())
    if not candidates:
        raise SystemExit(f"no snapshot inside {snapshots}")
    return candidates[-1].resolve()


def build(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)

    for f in src.iterdir():
        if f.is_dir() or f.name == "model.safetensors.index.json":
            continue
        link = dst / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(f.resolve())

    vision_src = src / "optiq" / "optiq_vision.safetensors"
    if not vision_src.exists():
        raise SystemExit(f"expected vision shard missing: {vision_src}")
    vision_link = dst / VISION_SHARD
    if vision_link.is_symlink() or vision_link.exists():
        vision_link.unlink()
    vision_link.symlink_to(vision_src.resolve())

    index = json.loads((src / "model.safetensors.index.json").read_text())
    index["weight_map"] = {
        k: (VISION_SHARD if v.startswith("optiq/") else v)
        for k, v in index["weight_map"].items()
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    hoisted = sum(1 for v in index["weight_map"].values() if v == VISION_SHARD)
    print(f"source   : {src}")
    print(f"built    : {dst}")
    print(f"hoisted  : {hoisted} vision_tower tensors -> {VISION_SHARD}")
    print("\nserve with:")
    print(f"  uv tool run --from vllm-mlx vllm-mlx serve {dst} \\")
    print("    --served-model-name fara --mllm --host 127.0.0.1 --port 8010")


if __name__ == "__main__":
    build(find_snapshot(), Path(__file__).resolve().parent / "Fara1.5-27B-mlx")
