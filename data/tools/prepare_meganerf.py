#!/usr/bin/env python3
"""Convert a Mill 19 Mega-NeRF archive to an INRIA/COLMAP training tree."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import torch


BOUNDS = {
    # These are the normalized scene bounds used for the paper's deterministic
    # 100K-point initialization.
    "building": np.array([0.02801, 1.16245, 1.94870], dtype=np.float64),
    "rubble": np.array([0.03374, 1.37636, 1.65540], dtype=np.float64),
}
AXIS_FLIP = np.diag([1.0, -1.0, -1.0])


def rotmat_to_qvec(rotation: np.ndarray) -> np.ndarray:
    """COLMAP-compatible rotation matrix to (qw, qx, qy, qz)."""
    matrix = np.array([
        [rotation[0, 0], rotation[0, 1], rotation[0, 2]],
        [rotation[1, 0], rotation[1, 1], rotation[1, 2]],
        [rotation[2, 0], rotation[2, 1], rotation[2, 2]],
    ])
    k = np.array([
        [matrix[0, 0] - matrix[1, 1] - matrix[2, 2], 0, 0, 0],
        [matrix[1, 0] + matrix[0, 1], matrix[1, 1] - matrix[0, 0] - matrix[2, 2], 0, 0],
        [matrix[2, 0] + matrix[0, 2], matrix[2, 1] + matrix[1, 2],
         matrix[2, 2] - matrix[0, 0] - matrix[1, 1], 0],
        [matrix[1, 2] - matrix[2, 1], matrix[2, 0] - matrix[0, 2],
         matrix[0, 1] - matrix[1, 0],
         matrix[0, 0] + matrix[1, 1] + matrix[2, 2]],
    ]) / 3.0
    eigenvalues, eigenvectors = np.linalg.eigh(k)
    qvec = eigenvectors[[3, 0, 1, 2], np.argmax(eigenvalues)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def find_scene_root(source: Path, scene: str) -> Path:
    candidates = [source / f"{scene}-pixsfm", source]
    for candidate in candidates:
        if (candidate / "train" / "metadata").is_dir():
            return candidate
    hits = list(source.rglob("train/metadata"))
    if len(hits) == 1:
        return hits[0].parents[1]
    raise RuntimeError(f"cannot find Mega-NeRF train/metadata below {source}")


def metadata_files(root: Path) -> list[tuple[str, Path, Path]]:
    records = []
    for split in ("train", "val"):
        metadata = root / split / "metadata"
        images = root / split / "rgbs"
        if not metadata.is_dir():
            continue
        for meta in sorted(metadata.glob("*.pt")):
            image = images / f"{meta.stem}.jpg"
            if not image.exists():
                image = images / f"{meta.stem}.png"
            if not image.exists():
                raise RuntimeError(f"image for {meta} is missing")
            records.append((meta.stem, meta, image))
    if not records:
        raise RuntimeError(f"no metadata found below {root}")
    records.sort(key=lambda value: value[0])
    return records


def scalar(value) -> float:
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def load_record(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def make_points(path: Path, scene: str, seed: int, count: int) -> None:
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-BOUNDS[scene], BOUNDS[scene], size=(count, 3))
    rgb = rng.integers(0, 256, size=(count, 3), dtype=np.uint8)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# 3D point list with one line of data per point:\n")
        handle.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
        for index, (point, color) in enumerate(zip(xyz, rgb), 1):
            handle.write(
                f"{index} {point[0]} {point[1]} {point[2]} "
                f"{int(color[0])} {int(color[1])} {int(color[2])} 1.0\n"
            )


def write_ply(points_txt: Path, destination: Path, count: int) -> None:
    xyz = np.empty((count, 3), dtype=np.float32)
    rgb = np.empty((count, 3), dtype=np.uint8)
    with points_txt.open(encoding="utf-8") as handle:
        row = 0
        for line in handle:
            if line.startswith("#"):
                continue
            values = line.split()
            xyz[row] = [float(x) for x in values[1:4]]
            rgb[row] = [int(x) for x in values[4:7]]
            row += 1
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    vertex = np.empty(count, dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"),
    ])
    vertex["x"], vertex["y"], vertex["z"] = xyz.T
    vertex["r"], vertex["g"], vertex["b"] = rgb.T
    with destination.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(vertex.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--points", type=int, default=100_000)
    args = parser.parse_args()

    scene = next((name for name in BOUNDS if name in args.source.parts), None)
    if scene is None:
        scene = args.source.name.replace("-pixsfm", "")
    if scene not in BOUNDS:
        raise RuntimeError(f"cannot infer Mill 19 scene from {args.source}")

    root = find_scene_root(args.source, scene)
    records = metadata_files(root)
    sparse = args.destination / "sparse" / "0"
    images = args.destination / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    images.mkdir(parents=True, exist_ok=True)

    first = load_record(records[0][1])
    height = int(scalar(first["H"]))
    width = int(scalar(first["W"]))
    intrinsics = np.asarray(first["intrinsics"], dtype=np.float64).reshape(-1)
    if intrinsics.size == 4:
        fx, fy, cx, cy = intrinsics
    elif intrinsics.size == 9:
        matrix = intrinsics.reshape(3, 3)
        fx, fy, cx, cy = matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]
    else:
        raise RuntimeError(f"unsupported intrinsics in {records[0][1]}")

    with (sparse / "cameras.txt").open("w", encoding="utf-8") as handle:
        handle.write("# Camera list with one line of data per camera:\n")
        handle.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        handle.write(f"1 PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n")

    with (sparse / "images.txt").open("w", encoding="utf-8") as handle:
        handle.write("# Image list with two lines of data per image:\n")
        handle.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        handle.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for image_id, (stem, metadata_path, image_path) in enumerate(records, 1):
            metadata = load_record(metadata_path)
            c2w = np.asarray(metadata["c2w"], dtype=np.float64).reshape(3, 4)
            rotation = AXIS_FLIP @ c2w[:, :3].T
            translation = -rotation @ c2w[:, 3]
            qvec = rotmat_to_qvec(rotation)
            name = f"{stem}{image_path.suffix.lower()}"
            destination = images / name
            if not destination.exists():
                destination.symlink_to(os.path.relpath(image_path, images))
            handle.write(
                f"{image_id} {' '.join(str(float(x)) for x in qvec)} "
                f"{' '.join(str(float(x)) for x in translation)} 1 {name}\n\n"
            )

    points_txt = sparse / "points3D.txt"
    make_points(points_txt, scene, args.seed, args.points)
    write_ply(points_txt, sparse / "points3D.ply", args.points)
    (args.destination / "conversion.json").write_text(
        json.dumps({
            "source": str(root),
            "scene": scene,
            "images": len(records),
            "initial_points": args.points,
            "initial_point_seed": args.seed,
            "bounds": BOUNDS[scene].tolist(),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"prepared {scene}: {len(records)} images, {args.points} initial points")


if __name__ == "__main__":
    main()
