#!/usr/bin/env python3
"""Build the deterministic COLMAP text model used for WorldEngine retraining."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def rot_to_quat_wxyz(rotation: np.ndarray) -> tuple[float, float, float, float]:
    trace = np.trace(rotation)
    if trace > 0:
        scale = math.sqrt(trace + 1.0) * 2
        return (
            0.25 * scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        )
    if rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = math.sqrt(
            1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]
        ) * 2
        return (
            (rotation[2, 1] - rotation[1, 2]) / scale,
            0.25 * scale,
            (rotation[0, 1] + rotation[1, 0]) / scale,
            (rotation[0, 2] + rotation[2, 0]) / scale,
        )
    if rotation[1, 1] > rotation[2, 2]:
        scale = math.sqrt(
            1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]
        ) * 2
        return (
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[0, 1] + rotation[1, 0]) / scale,
            0.25 * scale,
            (rotation[1, 2] + rotation[2, 1]) / scale,
        )
    scale = math.sqrt(
        1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]
    ) * 2
    return (
        (rotation[1, 0] - rotation[0, 1]) / scale,
        (rotation[0, 2] + rotation[2, 0]) / scale,
        (rotation[1, 2] + rotation[2, 1]) / scale,
        0.25 * scale,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--image-ext", default=".jpg")
    parser.add_argument("--n-random-points", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sparse = args.scene_dir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    cameras = json.loads(
        (args.scene_dir / "cameras.json").read_text(encoding="utf-8")
    )
    if not cameras:
        raise SystemExit("no cameras in cameras.json")

    def intrinsic_key(camera: dict) -> tuple[int, int, float, float]:
        return (
            int(camera["width"]),
            int(camera["height"]),
            round(float(camera["fx"]), 4),
            round(float(camera["fy"]), 4),
        )

    intrinsics: dict[tuple[int, int, float, float], int] = {}
    for camera in cameras:
        key = intrinsic_key(camera)
        intrinsics.setdefault(key, len(intrinsics) + 1)

    camera_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
    ]
    for (width, height, fx, fy), camera_id in intrinsics.items():
        camera_lines.append(
            f"{camera_id} PINHOLE {width} {height} {fx} {fy} "
            f"{width / 2:.6f} {height / 2:.6f}"
        )
    (sparse / "cameras.txt").write_text(
        "\n".join(camera_lines) + "\n", encoding="utf-8"
    )

    image_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    positions = []
    for image_id, camera in enumerate(cameras, start=1):
        rotation_c2w = np.asarray(camera["rotation"], dtype=np.float64)
        position = np.asarray(camera["position"], dtype=np.float64)
        rotation_w2c = rotation_c2w.T
        translation = -rotation_w2c @ position
        quaternion = rot_to_quat_wxyz(rotation_w2c)
        camera_id = intrinsics[intrinsic_key(camera)]
        image_lines.append(
            f"{image_id} "
            + " ".join(f"{value:.9f}" for value in quaternion)
            + " "
            + " ".join(f"{value:.9f}" for value in translation)
            + f" {camera_id} {camera['img_name']}{args.image_ext}"
        )
        image_lines.append("")
        positions.append(position)
    (sparse / "images.txt").write_text(
        "\n".join(image_lines) + "\n", encoding="utf-8"
    )

    positions_array = np.asarray(positions)
    minimum = positions_array.min(axis=0) - 2.0
    maximum = positions_array.max(axis=0) + 2.0
    generator = np.random.default_rng(args.seed)
    points = generator.uniform(
        minimum, maximum, size=(args.n_random_points, 3)
    )
    colors = generator.integers(
        0, 256, size=(args.n_random_points, 3), dtype=np.uint8
    )
    with (sparse / "points3D.txt").open("w", encoding="utf-8") as handle:
        handle.write("# 3D point list with one line of data per point:\n")
        handle.write(
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, "
            "TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        )
        for point_id, (point, color) in enumerate(
            zip(points, colors), start=1
        ):
            handle.write(
                f"{point_id} {point[0]:.6f} {point[1]:.6f} "
                f"{point[2]:.6f} {color[0]} {color[1]} {color[2]} 0.0\n"
            )
    (args.scene_dir / ".prepare-complete").write_text(
        "complete\n", encoding="utf-8"
    )
    print(
        f"wrote COLMAP model: {len(cameras)} images, "
        f"{len(intrinsics)} intrinsics, {args.n_random_points} points"
    )


if __name__ == "__main__":
    main()
