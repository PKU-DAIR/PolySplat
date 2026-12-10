#!/usr/bin/env python3
"""Convert an official H3DGS scene release to benchmark model layout."""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np

from flatten_h3dgs_hier import flatten


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
    4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
}


def unique(root: Path, name: str, required_fragment: str | None = None) -> Path:
    hits = [path for path in root.rglob(name)
            if required_fragment is None or required_fragment in path.as_posix()]
    if len(hits) != 1:
        raise RuntimeError(f"expected one {name} below {root}, found {len(hits)}")
    return hits[0]


def ply_header(path: Path) -> tuple[list[str], int, int]:
    lines = []
    with path.open("rb") as handle:
        while True:
            raw = handle.readline()
            if not raw:
                raise RuntimeError(f"truncated PLY header: {path}")
            lines.append(raw.decode("ascii"))
            if raw.strip() == b"end_header":
                break
    vertices = next(int(line.split()[-1]) for line in lines
                    if line.startswith("element vertex"))
    rest = sum(line.startswith("property float f_rest_") for line in lines)
    return lines, vertices, rest


def make_header(vertices: int) -> bytes:
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{index}" for index in range(3)]
    names += [f"f_rest_{index}" for index in range(45)]
    names += ["opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    lines = ["ply", "format binary_little_endian 1.0",
             f"element vertex {vertices}"]
    lines += [f"property float {name}" for name in names]
    lines += ["end_header"]
    return ("\n".join(lines) + "\n").encode("ascii")


def pad_scaffold(source: Path, destination: Path) -> int:
    lines, count, rest = ply_header(source)
    if rest != 9:
        raise RuntimeError(f"expected 9 scaffold f_rest fields, found {rest}")
    header_bytes = sum(len(line.encode("ascii")) for line in lines)
    with source.open("rb") as handle:
        handle.seek(header_bytes)
        values = np.fromfile(handle, dtype=np.float32, count=count * 26)
    values = values.reshape(count, 26)
    output = np.empty((count, 62), dtype=np.float32)
    output[:, :18] = values[:, :18]
    output[:, 18:54] = 0
    output[:, 54:] = values[:, 18:]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(make_header(count))
        handle.write(output.tobytes())
    return count


def read_cameras(path: Path) -> dict[int, dict]:
    result = {}
    with path.open("rb") as handle:
        count = struct.unpack("<Q", handle.read(8))[0]
        for _ in range(count):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", handle.read(24))
            model, parameter_count = CAMERA_MODELS[model_id]
            params = struct.unpack("<" + "d" * parameter_count,
                                   handle.read(8 * parameter_count))
            result[camera_id] = {
                "model": model, "width": width, "height": height, "params": params,
            }
    return result


def read_images(path: Path) -> list[dict]:
    result = []
    with path.open("rb") as handle:
        count = struct.unpack("<Q", handle.read(8))[0]
        for _ in range(count):
            fixed = struct.unpack("<i7di", handle.read(64))
            name = bytearray()
            while (value := handle.read(1)) != b"\x00":
                if not value:
                    raise RuntimeError(f"truncated COLMAP images file: {path}")
                name.extend(value)
            point_count = struct.unpack("<Q", handle.read(8))[0]
            handle.seek(point_count * 24, os.SEEK_CUR)
            result.append({
                "qvec": np.asarray(fixed[1:5]),
                "tvec": np.asarray(fixed[5:8]),
                "camera_id": fixed[8],
                "name": name.decode("utf-8"),
            })
    return sorted(result, key=lambda value: value["name"])


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ])


def write_cameras(sparse: Path, destination: Path) -> int:
    if not (sparse / "cameras.bin").exists() and (sparse / "0").is_dir():
        sparse = sparse / "0"
    cameras = read_cameras(sparse / "cameras.bin")
    images = read_images(sparse / "images.bin")
    payload = []
    for index, image in enumerate(images):
        camera = cameras[image["camera_id"]]
        params = camera["params"]
        if camera["model"] in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            fx = fy = params[0]
        else:
            fx, fy = params[:2]
        rotation = qvec_to_rotmat(image["qvec"])
        payload.append({
            "id": index,
            "img_name": Path(image["name"]).stem,
            "width": int(camera["width"]),
            "height": int(camera["height"]),
            "position": (-rotation.T @ image["tvec"]).tolist(),
            "rotation": rotation.T.tolist(),
            "fy": float(fy),
            "fx": float(fx),
        })
    destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return len(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", choices=["small_city", "campus"], required=True)
    parser.add_argument("--variant", choices=["scaffold", "full"], required=True)
    args = parser.parse_args()

    scene_root = args.raw_root / f"{args.scene}_scene"
    result_root = args.raw_root / f"{args.scene}_result"
    sparse = unique(scene_root, "sparse", "camera_calibration/aligned")
    # rglob only returns directories named sparse. If an archive has sparse/0,
    # unique() intentionally chooses its aligned parent rather than chunk models.
    scaffold_hits = [
        path for path in result_root.rglob("point_cloud.ply")
        if "scaffold/point_cloud/iteration_30000" in path.as_posix()
    ]
    if len(scaffold_hits) != 1:
        raise RuntimeError(f"expected one scaffold PLY, found {len(scaffold_hits)}")
    scaffold = scaffold_hits[0]
    ply = args.output / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.variant == "scaffold":
        count = pad_scaffold(scaffold, ply)
    else:
        hierarchy = unique(result_root, "merged.hier")
        count = flatten(hierarchy, ply)
    camera_count = write_cameras(sparse, args.output / "cameras.json")
    link = args.output / "point_cloud.ply"
    if not link.exists():
        link.symlink_to("point_cloud/iteration_30000/point_cloud.ply")
    (args.output / "cfg_args").write_text(
        "Namespace(sh_degree=3, source_path='', model_path='', images='images', "
        "resolution=-1, white_background=False, data_device='cuda', eval=False)\n",
        encoding="utf-8",
    )
    print(f"prepared H3DGS {args.scene} {args.variant}: "
          f"{count:,} Gaussians, {camera_count} cameras")


if __name__ == "__main__":
    main()
