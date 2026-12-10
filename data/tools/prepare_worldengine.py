#!/usr/bin/env python3
"""Convert one official WorldEngine MTGS asset to static INRIA 3DGS layout."""

from __future__ import annotations

import argparse
import datetime
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from pyquaternion import Quaternion


PLY_FIELDS = (
    ["x", "y", "z", "nx", "ny", "nz"]
    + [f"f_dc_{index}" for index in range(3)]
    + [f"f_rest_{index}" for index in range(45)]
    + ["opacity", "scale_0", "scale_1", "scale_2"]
    + [f"rot_{index}" for index in range(4)]
)


class RestrictedUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("datetime", "date"): datetime.date,
        ("numpy", "dtype"): np.dtype,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
        ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
        ("pyquaternion.quaternion", "Quaternion"): Quaternion,
    }

    def find_class(self, module: str, name: str) -> object:
        key = (module, name)
        if key not in self.ALLOWED:
            raise pickle.UnpicklingError(
                f"blocked unexpected global in WorldEngine metadata: {module}.{name}"
            )
        return self.ALLOWED[key]


def load_video_scene(path: Path) -> dict:
    with path.open("rb") as handle:
        payload = RestrictedUnpickler(handle).load()
    if not isinstance(payload, dict) or len(payload) != 1:
        raise RuntimeError(f"unexpected video_scene_dict structure: {path}")
    return next(iter(payload.values()))


def write_cameras(video_scene: dict, destination: Path) -> int:
    cameras = []
    for frame in video_scene["frame_infos"]:
        if frame.get("skipped"):
            continue
        for camera in frame["cams"].values():
            if not camera.get("valid", True):
                continue
            colmap = camera["colmap_param"]
            intrinsic = np.asarray(camera["cam_intrinsic"])
            cameras.append(
                {
                    "id": len(cameras),
                    "img_name": camera["token"],
                    "width": 1920,
                    "height": 1120,
                    "position": np.asarray(
                        colmap["sensor2global_translation"], dtype=np.float64
                    ).tolist(),
                    "rotation": colmap[
                        "sensor2global_rotation"
                    ].rotation_matrix.tolist(),
                    "fy": float(intrinsic[1, 1]),
                    "fx": float(intrinsic[0, 0]),
                }
            )
    destination.write_text(
        json.dumps(cameras, indent=2), encoding="utf-8"
    )
    return len(cameras)


def state_tensor(state: dict, name: str) -> torch.Tensor:
    value = state.get(f"gauss_params.{name}")
    if not isinstance(value, torch.Tensor):
        raise RuntimeError(f"missing MTGS tensor gauss_params.{name}")
    return value.detach().cpu()


def write_ply(checkpoint: Path, destination: Path, chunk_size: int) -> int:
    # This is a pinned, publisher-provided checkpoint.  weights_only=False is
    # required because its config contains a NumPy translation array.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    components = []
    for name in ("background", "skybox"):
        component = payload.get(name)
        if not isinstance(component, dict):
            raise RuntimeError(f"MTGS checkpoint has no {name} component")
        config = component.get("config", {})
        if config.get("sh_degree") != 3:
            raise RuntimeError(f"expected SH degree 3 in {name}")
        state = component.get("state_dict")
        means = state_tensor(state, "means")
        components.append((name, state, int(means.shape[0])))

    total = sum(count for _, _, count in components)
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {total}",
        *[f"property float {name}" for name in PLY_FIELDS],
        "end_header",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with partial.open("wb") as handle:
        handle.write(("\n".join(header) + "\n").encode("ascii"))
        for component_name, state, count in components:
            means = state_tensor(state, "means")
            dc = state_tensor(state, "features_dc")
            rest = state_tensor(state, "features_rest")
            opacity = state_tensor(state, "opacities")
            scales = state_tensor(state, "scales")
            quaternions = state_tensor(state, "quats")
            if rest.shape[1:] != (15, 3):
                raise RuntimeError(
                    f"unexpected {component_name} SH shape: {tuple(rest.shape)}"
                )
            for start in range(0, count, chunk_size):
                stop = min(start + chunk_size, count)
                values = np.empty((stop - start, len(PLY_FIELDS)), dtype="<f4")
                values[:, 0:3] = means[start:stop].numpy()
                values[:, 3:6] = 0
                values[:, 6:9] = dc[start:stop].numpy()
                values[:, 9:54] = (
                    rest[start:stop].permute(0, 2, 1).reshape(-1, 45).numpy()
                )
                values[:, 54:55] = opacity[start:stop].numpy()
                values[:, 55:58] = scales[start:stop].numpy()
                values[:, 58:62] = quaternions[start:stop].numpy()
                handle.write(values.tobytes())
    partial.replace(destination)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    args = parser.parse_args()

    scene = args.asset_dir.name
    checkpoint = args.asset_dir / "background" / f"{scene}.ckpt"
    metadata = args.asset_dir / "video_scene_dict.pkl"
    if not checkpoint.is_file() or not metadata.is_file():
        raise SystemExit(f"incomplete WorldEngine asset: {args.asset_dir}")

    ply = (
        args.output
        / "point_cloud"
        / "iteration_30000"
        / "point_cloud.ply"
    )
    cameras = args.output / "cameras.json"
    args.output.mkdir(parents=True, exist_ok=True)
    count = write_ply(checkpoint, ply, args.chunk_size)
    camera_count = write_cameras(load_video_scene(metadata), cameras)
    link = args.output / "point_cloud.ply"
    if not link.exists() and not link.is_symlink():
        link.symlink_to("point_cloud/iteration_30000/point_cloud.ply")
    (args.output / "cfg_args").write_text(
        "Namespace(sh_degree=3, source_path='', model_path='', images='images', "
        "resolution=-1, white_background=False, data_device='cuda', eval=False)\n",
        encoding="utf-8",
    )
    print(
        f"prepared WorldEngine static source {scene}: "
        f"{count:,} Gaussians, {camera_count} cameras"
    )


if __name__ == "__main__":
    main()
