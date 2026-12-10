#!/usr/bin/env python3
"""Isolated E2E timing worker for PolySplat and pristine upstream FlashGS."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import statistics
import sys

import torch


def emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def find_ply(model_path: str, iteration: int) -> str:
    for candidate_iteration in (iteration, 30000, 7000, 15000):
        path = os.path.join(
            model_path,
            "point_cloud",
            f"iteration_{candidate_iteration}",
            "point_cloud.ply",
        )
        if os.path.exists(path):
            return path
    direct = os.path.join(model_path, "point_cloud.ply")
    if os.path.exists(direct):
        return direct
    raise FileNotFoundError(f"no point_cloud.ply under {model_path}")


def select_cameras(cameras: list, which: str) -> list:
    if which == "first":
        return cameras[:1]
    if which == "all":
        return cameras
    if which.isdigit():
        return cameras[: int(which)]
    if which.startswith("stride:"):
        count = int(which.split(":", 1)[1])
        total = len(cameras)
        if count <= 0 or count >= total:
            return cameras
        step = (total - 1) / (count - 1) if count > 1 else 0
        indices = []
        seen = set()
        for index in range(count):
            selected = round(index * step)
            if selected not in seen:
                seen.add(selected)
                indices.append(selected)
        return [cameras[index] for index in indices]
    raise ValueError(f"bad camera selection: {which!r}")


def build_rasterizer(backend, Rasterizer, scene, max_num_rendered, max_num_tiles):
    if backend == "flashgs":
        return Rasterizer(scene, max_num_rendered, max_num_tiles)

    # The measured PolySplat variant is the fused E2E path. Its public forward
    # method only needs the baseline key/sort and preprocess buffers below.
    # Building that subset avoids allocating gather, ES, tile-reordering, and
    # per-kernel-only buffers outside the timed region. Those unused buffers
    # otherwise make the 56M-Gaussian campus_full model exceed a 24 GB 4090.
    import polysplat

    # Fused E2E consumes the FP16 SH copy exclusively.
    scene.shs = None
    torch.cuda.empty_cache()

    rasterizer = Rasterizer.__new__(Rasterizer)
    device = scene.device
    rasterizer.gaussian_keys_unsorted = torch.zeros(
        max_num_rendered, device=device, dtype=torch.int64
    )
    rasterizer.gaussian_values_unsorted = torch.zeros(
        max_num_rendered, device=device, dtype=torch.int32
    )
    rasterizer.gaussian_keys_sorted = torch.zeros(
        max_num_rendered, device=device, dtype=torch.int64
    )
    rasterizer.gaussian_values_sorted = torch.zeros(
        max_num_rendered, device=device, dtype=torch.int32
    )
    rasterizer.MAX_NUM_RENDERED = max_num_rendered
    rasterizer.MAX_NUM_TILES = max_num_tiles
    rasterizer.SORT_BUFFER_SIZE = polysplat.ops.get_sort_buffer_size(
        max_num_rendered
    )
    rasterizer.list_sorting_space = torch.zeros(
        rasterizer.SORT_BUFFER_SIZE, device=device, dtype=torch.int8
    )
    rasterizer.curr_offset = torch.zeros(1, device=device, dtype=torch.int32)
    rasterizer.points_xy = torch.zeros(
        (scene.num_vertex, 2), device=device, dtype=torch.float32
    )
    rasterizer.rgb_depth = torch.zeros(
        (scene.num_vertex, 4), device=device, dtype=torch.float32
    )
    rasterizer.conic_opacity = torch.zeros(
        (scene.num_vertex, 4), device=device, dtype=torch.float32
    )
    rasterizer.enable_es = False
    rasterizer._out_color = None
    rasterizer._auto_render_choice = None
    return rasterizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend", required=True, choices=("polysplat", "flashgs")
    )
    parser.add_argument("--scene", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cameras", default="stride:20")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--max-num-rendered", type=int, default=2**27)
    parser.add_argument("--max-num-tiles", type=int, default=2**20)
    parser.add_argument(
        "--polysplat-variant",
        default="preranges_smem_persistent_lite_e2e",
    )
    args = parser.parse_args()

    scene_name = os.path.basename(args.scene.rstrip("/"))
    try:
        # Import after the orchestrator sets cwd/PYTHONPATH to the selected
        # backend tree. Both projects intentionally expose the same wrapper API.
        from example import Camera, Rasterizer, Scene

        device = torch.device("cuda:0")
        background = torch.zeros(3, dtype=torch.float32)
        ply_path = find_ply(args.scene, args.iteration)
        scene = Scene(device)
        with contextlib.redirect_stdout(io.StringIO()):
            scene.loadPly(ply_path)
        with open(os.path.join(args.scene, "cameras.json")) as camera_file:
            cameras_json = json.load(camera_file)
        cameras = select_cameras(
            [Camera(camera) for camera in cameras_json], args.cameras
        )
        rasterizer = build_rasterizer(
            args.backend,
            Rasterizer,
            scene,
            args.max_num_rendered,
            args.max_num_tiles,
        )

        emit(
            {
                "type": "meta",
                "backend": args.backend,
                "dataset": args.dataset,
                "scene": scene_name,
                "scene_path": args.scene,
                "ply": ply_path,
                "num_vertex": scene.num_vertex,
                "camera_count": len(cameras),
                "warmup": args.warmup,
                "runs": args.runs,
                "device": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
            }
        )

        def forward(camera):
            if args.backend == "polysplat":
                return rasterizer.forward(
                    scene,
                    camera,
                    background,
                    render_variant=args.polysplat_variant,
                )
            return rasterizer.forward(scene, camera, background)

        for camera in cameras:
            for _ in range(args.warmup):
                forward(camera)
            torch.cuda.synchronize()

            samples = []
            for _ in range(args.runs):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                forward(camera)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))

            emit(
                {
                    "type": "row",
                    "backend": args.backend,
                    "dataset": args.dataset,
                    "scene": scene_name,
                    "img_name": camera.img_name,
                    "width": camera.width,
                    "height": camera.height,
                    "num_vertex": scene.num_vertex,
                    "mean_ms": statistics.fmean(samples),
                    "median_ms": statistics.median(samples),
                    "std_ms": (
                        statistics.stdev(samples)
                        if len(samples) > 1
                        else 0.0
                    ),
                    "min_ms": min(samples),
                    "max_ms": max(samples),
                }
            )
        emit(
            {
                "type": "done",
                "backend": args.backend,
                "dataset": args.dataset,
                "scene": scene_name,
            }
        )
        return 0
    except Exception as error:
        emit(
            {
                "type": "error",
                "backend": args.backend,
                "dataset": args.dataset,
                "scene": scene_name,
                "error": f"{type(error).__name__}: {error}",
            }
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
