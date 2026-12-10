#!/usr/bin/env python3
"""Self-render WorldEngine MTGS-derived static 3DGS training images on GPU 0."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def focal2fov(focal: float, pixels: int) -> float:
    return 2 * math.atan(pixels / (2 * focal))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gaussian-splatting", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--jpeg-quality", type=int, default=92)
    parser.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    sys.path.insert(0, str(args.gaussian_splatting))
    from diff_gaussian_rasterization import (  # noqa: PLC0415
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )
    from scene.gaussian_model import GaussianModel  # noqa: PLC0415
    from utils.graphics_utils import (  # noqa: PLC0415
        getProjectionMatrix,
        getWorld2View2,
    )

    cameras_path = args.scene_dir / "cameras.json"
    cameras = json.loads(cameras_path.read_text(encoding="utf-8"))
    if args.limit:
        cameras = cameras[:args.limit]
    images = args.out_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    ply = (
        args.scene_dir
        / "point_cloud"
        / f"iteration_{args.iteration}"
        / "point_cloud.ply"
    )
    if not ply.is_file():
        raise SystemExit(f"PLY not found: {ply}")

    gaussians = GaussianModel(args.sh_degree)
    gaussians.load_ply(str(ply))
    print(f"loaded {gaussians.get_xyz.shape[0]:,} Gaussians from {ply}")
    background = torch.zeros(3, dtype=torch.float32, device="cuda")

    for index, camera in enumerate(cameras):
        rotation = np.asarray(camera["rotation"], dtype=np.float64)
        position = np.asarray(camera["position"], dtype=np.float64)
        translation = -rotation.T @ position
        width = int(camera["width"])
        height = int(camera["height"])
        fovx = focal2fov(float(camera["fx"]), width)
        fovy = focal2fov(float(camera["fy"]), height)
        world_view = (
            torch.from_numpy(getWorld2View2(rotation, translation))
            .float()
            .transpose(0, 1)
            .cuda()
        )
        projection = getProjectionMatrix(
            znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy
        ).transpose(0, 1).cuda()
        full_projection = (
            world_view.unsqueeze(0)
            .bmm(projection.unsqueeze(0))
            .squeeze(0)
        )
        camera_position = world_view.inverse()[3, :3]
        setting_values = dict(
            image_height=height,
            image_width=width,
            tanfovx=math.tan(fovx * 0.5),
            tanfovy=math.tan(fovy * 0.5),
            bg=background,
            scale_modifier=1.0,
            viewmatrix=world_view,
            projmatrix=full_projection,
            sh_degree=gaussians.active_sh_degree,
            campos=camera_position,
            prefiltered=False,
            debug=False,
        )
        if "antialiasing" in GaussianRasterizationSettings._fields:
            setting_values["antialiasing"] = False
        settings = GaussianRasterizationSettings(**setting_values)
        rasterizer = GaussianRasterizer(raster_settings=settings)
        means = gaussians.get_xyz
        with torch.no_grad():
            rendered = rasterizer(
                means3D=means,
                means2D=torch.zeros_like(means, requires_grad=False),
                shs=gaussians.get_features,
                colors_precomp=None,
                opacities=gaussians.get_opacity,
                scales=gaussians.get_scaling,
                rotations=gaussians.get_rotation,
                cov3D_precomp=None,
            )[0].clamp(0, 1)
        pixels = (
            rendered.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5
        ).astype(np.uint8)
        Image.fromarray(pixels).save(
            images / f"{camera['img_name']}.jpg",
            quality=args.jpeg_quality,
        )
        if (index + 1) % 50 == 0 or index + 1 == len(cameras):
            print(f"rendered {index + 1}/{len(cameras)}")

    (args.out_dir / "cameras.json").write_text(
        json.dumps(cameras, indent=2), encoding="utf-8"
    )
    if not args.limit:
        (args.out_dir / ".render-complete").write_text(
            f"{len(cameras)} images\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
