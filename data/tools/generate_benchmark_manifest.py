#!/usr/bin/env python3
"""Generate the checked-in, human-reviewable 76-target manifest."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manifests" / "benchmark-76-v1.json"


def target(bucket: str, name: str, profile: str, source_scene: str | None = None) -> dict:
    canonical = bucket == "flashgs_data"
    output = (
        f"flashgs_data/{name}"
        if canonical
        else f"trained_3dgs/{bucket}/{name}"
    )
    return {
        "bucket": bucket,
        "id": name,
        "source_scene": source_scene or name.removesuffix("_30k").removesuffix("_full"),
        "profile": profile,
        "output": output,
    }


CANONICAL = [
    "bicycle", "bonsai", "counter", "drjohnson", "flowers", "garden",
    "kitchen", "playroom", "room", "stump", "train", "treehill", "truck",
]
LLFF = ["fern", "flower", "fortress", "horns", "leaves", "orchids", "room", "trex"]
NERFSTUDIO = [
    "bww_entrance", "campanelle", "desolation", "dozer", "egypt",
    "floating-tree", "library", "person", "plane", "redwoods2", "storefront",
    "vegetation",
]
SEATHRU = ["curasao", "iui3", "japanese-gradens", "panama"]
TANKS = [
    "auditorium", "ballroom", "barn", "caterpillar", "church", "courthouse",
    "courtroom", "family", "francis", "horse", "ignatius", "lighthouse",
    "m60", "meetingroom", "museum", "palace", "panther", "playground",
    "temple", "train", "truck",
]
WORLDENGINE = [
    "2021.05.25.14.16.10_veh-35_00083_00485-0c318d7923d15b78_30k",
    "2021.05.25.14.16.10_veh-35_00083_00485-24567f5ad57455c4_30k",
    "2021.05.25.14.16.10_veh-35_00083_00485-34f30283d3bd53ec_30k",
]


PROFILES = {
    "canonical": {
        "availability": "automatic",
        "constructor": "official_pretrained",
        "fetcher": "graphdeco_models",
        "source": "https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip",
        "train": None,
    },
    "llff": {
        "availability": "automatic",
        "constructor": "train_3dgs",
        "fetcher": "nerfbaselines",
        "dataset": "llff",
        "source": "https://github.com/Fyusion/LLFF",
        "adapter": "llff",
        "train": {"images": "images_4", "resolution": 1, "eval": False, "data_device": "cuda"},
    },
    "eyeful": {
        "availability": "automatic",
        "constructor": "train_3dgs",
        "fetcher": "eyeful_s3",
        "source": "s3://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15/EyefulTower/{scene}/colmap",
        "adapter": "direct_colmap",
        "train": {"images": "images", "resolution": 4, "eval": True, "data_device": "cuda"},
    },
    "mill19": {
        "availability": "automatic",
        "constructor": "train_3dgs",
        "fetcher": "mill19",
        "source": "https://storage.cmusatyalab.org/mega-nerf-data/{scene}-pixsfm.tgz",
        "adapter": "meganerf",
        "train": {"images": "images", "resolution": -1, "eval": True, "data_device": "cuda"},
    },
    "nerfstudio": {
        "availability": "automatic",
        "constructor": "train_3dgs",
        "fetcher": "nerfbaselines",
        "dataset": "nerfstudio",
        "source": "https://docs.nerf.studio/quickstart/first_nerf.html#downloading-data",
        "adapter": "nerfstudio",
        "train": {"images": "images_2", "resolution": 1, "eval": False, "data_device": "cuda"},
    },
    "seathru": {
        "availability": "automatic",
        "constructor": "train_3dgs",
        "fetcher": "nerfbaselines",
        "dataset": "seathru-nerf",
        "source": "https://sea-thru-nerf.github.io/",
        "adapter": "seathru",
        "train": {"images": "images_wb", "resolution": 1, "eval": False, "data_device": "cuda"},
    },
    "tanks": {
        "availability": "manual_terms",
        "constructor": "train_3dgs",
        "fetcher": "nerfbaselines",
        "dataset": "tanksandtemples",
        "source": "https://www.tanksandtemples.org/download/",
        "adapter": "sparse_2",
        "requires": ["accept_restricted", "allow_community_mirrors"],
        "train": {"images": "images_2", "resolution": 1, "eval": False, "data_device": "cuda"},
    },
    "dl3dv": {
        "availability": "manual_terms",
        "constructor": "train_3dgs",
        "fetcher": "manual",
        "source": "https://github.com/DL3DV-10K/Dataset",
        "adapter": "direct_colmap",
        "train": {"images": "images", "resolution": 1, "eval": True, "data_device": "cpu"},
    },
    "urban": {
        "availability": "manual_terms",
        "constructor": "train_3dgs",
        "fetcher": "manual",
        "source": "https://github.com/Linxius/UrbanScene3D",
        "adapter": "direct_colmap",
        "train": {"images": "images", "resolution": -1, "eval": False, "data_device": "cuda"},
    },
    "h3dgs_30k": {
        "availability": "automatic",
        "constructor": "h3dgs_scaffold",
        "fetcher": "h3dgs",
        "source_scene": "https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/full_scenes/{scene}.zip",
        "source_result": "https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/results/{scene}.zip",
        "train": None,
    },
    "h3dgs_full": {
        "availability": "automatic",
        "constructor": "h3dgs_hierarchy",
        "fetcher": "h3dgs",
        "source_scene": "https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/full_scenes/{scene}.zip",
        "source_result": "https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/results/{scene}.zip",
        "train": None,
    },
    "worldengine": {
        "availability": "manual_terms",
        "constructor": "worldengine_retrain",
        "fetcher": "worldengine_hf",
        "source": "https://huggingface.co/datasets/OpenDriveLab/WorldEngine",
        "archive": "https://huggingface.co/datasets/OpenDriveLab/WorldEngine/resolve/97ea601ead247616edb8dc149e2c444c09127a7d/data/sim_engine/assets/navtest/assets/part001.tar.gz",
        "archive_path": "data/sim_engine/assets/navtest/assets/part001.tar.gz",
        "archive_sha256": "047e5b5305cb7b146b837c94f3bcb163173bf576ba6e9f325888e563ff8d61a5",
        "asset_sha256": {
            "2021.05.25.14.16.10_veh-35_00083_00485-0c318d7923d15b78": {
                "checkpoint": "fc7d7e45b63082052af48604cc501220a8d4007ec60f9c4480d1b069e6a02bee",
                "video_scene_dict": "edecde1393cc309b66fc593b45b38beaf84f8aa158d83e9d8d938811698d02b0",
            },
            "2021.05.25.14.16.10_veh-35_00083_00485-24567f5ad57455c4": {
                "checkpoint": "508675a8deccf62a21300c99bbe8598510d29d1efdb88162277f5f30e534832c",
                "video_scene_dict": "1b0387a665d1636a1fd8d1838c82bfe607944989145ddf1ce20d18850ae23cf9",
            },
            "2021.05.25.14.16.10_veh-35_00083_00485-34f30283d3bd53ec": {
                "checkpoint": "47566ddc2fc22a9d9f5efac57b43411c28d63a79f3bd0b6419fe68154589590b",
                "video_scene_dict": "57ff349999db435d2cd728fa3c62e9b4a3935ef6ddb0e46e8e9f091095a99576",
            },
        },
        "license": "CC-BY-NC-SA-4.0",
        "requires": ["accept_restricted"],
        "train": {
            "images": "images",
            "resolution": -1,
            "eval": False,
            "data_device": "cuda",
        },
    },
    "zipnerf": {
        "availability": "automatic",
        "constructor": "train_3dgs",
        "fetcher": "nerfbaselines",
        "dataset": "zipnerf",
        "source": "https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/{scene}.zip",
        "adapter": "sparse_2",
        "train": {"images": "images_2", "resolution": 1, "eval": False, "data_device": "cuda"},
    },
}


def make_targets() -> list[dict]:
    items: list[dict] = []
    items += [
        target("dl3dv", "032dee9f_30k", "dl3dv",
               "032dee9fb0a8bc1b90871dc5fe950080d0bcd3caf166447f44e60ca50ac04ec7"),
        target("dl3dv", "073f5a9b_30k", "dl3dv",
               "073f5a9b983ced6fb28b23051260558b165f328a16b2d33fe20585b7ee4ad561"),
    ]
    items += [target("eyeful", f"{x}_30k", "eyeful", x) for x in ["riverview", "table"]]
    items += [target("flashgs_data", x, "canonical", x) for x in CANONICAL]
    items += [
        target("h3dgs", "campus_30k", "h3dgs_30k", "campus"),
        target("h3dgs", "campus_full", "h3dgs_full", "campus"),
        target("h3dgs", "small_city_30k", "h3dgs_30k", "small_city"),
        target("h3dgs", "small_city_full", "h3dgs_full", "small_city"),
    ]
    items += [target("llff", f"{x}_30k", "llff", x) for x in LLFF]
    items += [target("mill19", f"{x}_30k", "mill19", x) for x in ["building", "rubble"]]
    items += [target("nerfstudio", f"{x}_30k", "nerfstudio", x) for x in NERFSTUDIO]
    items += [target("seathru-nerf", f"{x}_30k", "seathru", x) for x in SEATHRU]
    items += [target("tanksandtemples", f"{x}_30k", "tanks", x) for x in TANKS]
    items += [target("urbanscene3d", "residence_30k", "urban", "residence")]
    items += [target("worldengine_navtest", x, "worldengine", x.removesuffix("_30k"))
              for x in WORLDENGINE]
    items += [target("zipnerf", f"{x}_30k", "zipnerf", x)
              for x in ["alameda", "berlin", "london", "nyc"]]
    return items


def main() -> None:
    targets = make_targets()
    assert len(targets) == 76
    assert len({(x["bucket"], x["id"]) for x in targets}) == 76
    states = {"automatic": 0, "manual_terms": 0, "unavailable": 0}
    for item in targets:
        states[PROFILES[item["profile"]]["availability"]] += 1
    assert states == {"automatic": 49, "manual_terms": 27, "unavailable": 0}

    payload = {
        "schema_version": 1,
        "benchmark": "polysplat-76-v1",
        "target_count": 76,
        "availability_counts": states,
        "protocol": {
            "default_camera_count": 20,
            "camera_selection": "uniform_indices_including_endpoints",
            "exceptions": {"seathru-nerf/panama_30k": 18},
            "warmup_per_camera": 10,
            "measurements_per_camera": 50,
            "timer": "CUDA events",
        },
        "profiles": PROFILES,
        "targets": targets,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(targets)} targets)")


if __name__ == "__main__":
    main()
