#!/usr/bin/env python3
"""Freeze hashes and the exact paper camera subset without copying assets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1]
MANIFEST = DATA_DIR / "manifests" / "benchmark-76-v1.json"


def load_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def vertex_count(path: Path) -> int:
    with path.open("rb") as handle:
        for raw in handle:
            line = raw.decode("ascii").strip()
            if line.startswith("element vertex "):
                return int(line.rsplit(" ", 1)[1])
            if line == "end_header":
                break
    raise RuntimeError(f"vertex count not found in {path}")


def paper_rows(raw_root: Path) -> dict[tuple[str, str], list[dict]]:
    result: dict[tuple[str, str], list[dict]] = {}
    for path in sorted(raw_root.glob("*/camera_rows.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                result.setdefault((row["dataset"], row["scene"]), []).append(row)
    return result


def normalized_name(name: str) -> str:
    return Path(name).with_suffix("").as_posix().lower()


def camera_subset(cameras: list[dict], rows: list[dict], key: str) -> dict:
    by_exact = {str(camera["img_name"]).lower(): index
                for index, camera in enumerate(cameras)}
    by_stem: dict[str, list[int]] = {}
    for index, camera in enumerate(cameras):
        by_stem.setdefault(normalized_name(str(camera["img_name"])), []).append(index)
    selected = []
    for row in rows:
        name = row["img_name"]
        index = by_exact.get(name.lower())
        if index is None:
            candidates = by_stem.get(normalized_name(name), [])
            if len(candidates) != 1:
                raise RuntimeError(f"cannot map paper camera {name!r} in {key}")
            index = candidates[0]
        camera = cameras[index]
        selected.append({
            "index": index,
            "img_name": camera["img_name"],
            "benchmark_name": name,
            "width": int(row["width"]),
            "height": int(row["height"]),
        })
    return {
        "camera_json_count": len(cameras),
        "selection_count": len(selected),
        "selection": selected,
    }


def model_paths(models_root: Path, item: dict) -> tuple[Path, Path]:
    if item["bucket"] == "flashgs_data":
        root = models_root / "flashgs_data" / item["id"]
    else:
        root = models_root / "trained_3dgs" / item["bucket"] / item["id"]
    return (
        root / "point_cloud" / "iteration_30000" / "point_cloud.ply",
        root / "cameras.json",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--benchmark-raw", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=DATA_DIR / "manifests")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    manifest = load_json(MANIFEST)
    rows = paper_rows(args.benchmark_raw)
    paths = []
    for item in manifest["targets"]:
        ply, cameras = model_paths(args.models_root, item)
        if not ply.is_file() or not cameras.is_file():
            raise RuntimeError(f"paper artifact missing for {item['bucket']}/{item['id']}")
        paths.extend([ply, cameras])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        hashes = dict(zip(paths, pool.map(digest, paths)))

    references, subsets = [], []
    for item in manifest["targets"]:
        key_tuple = (item["bucket"], item["id"])
        key = "/".join(key_tuple)
        if key_tuple not in rows:
            raise RuntimeError(f"paper camera rows missing for {key}")
        ply, camera_path = model_paths(args.models_root, item)
        cameras = load_json(camera_path)
        resolutions = sorted({
            (int(camera["width"]), int(camera["height"])) for camera in cameras
        })
        references.append({
            "bucket": item["bucket"],
            "id": item["id"],
            "camera_count": len(cameras),
            "resolutions": [{"width": width, "height": height}
                            for width, height in resolutions],
            "point_cloud": {
                "sha256": hashes[ply],
                "bytes": ply.stat().st_size,
                "vertices": vertex_count(ply),
            },
            "cameras": {
                "sha256": hashes[camera_path],
                "bytes": camera_path.stat().st_size,
            },
        })
        subset = camera_subset(cameras, rows[key_tuple], key)
        subset.update({"bucket": item["bucket"], "id": item["id"]})
        subsets.append(subset)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference_out = args.output_dir / "reference-artifacts-76-v1.json"
    cameras_out = args.output_dir / "cameras-76-v1.json"
    reference_out.write_text(json.dumps({
        "schema_version": 1,
        "benchmark": manifest["benchmark"],
        "purpose": "identity fingerprints for the exact paper artifacts",
        "targets": references,
    }, indent=2) + "\n", encoding="utf-8")
    cameras_out.write_text(json.dumps({
        "schema_version": 1,
        "benchmark": manifest["benchmark"],
        "selection_rule": manifest["protocol"]["camera_selection"],
        "targets": subsets,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {reference_out}")
    print(f"wrote {cameras_out}")


if __name__ == "__main__":
    main()
