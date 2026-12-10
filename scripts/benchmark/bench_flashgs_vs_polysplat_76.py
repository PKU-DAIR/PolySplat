#!/usr/bin/env python3
"""Benchmark pristine upstream FlashGS against PolySplat on 76 targets.

Each (target, backend) runs in a fresh subprocess. This prevents an upstream
CUDA failure on one target from contaminating later targets and makes the run
resumable from the per-backend event files.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


DATASETS = [
    "dl3dv",
    "eyeful",
    "flashgs_data",
    "h3dgs",
    "llff",
    "mill19",
    "nerfstudio",
    "seathru-nerf",
    "tanksandtemples",
    "urbanscene3d",
    "worldengine_navtest",
    "zipnerf",
]
BACKENDS = ("polysplat", "flashgs")
EXPECTED_FLASHGS_ORIGIN = "https://github.com/InternLandMark/FlashGS.git"
EXPECTED_FLASHGS_COMMIT = "cdfc4e4002318423eda356eed02df8e01fa32cb6"

# This repository. Every other tree is resolved relative to POLYSPLAT_REPOS_ROOT
# (the directory the comparator checkouts live in) or overridden on the command
# line, so nothing here is tied to one machine's directory layout.
POLYSPLAT_DIR = Path(__file__).resolve().parents[2]
REPOS_ROOT = Path(os.environ.get("POLYSPLAT_REPOS_ROOT", POLYSPLAT_DIR.parent))


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def geometric_mean(values: list[float]) -> float | None:
    valid = [value for value in values if value > 0 and math.isfinite(value)]
    if not valid:
        return None
    return math.exp(statistics.fmean(math.log(value) for value in valid))


def run_text(command: list[str], cwd: Path | None = None) -> tuple[int, str]:
    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode, result.stdout.strip()


def git_info(path: Path) -> dict:
    def git(*arguments: str) -> tuple[int, str]:
        return run_text(
            [
                "git",
                "-c",
                f"safe.directory={path}",
                "-C",
                str(path),
                *arguments,
            ]
        )

    _, head = git("rev-parse", "HEAD")
    _, origin = git("remote", "get-url", "origin")
    _, status = git("status", "--short")
    _, tracked_status = git("status", "--short", "--untracked-files=no")
    _, diff = git("diff", "--binary")
    return {
        "path": str(path.resolve()),
        "head": head,
        "origin": origin,
        "status_porcelain": status,
        "tracked_status_porcelain": tracked_status,
        "tracked_clean": not tracked_status,
        "tracked_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
    }


def retarget_scene(raw: str, data_root: Path) -> Path:
    direct = Path(raw)
    if direct.is_dir():
        return direct.resolve()
    mappings = [
        ("/trained_3dgs/", data_root / "trained_3dgs"),
        ("/flashgs_data/", data_root / "flashgs_data"),
        ("/FlashGS/data/", data_root / "flashgs_data"),
    ]
    for marker, base in mappings:
        if marker in raw:
            return (base / raw.split(marker, 1)[1]).resolve()
    return direct


def collect_targets_from_configs(
    config_root: Path,
    data_root: Path,
    selected_datasets: set[str],
) -> list[dict]:
    targets = []
    missing = []
    for dataset in DATASETS:
        if dataset not in selected_datasets:
            continue
        config_path = config_root / f"{dataset}.json"
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        config = json.loads(config_path.read_text())
        for raw_scene in config.get("scenes", []):
            scene = retarget_scene(raw_scene, data_root)
            target = {
                "dataset": dataset,
                "target": scene.name,
                "scene": str(scene),
                "source_scene": raw_scene,
            }
            targets.append(target)
            if not scene.is_dir():
                missing.append(target)
    if missing:
        details = "\n".join(
            f"  {item['dataset']}/{item['target']}: {item['scene']}"
            for item in missing
        )
        raise SystemExit(f"missing benchmark targets:\n{details}")
    return targets


def collect_targets_from_manifest(
    manifest_path: Path,
    data_root: Path,
    selected_datasets: set[str],
) -> list[dict]:
    manifest = json.loads(manifest_path.read_text())
    targets = []
    missing = []
    for item in manifest.get("targets", []):
        dataset = item["bucket"]
        if dataset not in selected_datasets:
            continue
        scene = (data_root / item["output"]).resolve()
        target = {
            "dataset": dataset,
            "target": item["id"],
            "scene": str(scene),
        }
        targets.append(target)
        if not scene.is_dir():
            missing.append(target)
    if missing:
        details = "\n".join(
            f"  {item['dataset']}/{item['target']}: {item['scene']}"
            for item in missing
        )
        raise SystemExit(f"missing benchmark targets:\n{details}")
    return targets


def parse_events(stdout: str) -> tuple[list[dict], list[str]]:
    events = []
    noise = []
    for line in stdout.splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            noise.append(line)
    return events, noise


def redact_local_paths(value: str, args: argparse.Namespace) -> str:
    replacements = (
        (args.polysplat_dir, "<polysplat-dir>"),
        (args.flashgs_dir, "<flashgs-dir>"),
        (args.data_root, "<data-root>"),
        (args.output, "<output>"),
        (Path.home(), "<home>"),
    )
    result = value
    for path, label in replacements:
        result = result.replace(str(path), label)
    return result


def gpu_precheck(gpu: str) -> None:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit("nvidia-smi precheck failed")
    selected = None
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and fields[0] == gpu:
            selected = (int(fields[1]), int(fields[2]))
            break
    if selected is None:
        raise SystemExit(f"GPU {gpu} not found")
    utilization, memory_used = selected
    if utilization > 5 or memory_used > 1024:
        raise SystemExit(
            f"GPU {gpu} is busy: utilization={utilization}%, "
            f"memory_used={memory_used} MiB"
        )


def backend_event_path(output: Path, target: dict, backend: str) -> Path:
    return (
        output
        / "events"
        / target["dataset"]
        / target["target"]
        / f"{backend}.json"
    )


def load_completed_event(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("returncode") == 0 and payload.get("rows"):
        return payload
    return None


def run_backend(
    *,
    backend: str,
    target: dict,
    tree: Path,
    worker: Path,
    output: Path,
    args: argparse.Namespace,
) -> dict:
    event_path = backend_event_path(output, target, backend)
    completed = load_completed_event(event_path) if args.resume else None
    if completed:
        return completed

    command = [
        sys.executable,
        str(worker),
        "--backend",
        backend,
        "--scene",
        target["scene"],
        "--dataset",
        target["dataset"],
        "--cameras",
        args.cameras,
        "--warmup",
        str(args.warmup),
        "--runs",
        str(args.runs),
        "--polysplat-variant",
        args.polysplat_variant,
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.gpu
    env["PYTHONPATH"] = str(tree)
    env["PYTHONUNBUFFERED"] = "1"
    if backend == "polysplat" and args.polysplat_hopper_flags is not None:
        env["POLYSPLAT_HOPPER_FLAGS"] = str(args.polysplat_hopper_flags)
    started = time.time()
    timed_out = False
    try:
        result = subprocess.run(
            command,
            cwd=tree,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=args.timeout,
        )
        returncode = result.returncode
        stdout = result.stdout
        stderr = result.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        returncode = 124
        stdout = error.stdout or ""
        stderr = (error.stderr or "") + "\nTIMEOUT"
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")

    events, noise = parse_events(stdout)
    rows = [event for event in events if event.get("type") == "row"]
    errors = [event for event in events if event.get("type") == "error"]
    record_identity = os.environ.get("POLYSPLAT_RECORD_IDENTITY") == "1"
    if not record_identity:
        noise = [redact_local_paths(line, args) for line in noise]
        stderr = redact_local_paths(stderr, args)
        for error in errors:
            if isinstance(error.get("error"), str):
                error["error"] = redact_local_paths(error["error"], args)
    payload = {
        "backend": backend,
        "dataset": target["dataset"],
        "target": target["target"],
        "scene": target["scene"] if record_identity else "<data-root>",
        "command": (
            command
            if record_identity
            else [redact_local_paths(value, args) for value in command]
        ),
        "started_utc": utc_now(),
        "elapsed_seconds": time.time() - started,
        "returncode": returncode,
        "timed_out": timed_out,
        "rows": rows,
        "errors": errors,
        "stdout_noise": noise,
        "stderr": stderr,
    }
    event_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = event_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(event_path)
    return payload


def summarize(
    output: Path,
    targets: list[dict],
    results: dict[tuple[str, str, str], dict],
    metadata: dict,
) -> dict:
    camera_rows = []
    target_rows = []
    for target in targets:
        key_prefix = (target["dataset"], target["target"])
        payloads = {
            backend: results.get((*key_prefix, backend), {})
            for backend in BACKENDS
        }
        indexed = {
            backend: {
                row["img_name"]: row for row in payload.get("rows", [])
            }
            for backend, payload in payloads.items()
        }
        matched_cameras = sorted(
            set(indexed["polysplat"]) & set(indexed["flashgs"])
        )
        for camera in matched_cameras:
            poly = indexed["polysplat"][camera]
            flash = indexed["flashgs"][camera]
            camera_rows.append(
                {
                    "dataset": target["dataset"],
                    "target": target["target"],
                    "img_name": camera,
                    "width": poly["width"],
                    "height": poly["height"],
                    "num_vertex": poly["num_vertex"],
                    "polysplat_ms": poly["mean_ms"],
                    "flashgs_ms": flash["mean_ms"],
                    "polysplat_speedup_vs_flashgs": (
                        flash["mean_ms"] / poly["mean_ms"]
                    ),
                }
            )
        poly_values = [
            indexed["polysplat"][camera]["mean_ms"]
            for camera in matched_cameras
        ]
        flash_values = [
            indexed["flashgs"][camera]["mean_ms"]
            for camera in matched_cameras
        ]
        poly_mean = statistics.fmean(poly_values) if poly_values else None
        flash_mean = statistics.fmean(flash_values) if flash_values else None
        error_parts = []
        for backend, payload in payloads.items():
            if payload.get("returncode") != 0:
                details = payload.get("errors") or [
                    {"error": payload.get("stderr", "").strip()[-500:]}
                ]
                error_parts.append(f"{backend}: {details}")
        target_rows.append(
            {
                "dataset": target["dataset"],
                "target": target["target"],
                "scene": target["target"],
                "matched_cameras": len(matched_cameras),
                "polysplat_mean_ms": poly_mean,
                "flashgs_mean_ms": flash_mean,
                "polysplat_speedup_vs_flashgs": (
                    flash_mean / poly_mean
                    if poly_mean is not None and flash_mean is not None
                    else None
                ),
                "polysplat_returncode": payloads["polysplat"].get(
                    "returncode"
                ),
                "flashgs_returncode": payloads["flashgs"].get("returncode"),
                "error": " | ".join(error_parts),
            }
        )

    with (output / "camera_summary.csv").open("w", newline="") as file:
        fields = list(camera_rows[0]) if camera_rows else [
            "dataset",
            "target",
            "img_name",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(camera_rows)

    with (output / "target_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(target_rows[0]))
        writer.writeheader()
        writer.writerows(target_rows)

    grouped = defaultdict(list)
    for row in target_rows:
        grouped[row["dataset"]].append(row)
    dataset_rows = []
    for dataset in DATASETS:
        rows = grouped.get(dataset, [])
        valid = [
            row
            for row in rows
            if row["polysplat_speedup_vs_flashgs"] is not None
        ]
        speedups = [
            row["polysplat_speedup_vs_flashgs"] for row in valid
        ]
        dataset_rows.append(
            {
                "dataset": dataset,
                "targets_configured": len(rows),
                "targets_matched": len(valid),
                "cameras_matched": sum(
                    row["matched_cameras"] for row in valid
                ),
                "polysplat_mean_ms": (
                    statistics.fmean(
                        row["polysplat_mean_ms"] for row in valid
                    )
                    if valid
                    else None
                ),
                "flashgs_mean_ms": (
                    statistics.fmean(
                        row["flashgs_mean_ms"] for row in valid
                    )
                    if valid
                    else None
                ),
                "mean_target_speedup": (
                    statistics.fmean(speedups) if speedups else None
                ),
                "polysplat_wins": sum(speedup > 1 for speedup in speedups),
            }
        )

    with (output / "dataset_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dataset_rows[0]))
        writer.writeheader()
        writer.writerows(dataset_rows)

    valid_dataset_speedups = [
        row["mean_target_speedup"]
        for row in dataset_rows
        if row["mean_target_speedup"] is not None
    ]
    valid_targets = [
        row
        for row in target_rows
        if row["polysplat_speedup_vs_flashgs"] is not None
    ]
    headline = geometric_mean(valid_dataset_speedups)
    summary = {
        "targets_configured": len(target_rows),
        "targets_matched": len(valid_targets),
        "targets_failed": len(target_rows) - len(valid_targets),
        "cameras_matched": len(camera_rows),
        "datasets_complete": sum(
            row["targets_configured"] > 0
            and row["targets_configured"] == row["targets_matched"]
            for row in dataset_rows
        ),
        "dataset_balanced_geomean_speedup": headline,
        "target_arithmetic_mean_speedup": (
            statistics.fmean(
                row["polysplat_speedup_vs_flashgs"]
                for row in valid_targets
            )
            if valid_targets
            else None
        ),
        "polysplat_target_wins": sum(
            row["polysplat_speedup_vs_flashgs"] > 1
            for row in valid_targets
        ),
        "generated_utc": utc_now(),
    }
    metadata["summary"] = summary
    (output / "meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    lines = [
        "# Pristine FlashGS vs PolySplat — 76-target benchmark\n\n",
        f"- Protocol: `{metadata['protocol']}`\n",
        f"- GPU: `{metadata['gpu_name']}`\n",
        f"- FlashGS origin: `{metadata['flashgs_git']['origin']}`\n",
        f"- FlashGS commit: `{metadata['flashgs_git']['head']}`\n",
        f"- FlashGS tracked source clean: "
        f"`{metadata['flashgs_git']['tracked_clean']}`\n",
        f"- Matched targets: **{summary['targets_matched']}/"
        f"{summary['targets_configured']}**\n",
        f"- Matched cameras: **{summary['cameras_matched']}**\n",
        f"- PolySplat target wins: **{summary['polysplat_target_wins']}/"
        f"{summary['targets_matched']}**\n",
    ]
    if headline is not None:
        lines.append(
            "- Dataset-balanced geometric-mean speedup "
            f"`FlashGS ms / PolySplat ms`: **{headline:.4f}x**\n"
        )
    lines.extend(
        [
            "\n## Per-dataset results\n\n",
            "| Dataset | Targets | Cameras | PolySplat ms | FlashGS ms | "
            "PolySplat speedup | Wins |\n",
            "|---|---:|---:|---:|---:|---:|---:|\n",
        ]
    )
    for row in dataset_rows:
        poly = (
            f"{row['polysplat_mean_ms']:.4f}"
            if row["polysplat_mean_ms"] is not None
            else "-"
        )
        flash = (
            f"{row['flashgs_mean_ms']:.4f}"
            if row["flashgs_mean_ms"] is not None
            else "-"
        )
        speedup = (
            f"{row['mean_target_speedup']:.4f}x"
            if row["mean_target_speedup"] is not None
            else "-"
        )
        lines.append(
            f"| {row['dataset']} | {row['targets_matched']}/"
            f"{row['targets_configured']} | {row['cameras_matched']} | "
            f"{poly} | {flash} | {speedup} | "
            f"{row['polysplat_wins']}/{row['targets_matched']} |\n"
        )
    failures = [row for row in target_rows if row["error"]]
    if failures:
        lines.extend(["\n## Failures\n\n"])
        for row in failures:
            lines.append(
                f"- `{row['dataset']}/{row['target']}`: {row['error']}\n"
            )
    (output / "summary.md").write_text("".join(lines))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--polysplat-dir",
        type=Path,
        default=POLYSPLAT_DIR,
        help="this repository (default: the checkout this script lives in)",
    )
    parser.add_argument(
        "--flashgs-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "POLYSPLAT_FLASHGS_BASELINE_DIR",
                REPOS_ROOT / "cmp" / "flashgs_upstream",
            )
        ),
        help="pristine upstream FlashGS checkout pinned to EXPECTED_FLASHGS_COMMIT",
    )
    parser.add_argument(
        "--config-root",
        type=Path,
        help="legacy directory holding one <dataset>.json comparator config per bucket",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=POLYSPLAT_DIR / "data" / "manifests" / "benchmark-76-v1.json",
        help="public benchmark manifest used when --config-root is omitted",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("POLYSPLAT_DATA_ROOT", REPOS_ROOT / "polysplat-data")),
        help="benchmark data tree (env: POLYSPLAT_DATA_ROOT)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cameras", default="stride:20")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument(
        "--polysplat-variant",
        default="preranges_smem_persistent_lite_e2e",
    )
    parser.add_argument("--polysplat-hopper-flags", type=int)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument(
        "--order-offset",
        type=int,
        default=0,
        help="offset target parity when alternating backend execution order",
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--max-targets", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--allow-modified-flashgs",
        action="store_true",
        help="allow a pinned FlashGS tree with tracked changes",
    )
    args = parser.parse_args()

    if args.smoke:
        args.cameras = "first"
        args.warmup = 1
        args.runs = 2
    selected_datasets = {
        dataset.strip()
        for dataset in args.datasets.split(",")
        if dataset.strip()
    }
    unknown = selected_datasets - set(DATASETS)
    if unknown:
        raise SystemExit(f"unknown datasets: {sorted(unknown)}")

    args.polysplat_dir = args.polysplat_dir.resolve()
    args.flashgs_dir = args.flashgs_dir.resolve()
    if args.config_root is not None:
        args.config_root = args.config_root.resolve()
    args.manifest = args.manifest.resolve()
    args.data_root = args.data_root.resolve()
    worker = (
        args.polysplat_dir
        / "scripts"
        / "benchmark"
        / "_runner_flashgs_polysplat.py"
    )
    for required in (
        args.polysplat_dir,
        args.flashgs_dir,
        args.config_root if args.config_root is not None else args.manifest,
        args.data_root,
        worker,
    ):
        if not required.exists():
            raise SystemExit(f"missing required path: {required}")

    if args.config_root is not None:
        targets = collect_targets_from_configs(
            args.config_root,
            args.data_root,
            selected_datasets,
        )
    else:
        targets = collect_targets_from_manifest(
            args.manifest,
            args.data_root,
            selected_datasets,
        )
    if args.max_targets is not None:
        targets = targets[: args.max_targets]
    if (
        selected_datasets == set(DATASETS)
        and args.max_targets is None
        and len(targets) != 76
    ):
        raise SystemExit(f"expected 76 targets, found {len(targets)}")

    flashgs_git = git_info(args.flashgs_dir)
    polysplat_git = git_info(args.polysplat_dir)
    if flashgs_git["origin"] != EXPECTED_FLASHGS_ORIGIN:
        raise SystemExit(
            f"unexpected FlashGS origin: {flashgs_git['origin']}"
        )
    if flashgs_git["head"] != EXPECTED_FLASHGS_COMMIT:
        raise SystemExit(
            f"unexpected FlashGS commit: {flashgs_git['head']}"
        )
    if (
        not flashgs_git["tracked_clean"]
        and not args.allow_modified_flashgs
    ):
        raise SystemExit(
            "pristine FlashGS has tracked modifications; refusing to benchmark"
        )

    if args.output is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = (
            POLYSPLAT_DIR / "bench_results"
            / f"flashgs_vs_polysplat_76_{stamp}"
        )
    args.output = args.output.resolve()
    if args.output.exists() and not args.resume:
        raise SystemExit(
            f"output exists; use --resume or another path: {args.output}"
        )
    args.output.mkdir(parents=True, exist_ok=True)

    gpu_precheck(args.gpu)
    _, gpu_name = run_text(
        [
            "nvidia-smi",
            "--query-gpu=name",
            "--format=csv,noheader",
            "-i",
            args.gpu,
        ]
    )
    record_identity = os.environ.get("POLYSPLAT_RECORD_IDENTITY") == "1"
    flashgs_metadata = dict(flashgs_git)
    polysplat_metadata = dict(polysplat_git)
    flashgs_metadata["path"] = (
        flashgs_git["path"] if record_identity else "<flashgs-dir>"
    )
    polysplat_metadata["path"] = (
        polysplat_git["path"] if record_identity else "<polysplat-dir>"
    )
    if not record_identity:
        polysplat_metadata["origin"] = "<redacted>"
    metadata = {
        "started_utc": utc_now(),
        "protocol": (
            f"cameras={args.cameras}, warmup={args.warmup}, runs={args.runs}, "
            "one CUDA event pair around each public forward call, "
            f"polysplat_variant={args.polysplat_variant}, "
            f"polysplat_hopper_flags={args.polysplat_hopper_flags}, "
            f"order_offset={args.order_offset}"
        ),
        "gpu": args.gpu,
        "gpu_name": gpu_name,
        "python": sys.version,
        "flashgs_git": flashgs_metadata,
        "polysplat_git": polysplat_metadata,
        "paths": {
            "data_root": str(args.data_root) if record_identity else "<data-root>",
            "config_root": (
                str(args.config_root or args.manifest)
                if record_identity
                else "<benchmark-manifest>"
            ),
            "output": str(args.output) if record_identity else "<output>",
        },
        "targets": (
            targets
            if record_identity
            else [
                {"dataset": item["dataset"], "target": item["target"]}
                for item in targets
            ]
        ),
    }
    (args.output / "meta.started.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    trees = {
        "polysplat": args.polysplat_dir,
        "flashgs": args.flashgs_dir,
    }
    results = {}
    total_jobs = len(targets) * len(BACKENDS)
    completed_jobs = 0
    run_started = time.time()
    for target_index, target in enumerate(targets):
        order = (
            BACKENDS
            if (target_index + args.order_offset) % 2 == 0
            else tuple(reversed(BACKENDS))
        )
        for backend in order:
            completed_jobs += 1
            print(
                f"[{completed_jobs:03d}/{total_jobs:03d}] "
                f"{target['dataset']}/{target['target']} {backend}",
                flush=True,
            )
            payload = run_backend(
                backend=backend,
                target=target,
                tree=trees[backend],
                worker=worker,
                output=args.output,
                args=args,
            )
            results[
                (target["dataset"], target["target"], backend)
            ] = payload
            status = (
                f"ok rows={len(payload.get('rows', []))}"
                if payload.get("returncode") == 0
                else f"FAIL rc={payload.get('returncode')}"
            )
            print(
                f"    {status} elapsed={payload.get('elapsed_seconds', 0):.1f}s",
                flush=True,
            )

    metadata["elapsed_seconds"] = time.time() - run_started
    metadata["finished_utc"] = utc_now()
    summary = summarize(args.output, targets, results, metadata)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"output: {args.output}", flush=True)
    return 0 if summary["targets_matched"] == len(targets) else 3


if __name__ == "__main__":
    raise SystemExit(main())
