#!/usr/bin/env python3
"""Resumable constructor for the PolySplat 76-target benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tarfile
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DATA_DIR = Path(__file__).resolve().parent
REPO_ROOT = DATA_DIR.parent
MANIFEST_PATH = DATA_DIR / "manifests" / "benchmark-76-v1.json"
LOCK_PATH = DATA_DIR / "configs" / "software-lock.json"
REFERENCE_PATH = DATA_DIR / "manifests" / "reference-artifacts-76-v1.json"
CAMERAS_PATH = DATA_DIR / "manifests" / "cameras-76-v1.json"
MILL19_SHA256 = {
    "building": "2f471c12f518ef8896f5f3a91204730a07b762fc557f4f7c1fc82c72f602519f",
    "rubble": "85fd71d9d5b0b177d3e9493afb0d1d0f86b33e065b912443284b21df534daa6a",
}


class BuildError(RuntimeError):
    pass


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def quote_command(command: Iterable[object]) -> str:
    import shlex
    return " ".join(shlex.quote(str(x)) for x in command)


@dataclass
class Context:
    args: argparse.Namespace
    manifest: dict
    lock: dict

    @property
    def root(self) -> Path:
        return self.args.root.resolve()

    @property
    def env(self) -> dict[str, str]:
        value = os.environ.copy()
        # Physical GPU 0 is intentionally the only device exposed to child jobs.
        value["CUDA_VISIBLE_DEVICES"] = "0"
        value["PYTHONUNBUFFERED"] = "1"
        return value

    def log(self, message: str) -> None:
        print(message, flush=True)

    def run(self, command: list[object], *, cwd: Path | None = None) -> None:
        self.log(f"+ {quote_command(command)}")
        if self.args.dry_run:
            return
        subprocess.run(
            [str(x) for x in command],
            cwd=cwd,
            env=self.env,
            check=True,
        )

    def mkdir(self, path: Path) -> None:
        if not self.args.dry_run:
            path.mkdir(parents=True, exist_ok=True)

    def selected(self) -> list[dict]:
        buckets = set(filter(None, (self.args.datasets or "").split(",")))
        names = set(filter(None, (self.args.targets or "").split(",")))
        result = []
        for item in self.manifest["targets"]:
            if buckets and item["bucket"] not in buckets:
                continue
            if names and item["id"] not in names:
                continue
            result.append(item)
        if names:
            seen = {x["id"] for x in result}
            missing = sorted(names - seen)
            if missing:
                raise BuildError(f"unknown target ID(s): {', '.join(missing)}")
        if not result:
            raise BuildError("selection matched no targets")
        return result

    def profile(self, item: dict) -> dict:
        return self.manifest["profiles"][item["profile"]]

    def output(self, item: dict) -> Path:
        return self.root / item["output"]


def availability_allowed(ctx: Context, item: dict, *, explain: bool = True) -> bool:
    profile = ctx.profile(item)
    state = profile["availability"]
    if state == "automatic":
        return True
    if state == "unavailable":
        if explain:
            ctx.log(f"SKIP unavailable: {item['bucket']}/{item['id']} "
                    f"(authorized model hook: {ctx.output(item)})")
        return False
    required = profile.get("requires", [])
    missing = []
    if "accept_restricted" in required and not ctx.args.accept_restricted:
        missing.append("--accept-restricted")
    if "allow_community_mirrors" in required and not ctx.args.allow_community_mirrors:
        missing.append("--allow-community-mirrors")
    if missing:
        if explain:
            ctx.log(f"SKIP terms not accepted: {item['bucket']}/{item['id']} "
                    f"(requires {' and '.join(missing)})")
        return False
    return True


def print_status(ctx: Context) -> None:
    selected = ctx.selected()
    counts = {"automatic": 0, "manual_terms": 0, "unavailable": 0}
    for item in selected:
        counts[ctx.profile(item)["availability"]] += 1
    print(
        f"PolySplat {ctx.manifest['benchmark']}: {len(selected)} selected target(s)\n"
        f"  automatic={counts['automatic']}  manual/terms={counts['manual_terms']}  "
        f"unavailable={counts['unavailable']}\n"
    )
    for item in selected:
        state = ctx.profile(item)["availability"]
        if state == "automatic":
            continue
        if item["profile"] == "dl3dv":
            expected = ctx.root / "raw" / "dl3dv" / item["source_scene"] / "gaussian_splat"
            note = f"user-supplied standard source: {expected}"
        elif item["profile"] == "urban":
            expected = ctx.root / "raw" / "urbanscene3d" / "residence_colmap"
            note = f"user-supplied COLMAP source: {expected}"
        elif item["profile"] == "tanks":
            note = ("terms-gated public construction; pass --accept-restricted "
                    "and --allow-community-mirrors")
        elif item["profile"] == "worldengine":
            note = (
                "official WorldEngine CC-BY-NC-SA-4.0 asset; "
                "pass --accept-restricted"
            )
        else:
            note = f"authorized finished model hook: {ctx.output(item)}"
        print(f"[{state:12}] {item['bucket']}/{item['id']}\n"
              f"                 {note}")
    print("\nThe constructor has documented upstream acquisition paths for 76/76 "
          "targets. Terms-gated inputs are skipped until their flags are supplied.")


def command_exists(name: str) -> bool:
    return shutil.which(name) is not None


def doctor(ctx: Context) -> None:
    checks = {
        "python3": command_exists("python3"),
        "git": command_exists("git"),
        "curl": command_exists("curl"),
        "git-lfs": command_exists("git-lfs"),
        "system aws (optional; bootstrapped locally)": command_exists("aws"),
        "nvidia-smi": command_exists("nvidia-smi"),
    }
    for name, okay in checks.items():
        print(f"{'OK  ' if okay else 'MISS'} {name}")
    if command_exists("nvidia-smi") and not ctx.args.dry_run:
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
                capture_output=True,
                timeout=10,
                check=True,
            )
            rows = result.stdout.strip().splitlines()
            gpu0 = next((row for row in rows if row.split(",", 1)[0].strip() == "0"), None)
            print(f"{'OK  ' if gpu0 else 'MISS'} physical GPU 0"
                  f"{': ' + gpu0 if gpu0 else ''}")
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"WARN GPU query failed safely: {exc}")
    print("INFO child processes always receive CUDA_VISIBLE_DEVICES=0")
    essential = all(checks[x] for x in ("python3", "git", "curl"))
    if not essential:
        raise BuildError("missing essential tools; install those marked MISS")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(ctx: Context, url: str, destination: Path, expected_sha256: str | None = None) -> None:
    if destination.exists():
        if expected_sha256 and sha256(destination) != expected_sha256:
            raise BuildError(f"hash mismatch for existing archive: {destination}")
        ctx.log(f"HAVE {destination}")
        return
    ctx.mkdir(destination.parent)
    partial = destination.with_suffix(destination.suffix + ".part")
    ctx.run([
        "curl", "--fail", "--location", "--retry", "5",
        "--continue-at", "-", "--output", partial, url,
    ])
    if ctx.args.dry_run:
        return
    if expected_sha256 and sha256(partial) != expected_sha256:
        raise BuildError(f"download hash mismatch: {url}")
    partial.replace(destination)


def extract_zip(ctx: Context, archive: Path, destination: Path) -> None:
    marker = destination / ".extract-complete"
    if marker.exists():
        ctx.log(f"HAVE extracted {destination}")
        return
    if ctx.args.dry_run:
        ctx.log(f"+ extract ZIP {archive} -> {destination}")
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        root = destination.resolve()
        for member in bundle.infolist():
            candidate = (destination / member.filename).resolve()
            if root != candidate and root not in candidate.parents:
                raise BuildError(f"unsafe path in ZIP archive: {member.filename}")
        bundle.extractall(destination)
    marker.write_text("complete\n", encoding="utf-8")


def extract_tar(ctx: Context, archive: Path, destination: Path) -> None:
    marker = destination / ".extract-complete"
    if marker.exists():
        ctx.log(f"HAVE extracted {destination}")
        return
    if ctx.args.dry_run:
        ctx.log(f"+ extract TAR {archive} -> {destination}")
        return
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as bundle:
        root = destination.resolve()
        for member in bundle.getmembers():
            candidate = (destination / member.name).resolve()
            if root != candidate and root not in candidate.parents:
                raise BuildError(f"unsafe path in TAR archive: {member.name}")
            if member.issym() or member.islnk():
                raise BuildError(f"links are not accepted in TAR archive: {member.name}")
        bundle.extractall(destination)
    marker.write_text("complete\n", encoding="utf-8")


def bootstrap(ctx: Context) -> None:
    lock = ctx.lock
    gs = lock["gaussian_splatting"]
    gs_dir = ctx.root / "tools" / "gaussian-splatting"
    if not gs_dir.exists():
        ctx.mkdir(gs_dir.parent)
        ctx.run(["git", "clone", "--recursive", gs["repository"], gs_dir])
    ctx.run(["git", "fetch", "--all", "--tags"], cwd=gs_dir)
    ctx.run(["git", "checkout", "--detach", gs["commit"]], cwd=gs_dir)
    ctx.run(["git", "submodule", "update", "--init", "--recursive"], cwd=gs_dir)
    patch = DATA_DIR / "patches" / "gaussian-splatting-camera-models.patch"
    if not ctx.args.dry_run:
        check = subprocess.run(
            ["git", "apply", "--check", str(patch)],
            cwd=gs_dir, env=ctx.env, capture_output=True,
        )
        if check.returncode == 0:
            ctx.run(["git", "apply", str(patch)], cwd=gs_dir)
        else:
            reverse = subprocess.run(
                ["git", "apply", "--reverse", "--check", str(patch)],
                cwd=gs_dir, env=ctx.env, capture_output=True,
            )
            if reverse.returncode != 0:
                raise BuildError("reference-trainer compatibility patch does not apply")
            ctx.log("HAVE reference-trainer compatibility patch")
    else:
        ctx.log(f"+ apply idempotently {patch}")

    train_env = ctx.root / "envs" / "train"
    train_python = train_env / "bin" / "python"
    train_complete = train_env / ".bootstrap-complete"
    if not train_python.exists():
        ctx.mkdir(train_env.parent)
        ctx.run([sys.executable, "-m", "venv", train_env])
    if not train_complete.exists():
        ctx.run([
            train_python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel",
        ])
        ctx.run([
            train_python, "-m", "pip", "install",
            "torch==2.4.1", "torchvision==0.19.1",
            "--index-url", "https://download.pytorch.org/whl/cu124",
        ])
        ctx.run([
            train_python, "-m", "pip", "install",
            "plyfile", "tqdm", "numpy", "Pillow", "pyquaternion",
            "opencv-python-headless", "joblib",
        ])
        ctx.run([train_python, "-m", "pip", "install",
                 gs_dir / "submodules" / "diff-gaussian-rasterization"])
        ctx.run([train_python, "-m", "pip", "install",
                 gs_dir / "submodules" / "simple-knn"])
        if not ctx.args.dry_run:
            train_complete.write_text("complete\n", encoding="utf-8")

    fetch_env = ctx.root / "envs" / "fetch"
    fetch_python = fetch_env / "bin" / "python"
    fetch_complete = fetch_env / ".bootstrap-complete"
    if not fetch_python.exists():
        ctx.mkdir(fetch_env.parent)
        ctx.run([sys.executable, "-m", "venv", fetch_env])
    if not fetch_complete.exists():
        nb = lock["nerfbaselines"]
        ctx.run([fetch_python, "-m", "pip", "install", "--upgrade", "pip"])
        ctx.run([fetch_python, "-m", "pip", "install", "awscli",
                 f"git+{nb['repository']}@{nb['commit']}"])
        if not ctx.args.dry_run:
            fetch_complete.write_text("complete\n", encoding="utf-8")


def fetch_canonical(ctx: Context) -> None:
    profile = ctx.manifest["profiles"]["canonical"]
    archive = ctx.root / "downloads" / "graphdeco-models.zip"
    download(ctx, profile["source"], archive)
    extract_zip(ctx, archive, ctx.root / "raw" / "graphdeco-models")


def fetch_nerfbaselines(ctx: Context, item: dict) -> None:
    profile = ctx.profile(item)
    destination = ctx.root / "raw" / item["bucket"] / item["source_scene"]
    marker = destination / ".nb-download-complete"
    if marker.exists():
        ctx.log(f"HAVE {item['bucket']}/{item['id']}")
        return
    executable = ctx.root / "envs" / "fetch" / "bin" / "nerfbaselines"
    uri = f"external://{profile['dataset']}/{item['source_scene']}"
    ctx.run([executable, "download-dataset", uri, "-o", destination])
    if not ctx.args.dry_run:
        marker.write_text("complete\n", encoding="utf-8")


def fetch_eyeful(ctx: Context, item: dict) -> None:
    destination = ctx.root / "raw" / "eyeful" / item["source_scene"] / "colmap"
    marker = destination / ".download-complete"
    if marker.exists():
        ctx.log(f"HAVE eyeful/{item['source_scene']}")
        return
    source = ctx.profile(item)["source"].format(scene=item["source_scene"])
    ctx.mkdir(destination)
    aws = ctx.root / "envs" / "fetch" / "bin" / "aws"
    ctx.run([aws, "s3", "sync", "--no-sign-request", source, destination])
    if not ctx.args.dry_run:
        marker.write_text("complete\n", encoding="utf-8")


def fetch_mill19(ctx: Context, item: dict) -> None:
    scene = item["source_scene"]
    archive = ctx.root / "downloads" / f"{scene}-pixsfm.tgz"
    url = ctx.profile(item)["source"].format(scene=scene)
    download(ctx, url, archive, MILL19_SHA256[scene])
    extract_tar(ctx, archive, ctx.root / "raw" / "mill19" / scene)


def fetch_h3dgs(ctx: Context, scene: str) -> None:
    profile = ctx.manifest["profiles"]["h3dgs_full"]
    for kind, url in (("scene", profile["source_scene"]), ("result", profile["source_result"])):
        archive = ctx.root / "downloads" / f"h3dgs-{scene}-{kind}.zip"
        download(ctx, url.format(scene=scene), archive)
        extract_zip(ctx, archive, ctx.root / "raw" / "h3dgs" / f"{scene}_{kind}")


def fetch_worldengine(ctx: Context, items: list[dict]) -> None:
    profile = ctx.manifest["profiles"]["worldengine"]
    scenes = sorted({item["source_scene"] for item in items})
    ctx.run([
        sys.executable,
        DATA_DIR / "tools" / "fetch_worldengine.py",
        "--url", profile["archive"],
        "--output", ctx.root / "raw" / "worldengine" / "assets",
        "--scenes", *scenes,
    ])
    if ctx.args.dry_run:
        return
    for scene in scenes:
        root = ctx.root / "raw" / "worldengine" / "assets" / scene
        expected = profile["asset_sha256"][scene]
        files = {
            "checkpoint": root / "background" / f"{scene}.ckpt",
            "video_scene_dict": root / "video_scene_dict.pkl",
        }
        for kind, path in files.items():
            if sha256(path) != expected[kind]:
                raise BuildError(
                    f"WorldEngine {kind} hash mismatch for {scene}: {path}"
                )
        ctx.log(f"VERIFIED official WorldEngine asset {scene}")


def fetch(ctx: Context) -> None:
    selected = ctx.selected()
    done_groups: set[str] = set()
    for item in selected:
        if not availability_allowed(ctx, item):
            continue
        profile = ctx.profile(item)
        fetcher = profile["fetcher"]
        if fetcher == "manual":
            print_status_for_item(ctx, item)
        elif fetcher == "graphdeco_models":
            if fetcher not in done_groups:
                fetch_canonical(ctx)
                done_groups.add(fetcher)
        elif fetcher == "nerfbaselines":
            fetch_nerfbaselines(ctx, item)
        elif fetcher == "eyeful_s3":
            fetch_eyeful(ctx, item)
        elif fetcher == "mill19":
            fetch_mill19(ctx, item)
        elif fetcher == "h3dgs":
            group = f"{fetcher}:{item['source_scene']}"
            if group not in done_groups:
                fetch_h3dgs(ctx, item["source_scene"])
                done_groups.add(group)
        elif fetcher == "worldengine_hf":
            if fetcher not in done_groups:
                worldengine_items = [
                    value
                    for value in selected
                    if availability_allowed(ctx, value, explain=False)
                    and ctx.profile(value)["fetcher"] == fetcher
                ]
                fetch_worldengine(ctx, worldengine_items)
                done_groups.add(fetcher)
        elif fetcher != "none":
            raise BuildError(f"unknown fetcher: {fetcher}")


def print_status_for_item(ctx: Context, item: dict) -> None:
    if item["profile"] == "dl3dv":
        path = ctx.root / "raw" / "dl3dv" / item["source_scene"] / "gaussian_splat"
    elif item["profile"] == "urban":
        path = ctx.root / "raw" / "urbanscene3d" / "residence_colmap"
    elif item["profile"] == "worldengine":
        path = (
            ctx.root
            / "raw"
            / "worldengine"
            / "assets"
            / item["source_scene"]
        )
    else:
        path = ctx.output(item)
    ctx.log(f"INPUT required for {item['bucket']}/{item['id']}: {path}")


def link_path(source: Path, destination: Path) -> None:
    if destination.is_symlink() or destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(os.path.relpath(source, destination.parent), target_is_directory=source.is_dir())


def find_one(root: Path, relative_candidates: list[str]) -> Path:
    for candidate in relative_candidates:
        path = root / candidate
        if path.exists():
            return path
    names = ", ".join(relative_candidates)
    raise BuildError(f"none of [{names}] exists below {root}")


def read_colmap_image_names(path: Path) -> list[str]:
    names = []
    with path.open("rb") as handle:
        count_raw = handle.read(8)
        if len(count_raw) != 8:
            raise BuildError(f"invalid COLMAP images.bin: {path}")
        count = struct.unpack("<Q", count_raw)[0]
        for _ in range(count):
            fixed = handle.read(64)
            if len(fixed) != 64:
                raise BuildError(f"truncated COLMAP images.bin: {path}")
            name = bytearray()
            while True:
                value = handle.read(1)
                if not value:
                    raise BuildError(f"truncated COLMAP image name: {path}")
                if value == b"\x00":
                    break
                name.extend(value)
            names.append(name.decode("utf-8"))
            points = struct.unpack("<Q", handle.read(8))[0]
            handle.seek(points * 24, os.SEEK_CUR)
    return sorted(names)


def prepare_llff(source: Path, destination: Path) -> None:
    sparse = find_one(source, ["sparse/0", "sparse"])
    images = find_one(source, ["images_4"])
    link_path(sparse, destination / "sparse" / "0")
    output_images = destination / "images_4"
    output_images.mkdir(parents=True, exist_ok=True)
    colmap_names = read_colmap_image_names(sparse / "images.bin")
    files = sorted(x for x in images.iterdir() if x.is_file())
    if len(colmap_names) != len(files):
        raise BuildError(f"LLFF image/COLMAP count mismatch in {source}")
    for actual, expected in zip(files, colmap_names):
        link_path(actual, output_images / expected)


def prepare_links(source: Path, destination: Path, adapter: str) -> None:
    layouts = {
        "nerfstudio": (["colmap/sparse/0", "sparse/0"], ["images_2"]),
        "seathru": (["sparse/0", "sparse"], ["images_wb"]),
        "sparse_2": (["sparse_2/0"], ["images_2"]),
        "direct_colmap": (["sparse/0", "sparse"], ["images"]),
    }
    sparse_candidates, image_candidates = layouts[adapter]
    sparse = find_one(source, sparse_candidates)
    images = find_one(source, image_candidates)
    link_path(sparse, destination / "sparse" / "0")
    link_path(images, destination / image_candidates[0])


def canonical_source(ctx: Context, scene: str) -> Path:
    root = ctx.root / "raw" / "graphdeco-models"
    direct = root / scene
    if direct.exists():
        return direct
    if root.exists():
        hits = [x for x in root.rglob(scene) if x.is_dir() and
                (x / "cameras.json").exists()]
        if len(hits) == 1:
            return hits[0]
    raise BuildError(f"cannot locate canonical scene {scene} below {root}")


def prepare_worldengine(ctx: Context, item: dict) -> None:
    asset = (
        ctx.root
        / "raw"
        / "worldengine"
        / "assets"
        / item["source_scene"]
    )
    destination = (
        ctx.root
        / "prepared"
        / item["bucket"]
        / item["source_scene"]
        / "mtgs_source"
    )
    marker = destination / ".prepare-complete"
    if marker.exists():
        ctx.log(f"HAVE prepared WorldEngine source {item['source_scene']}")
        return
    if not asset.exists():
        print_status_for_item(ctx, item)
        return
    ctx.run([
        ctx.root / "envs" / "train" / "bin" / "python",
        DATA_DIR / "tools" / "prepare_worldengine.py",
        "--asset-dir", asset,
        "--output", destination,
    ])
    if not ctx.args.dry_run:
        if not valid_model(destination):
            raise BuildError(
                f"WorldEngine conversion did not produce a valid model: {destination}"
            )
        marker.write_text("complete\n", encoding="utf-8")


def prepare(ctx: Context) -> None:
    for item in ctx.selected():
        if not availability_allowed(ctx, item):
            continue
        profile = ctx.profile(item)
        constructor = profile["constructor"]
        if ctx.args.dry_run:
            ctx.log(f"+ prepare {item['bucket']}/{item['id']} ({constructor})")
            continue
        if constructor == "official_pretrained":
            source = canonical_source(ctx, item["source_scene"])
            link_path(source, ctx.output(item))
            continue
        if constructor.startswith("h3dgs_"):
            continue
        if constructor == "worldengine_retrain":
            prepare_worldengine(ctx, item)
            continue
        if profile["fetcher"] == "manual":
            if item["profile"] == "dl3dv":
                source = (ctx.root / "raw" / "dl3dv" / item["source_scene"] /
                          "gaussian_splat")
            else:
                source = ctx.root / "raw" / "urbanscene3d" / "residence_colmap"
        else:
            source = ctx.root / "raw" / item["bucket"] / item["source_scene"]
        destination = ctx.root / "prepared" / item["bucket"] / item["source_scene"]
        marker = destination / ".prepare-complete"
        if marker.exists():
            ctx.log(f"HAVE prepared {item['bucket']}/{item['id']}")
            continue
        if not source.exists():
            print_status_for_item(ctx, item)
            continue
        destination.mkdir(parents=True, exist_ok=True)
        adapter = profile.get("adapter")
        if adapter == "llff":
            prepare_llff(source, destination)
        elif adapter == "meganerf":
            python = ctx.root / "envs" / "train" / "bin" / "python"
            ctx.run([
                python, DATA_DIR / "tools" / "prepare_meganerf.py",
                source, destination, "--seed", "42",
            ])
        elif adapter in {"nerfstudio", "seathru", "sparse_2", "direct_colmap"}:
            prepare_links(source, destination, adapter)
        else:
            raise BuildError(f"unknown adapter: {adapter}")
        marker.write_text("complete\n", encoding="utf-8")


def valid_model(path: Path) -> bool:
    ply = path / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    return ply.is_file() and (path / "cameras.json").is_file()


def ensure_model_link(path: Path) -> None:
    link = path / "point_cloud.ply"
    if not link.exists() and not link.is_symlink():
        link.symlink_to("point_cloud/iteration_30000/point_cloud.ply")


def rescale_cameras(path: Path, factor: float) -> None:
    marker = path.with_suffix(path.suffix + f".rescaled-{factor:g}")
    if marker.exists():
        return
    payload = load_json(path)
    for camera in payload:
        for key in ("width", "height"):
            camera[key] = int(round(camera[key] / factor))
        for key in ("fx", "fy"):
            camera[key] = float(camera[key]) / factor
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    marker.write_text("complete\n", encoding="utf-8")


def train_h3dgs(ctx: Context, item: dict) -> None:
    output = ctx.output(item)
    if valid_model(output):
        ctx.log(f"HAVE model {item['bucket']}/{item['id']}")
        return
    command = [
        ctx.root / "envs" / "train" / "bin" / "python",
        DATA_DIR / "tools" / "prepare_h3dgs.py",
        "--raw-root", ctx.root / "raw" / "h3dgs",
        "--output", output,
        "--scene", item["source_scene"],
        "--variant", "scaffold" if item["profile"] == "h3dgs_30k" else "full",
    ]
    ctx.run(command)


def prepare_worldengine_training(ctx: Context, item: dict) -> Path:
    root = ctx.root / "prepared" / item["bucket"] / item["source_scene"]
    source_model = root / "mtgs_source"
    rendered = root / "rendered_gt"
    render_marker = rendered / ".render-complete"
    if not render_marker.exists():
        ctx.run([
            ctx.root / "envs" / "train" / "bin" / "python",
            DATA_DIR / "tools" / "worldengine_render_gt.py",
            "--scene-dir", source_model,
            "--out-dir", rendered,
            "--gaussian-splatting", ctx.root / "tools" / "gaussian-splatting",
            "--jpeg-quality", "92",
        ])
    colmap_marker = rendered / ".prepare-complete"
    if not colmap_marker.exists():
        ctx.run([
            ctx.root / "envs" / "train" / "bin" / "python",
            DATA_DIR / "tools" / "worldengine_build_colmap.py",
            "--scene-dir", rendered,
            "--seed", "0",
            "--n-random-points", "100000",
        ])
    return rendered


def train(ctx: Context) -> None:
    gs_dir = ctx.root / "tools" / "gaussian-splatting"
    python = ctx.root / "envs" / "train" / "bin" / "python"
    for item in ctx.selected():
        if not availability_allowed(ctx, item):
            continue
        profile = ctx.profile(item)
        constructor = profile["constructor"]
        if constructor == "official_pretrained":
            if ctx.args.dry_run:
                ctx.log(f"+ retain official pretrained {item['bucket']}/{item['id']}")
            continue
        if constructor in {"h3dgs_scaffold", "h3dgs_hierarchy"}:
            train_h3dgs(ctx, item)
            continue
        output = ctx.output(item)
        if valid_model(output):
            ctx.log(f"HAVE model {item['bucket']}/{item['id']}")
            continue
        if constructor == "worldengine_retrain":
            source = prepare_worldengine_training(ctx, item)
        else:
            source = ctx.root / "prepared" / item["bucket"] / item["source_scene"]
        if not ctx.args.dry_run and not (source / ".prepare-complete").exists():
            ctx.log(f"SKIP not prepared: {item['bucket']}/{item['id']}")
            continue
        options = profile["train"]
        command: list[object] = [
            python, gs_dir / "train.py",
            "-s", source, "-m", output,
            "--images", options["images"],
            "--resolution", options["resolution"],
            "--data_device", options["data_device"],
            "--iterations", "30000",
            "--save_iterations", "30000",
            "--test_iterations", "-1",
            "--disable_viewer", "--quiet",
        ]
        if options["eval"]:
            command.append("--eval")
        ctx.run(command, cwd=gs_dir)
        if ctx.args.dry_run:
            continue
        if not valid_model(output):
            raise BuildError(f"trainer did not produce a valid model: {output}")
        ensure_model_link(output)
        if profile.get("postprocess") == "rescale_cameras_json_4":
            rescale_cameras(output / "cameras.json", 4.0)


def ply_vertex_count(path: Path) -> int:
    with path.open("rb") as handle:
        for raw in handle:
            line = raw.decode("ascii", errors="strict").strip()
            if line.startswith("element vertex "):
                return int(line.rsplit(" ", 1)[1])
            if line == "end_header":
                break
    raise BuildError(f"PLY vertex count missing: {path}")


def verify(ctx: Context) -> bool:
    if ctx.args.dry_run:
        ctx.log(f"+ verify {len(ctx.selected())} selected target(s)")
        ctx.log("DRY-RUN: no artifacts were read")
        return True
    references = {}
    if REFERENCE_PATH.exists():
        references = {
            (x["bucket"], x["id"]): x
            for x in load_json(REFERENCE_PATH).get("targets", [])
        }
    good, missing, mismatched = [], [], []
    for item in ctx.selected():
        output = ctx.output(item)
        ply = output / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        cameras = output / "cameras.json"
        if not ply.is_file() or not cameras.is_file():
            missing.append(f"{item['bucket']}/{item['id']}")
            continue
        try:
            camera_payload = load_json(cameras)
            if not isinstance(camera_payload, list) or not camera_payload:
                raise BuildError("empty or invalid cameras.json")
            vertices = ply_vertex_count(ply)
            if vertices <= 0:
                raise BuildError("empty PLY")
            reference = references.get((item["bucket"], item["id"]))
            if reference:
                expected_cameras = reference.get("camera_count")
                if expected_cameras and len(camera_payload) != expected_cameras:
                    raise BuildError(
                        f"camera count {len(camera_payload)} != {expected_cameras}"
                    )
                expected_resolutions = {
                    (value["width"], value["height"])
                    for value in reference.get("resolutions", [])
                }
                actual_resolutions = {
                    (int(value["width"]), int(value["height"]))
                    for value in camera_payload
                }
                if expected_resolutions and actual_resolutions != expected_resolutions:
                    raise BuildError(
                        f"camera resolutions {sorted(actual_resolutions)} != "
                        f"{sorted(expected_resolutions)}"
                    )
                if ctx.args.strict_hash:
                    actual = sha256(ply)
                    if actual != reference["point_cloud"]["sha256"]:
                        raise BuildError("PLY SHA-256 differs from paper artifact")
                    actual = sha256(cameras)
                    if actual != reference["cameras"]["sha256"]:
                        raise BuildError("cameras.json SHA-256 differs from paper artifact")
            good.append(f"{item['bucket']}/{item['id']}")
        except (BuildError, OSError, ValueError, json.JSONDecodeError) as exc:
            mismatched.append(f"{item['bucket']}/{item['id']}: {exc}")
    print(f"VERIFY valid={len(good)}/{len(ctx.selected())} "
          f"missing={len(missing)} invalid={len(mismatched)}")
    for value in missing:
        print(f"  MISSING {value}")
    for value in mismatched:
        print(f"  INVALID {value}")
    complete = not missing and not mismatched
    if not complete and not ctx.args.allow_incomplete:
        raise BuildError("benchmark is incomplete; use --allow-incomplete only for a "
                         "clearly labelled partial construction")
    return complete


def all_stages(ctx: Context) -> None:
    if not ctx.args.no_bootstrap:
        bootstrap(ctx)
    fetch(ctx)
    prepare(ctx)
    train(ctx)
    verify(ctx)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
        epilog=textwrap.dedent(
            """
            Examples:
              ./data/setup_76.sh status
              ./data/setup_76.sh all --root /path/to/polysplat-76 --dry-run
              ./data/setup_76.sh train --root /path/to/polysplat-76 --datasets llff
            """
        ),
    )
    parser.add_argument(
        "action",
        choices=["status", "doctor", "bootstrap", "fetch", "prepare", "train", "verify", "all"],
    )
    parser.add_argument("--root", type=Path, default=DATA_DIR / "work")
    parser.add_argument("--datasets", help="comma-separated bucket names")
    parser.add_argument("--targets", help="comma-separated target IDs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--accept-restricted", action="store_true")
    parser.add_argument("--allow-community-mirrors", action="store_true")
    parser.add_argument("--no-bootstrap", action="store_true")
    parser.add_argument("--strict-hash", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    manifest = load_json(MANIFEST_PATH)
    lock = load_json(LOCK_PATH)
    ctx = Context(args=args, manifest=manifest, lock=lock)
    actions = {
        "status": print_status,
        "doctor": doctor,
        "bootstrap": bootstrap,
        "fetch": fetch,
        "prepare": prepare,
        "train": train,
        "verify": verify,
        "all": all_stages,
    }
    try:
        actions[args.action](ctx)
        return 0
    except (BuildError, subprocess.CalledProcessError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
