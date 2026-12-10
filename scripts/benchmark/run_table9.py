#!/usr/bin/env python3
"""End-to-end Table 9 (`tab:main`) reproducer.

What this script produces
-------------------------
The "per-dataset forward-pass wall-clock + pairwise speedups" table that
appears as Table 9 (label ``tab:main``) in the paper. Compares five
renderers (PolySplat, FlashGS, gsplat, FlashThree, 3DGS) across up to
12 dataset buckets / 76 targets, then emits both a CSV and a
ready-to-include LaTeX fragment.

Key design choices
------------------
*   **Built on the existing infra.** Each dataset is benched by
    ``$FLASHGS_DIR/scripts/compare_vs_baseline/compare.py`` -- the same
    driver that produced the numbers in the paper. We only orchestrate
    GPU sharding + aggregation + LaTeX emission.
*   **Two GPUs, in parallel.** Datasets are split across two GPUs (default
    0 and 1); each GPU works through its share serially. The split was
    tuned so total wall-clock on each GPU is roughly equal (~80 min on
    H100 with the default warmup/runs).
*   **Portable.** All path defaults are overridable through env vars and
    the script auto-detects sensible alternates. Scenes that are missing
    on the current host are silently dropped; if a dataset has no
    surviving scenes it is skipped and reported in the final summary.

Usage
-----
::

    # Default GPUs (0, 1); POLYSPLAT_DATA_ROOT must point at the data tree.
    POLYSPLAT_DATA_ROOT=/path/to/polysplat \
        python scripts/benchmark/run_table9.py

    # Pick a different pair of GPUs.
    POLYSPLAT_GPUS=2,3 python scripts/benchmark/run_table9.py

    # Override individual backend trees if not at $POLYSPLAT_REPOS_ROOT/<name>:
    POLYSPLAT_FLASHGS_DIR=/opt/FlashGS \
    POLYSPLAT_GSPLAT_DIR=/opt/gsplat \
        python scripts/benchmark/run_table9.py

    # Quick smoke pass (5 cameras, 5 measure runs) -- not representative
    # but exercises the whole pipeline end-to-end.
    POLYSPLAT_SMOKE=1 python scripts/benchmark/run_table9.py

    # Aggregate from a previous run without re-benching.
    python scripts/benchmark/run_table9.py --aggregate-only

Expected layout under ``$POLYSPLAT_DATA_ROOT``::

    trained_3dgs/<bucket>/<scene>_30k/      # 12 buckets, 76 trained models
    flashgs_data/<scene>/                   # 13 canonical MipNeRF360+T&T+DB
    <bucket>/<scene>/<images_dir>/          # PSNR ground truth (11 buckets)

Outputs (under ``$OUT_ROOT``, default
``<repo>/bench_results/table9_<timestamp>``):

    raw_runs/<dataset>/vs_baseline_<ts>.csv  per-camera, all 5 backends
    raw_runs/<dataset>/<dataset>.log         compare.py stdout/stderr
    configs/<dataset>.json                   the materialised per-dataset config
    table9.csv                               12 rows (one per dataset) + headline
    table9.tex                               LaTeX fragment matching tab:main
    summary.md                               human-readable run summary
    _meta.json                               run metadata / paths / git
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Defaults & dataset metadata
# ---------------------------------------------------------------------------

# This repository. Comparator checkouts and outputs are resolved relative to
# it (or to $POLYSPLAT_REPOS_ROOT), so no absolute host layout is baked in.
REPO_ROOT = Path(__file__).resolve().parents[2]

# Mapping aligned with the existing compare.py side labels.
SIDES = ["flash", "base", "gsplat", "3dgs", "f3dgs"]
# Pretty labels matching the LaTeX macros used by the paper.
SIDE_TO_TEX = {
    "flash": r"\polysplat",
    "base": r"\flashgs",
    "gsplat": r"\gsplat",
    "f3dgs": r"\flashthree",
    "3dgs": r"\threedgs",
}

# Order of columns in Table 9 (after the always-present \polysplat reference).
TABLE9_BASELINES = ["base", "gsplat", "f3dgs", "3dgs"]

# 12 dataset buckets in the order Table 9 lists them. The compare.py per-
# dataset configs already exist in the FlashGS tree under
# scripts/compare_vs_baseline/json/<bucket>.json -- one per bucket.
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

# Default two-GPU shard. The split aims to roughly balance total wall-clock
# based on the per-dataset times measured during the original paper run; you
# can override via $POLYSPLAT_GPUS or --gpus.
DEFAULT_GPUS = ["0", "1"]
DEFAULT_SHARD = {
    DEFAULT_GPUS[0]: ["tanksandtemples", "llff", "dl3dv", "worldengine_navtest",
                      "nerfstudio", "h3dgs"],
    DEFAULT_GPUS[1]: ["flashgs_data", "eyeful", "mill19", "urbanscene3d",
                      "zipnerf", "seathru-nerf"],
}


# ---------------------------------------------------------------------------
# Path resolution (portable across hosts)
# ---------------------------------------------------------------------------

def _first_existing(candidates):
    for c in candidates:
        if c and Path(c).is_dir():
            return str(Path(c).resolve())
    return None


def resolve_paths():
    """Resolve all backend trees + dataset root from env or sensible defaults.

    The single dataset entry-point is ``POLYSPLAT_DATA_ROOT``. After the
    May-2026 consolidation, **all** speed/PSNR data lives under one tree
    with this layout::

        $POLYSPLAT_DATA_ROOT/
            trained_3dgs/<bucket>/<scene>_30k/      # 12 buckets, 76 scenes
            flashgs_data/<scene>/                   # 13 canonical MipNeRF360+T&T+DB
            <bucket>/<scene>/<images-subdir>/       # PSNR ground truth (11 buckets)

    Per-machine relocation is therefore one knob:
      ``POLYSPLAT_DATA_ROOT=/path/to/polysplat python run_table9.py``

    Failure here is fatal: without these paths there is nothing to run. We
    want to fail *before* spending an hour on the GPUs.
    """
    # Comparator checkouts are looked up under $POLYSPLAT_REPOS_ROOT, which
    # defaults to this repository's parent directory. Nothing is tied to one
    # machine's absolute layout; each tree also has its own override env var.
    repos_root = Path(os.environ.get("POLYSPLAT_REPOS_ROOT", REPO_ROOT.parent))
    flashgs_dir = os.environ.get("POLYSPLAT_FLASHGS_DIR") or _first_existing([
        repos_root / "FlashGS",
    ])
    baseline_dir = os.environ.get("POLYSPLAT_FLASHGS_BASELINE_DIR") or _first_existing([
        repos_root / "cmp" / "flashgs_upstream",
        repos_root / "flashgs_upstream",
    ])
    gsplat_dir = os.environ.get("POLYSPLAT_GSPLAT_DIR") or _first_existing([
        repos_root / "gsplat",
    ])
    gs3d_dir = os.environ.get("POLYSPLAT_GS3D_DIR") or _first_existing([
        repos_root / "gaussian-splatting",
    ])
    flash3dgs_dir = os.environ.get("POLYSPLAT_FLASH3DGS_DIR") or _first_existing([
        repos_root / "flash3dgs",
    ])
    # Single data root. Legacy split env vars (DATASET_ROOT / FLASHGS_DATA_ROOT)
    # still work if set, but the recommended knob is POLYSPLAT_DATA_ROOT.
    data_root = os.environ.get("POLYSPLAT_DATA_ROOT")
    if data_root:
        dataset_root_default = os.path.join(data_root, "trained_3dgs")
        flashgs_data_root_default = os.path.join(data_root, "flashgs_data")
    else:
        dataset_root_default = None
        flashgs_data_root_default = None
    dataset_root = os.environ.get("POLYSPLAT_DATASET_ROOT") or _first_existing([
        dataset_root_default,
    ])
    flashgs_data_root = os.environ.get("POLYSPLAT_FLASHGS_DATA_ROOT") or _first_existing([
        flashgs_data_root_default,
        os.path.join(flashgs_dir, "data") if flashgs_dir else None,
    ])
    flash3dgs_torch_ext = os.environ.get(
        "POLYSPLAT_FLASH3DGS_TORCH_EXT_DIR", "/tmp/flash3dgs_torch_ext"
    )

    missing = []
    for label, val in [
        ("FlashGS head ($POLYSPLAT_FLASHGS_DIR)", flashgs_dir),
        ("FlashGS baseline ($POLYSPLAT_FLASHGS_BASELINE_DIR)", baseline_dir),
        ("gsplat ($POLYSPLAT_GSPLAT_DIR)", gsplat_dir),
        ("3dgs ($POLYSPLAT_GS3D_DIR)", gs3d_dir),
        ("flash3dgs ($POLYSPLAT_FLASH3DGS_DIR)", flash3dgs_dir),
        ("trained_3dgs root ($POLYSPLAT_DATA_ROOT/trained_3dgs)", dataset_root),
    ]:
        if not val:
            missing.append(label)
    if missing:
        sys.exit(
            "Cannot locate one or more required directories:\n  - "
            + "\n  - ".join(missing)
            + "\n\nSet POLYSPLAT_DATA_ROOT to the consolidated data tree. For the\n"
            "comparator checkouts, either place them under $POLYSPLAT_REPOS_ROOT\n"
            f"(currently {repos_root}) or set the corresponding POLYSPLAT_* env\n"
            "var. See the docstring at the top of this script for details."
        )

    # The driver script we shell out to.
    driver = Path(flashgs_dir) / "scripts" / "compare_vs_baseline" / "compare.py"
    if not driver.is_file():
        sys.exit(
            f"compare.py driver not found: {driver}\n"
            "POLYSPLAT_FLASHGS_DIR must point at the FlashGS repo containing\n"
            "scripts/compare_vs_baseline/compare.py."
        )
    src_configs = Path(flashgs_dir) / "scripts" / "compare_vs_baseline" / "json"
    if not src_configs.is_dir():
        sys.exit(
            f"per-dataset configs dir not found: {src_configs}\n"
            "Expected one <dataset>.json per bucket alongside compare.py."
        )

    return {
        "flashgs_dir": flashgs_dir,
        "baseline_dir": baseline_dir,
        "gsplat_dir": gsplat_dir,
        "gs3d_dir": gs3d_dir,
        "flash3dgs_dir": flash3dgs_dir,
        "data_root": data_root,
        "dataset_root": dataset_root,
        "flashgs_data_root": flashgs_data_root,
        "flash3dgs_torch_ext": flash3dgs_torch_ext,
        "driver": str(driver),
        "src_configs": str(src_configs),
    }


# ---------------------------------------------------------------------------
# Config materialisation
# ---------------------------------------------------------------------------

def _retarget_scene(scene_path, paths):
    """Rewrite an absolute scene path to point at this host's data layout.

    Handles two relocations transparently:
      1. ``.../trained_3dgs/<bucket>/<scene>`` -> ``$dataset_root/<bucket>/<scene>``
      2. ``.../flashgs_data/<scene>``         -> ``$flashgs_data_root/<scene>``
      3. legacy ``<...>/FlashGS/data/<scene>`` (pre-consolidation)
         -> ``$flashgs_data_root/<scene>``

    Falls through to the original path if nothing matches; compare.py will
    surface the failure when it actually tries to load the scene.
    """
    if Path(scene_path).is_dir():
        return scene_path

    # Case 1: trained_3dgs layout
    idx = scene_path.find("/trained_3dgs/")
    if idx >= 0 and paths.get("dataset_root"):
        rel = scene_path[idx + len("/trained_3dgs/"):]   # <bucket>/<scene>
        candidate = os.path.join(paths["dataset_root"], rel)
        if Path(candidate).is_dir():
            return candidate

    # Case 2: flashgs_data layout (post-consolidation)
    idx = scene_path.find("/flashgs_data/")
    if idx >= 0 and paths.get("flashgs_data_root"):
        rel = scene_path[idx + len("/flashgs_data/"):]   # <scene>
        candidate = os.path.join(paths["flashgs_data_root"], rel)
        if Path(candidate).is_dir():
            return candidate

    # Case 3: legacy /<...>/FlashGS/data/<scene>
    legacy = "/FlashGS/data/"
    idx = scene_path.find(legacy)
    if idx >= 0 and paths.get("flashgs_data_root"):
        rel = scene_path[idx + len(legacy):]
        candidate = os.path.join(paths["flashgs_data_root"], rel)
        if Path(candidate).is_dir():
            return candidate

    return scene_path


def materialise_config(dataset, paths, out_configs_dir, out_runs_dir,
                       cuda_device, smoke):
    """Read the upstream <dataset>.json, rewrite paths for this host, drop
    scenes that don't exist, and write the result into ``out_configs_dir``.

    Returns ``(config_path, scenes_kept, scenes_dropped)``.
    """
    src = Path(paths["src_configs"]) / f"{dataset}.json"
    if not src.is_file():
        return None, [], []
    with src.open() as f:
        cfg = json.load(f)

    # Rewrite the in-tree backend paths to whatever resolve_paths picked.
    cfg["head_dir"] = paths["flashgs_dir"]
    cfg["baseline_worktree"] = paths["baseline_dir"]
    cfg["gsplat_dir"] = paths["gsplat_dir"]
    cfg["gs3d_dir"] = paths["gs3d_dir"]
    cfg["flash3dgs_dir"] = paths["flash3dgs_dir"]
    # Per-GPU TORCH_EXTENSIONS_DIR so two GPUs running flash3dgs in
    # parallel don't trample each other's JIT cache (which causes one
    # of them to silently rebuild from scratch on every subprocess
    # launch, costing minutes per dataset).
    cfg["flash3dgs_torch_ext_dir"] = (
        f"{paths['flash3dgs_torch_ext']}_gpu{cuda_device}"
    )

    # Per-dataset scenes: keep only those that exist on this machine.
    kept, dropped = [], []
    for scene_path in cfg.get("scenes", []):
        retargeted = _retarget_scene(scene_path, paths)
        if Path(retargeted).is_dir():
            kept.append(retargeted)
        else:
            dropped.append(scene_path)
    cfg["scenes"] = kept

    cfg["cuda_visible_devices"] = str(cuda_device)
    cfg["output_dir"] = str(out_runs_dir)
    if smoke:
        cfg["cameras"] = "5"
        cfg["warmup"] = 2
        cfg["runs"] = 5

    out_path = Path(out_configs_dir) / f"{dataset}.json"
    with out_path.open("w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    return str(out_path), kept, dropped


# ---------------------------------------------------------------------------
# Per-dataset benchmark execution (shells to compare.py)
# ---------------------------------------------------------------------------

def run_one_dataset(dataset, config_path, gpu, out_logs_dir, paths, env_extra):
    log_path = Path(out_logs_dir) / f"{dataset}.log"
    cmd = [
        sys.executable,
        paths["driver"],
        "--config", config_path,
        "--cuda-device", str(gpu),
    ]
    env = os.environ.copy()
    # Bypass the in-driver GPU-busy precheck: this script is the GPU's owner
    # for the duration of the run, and on a multi-tenant box the precheck
    # can spuriously fail when a stale CUDA context lingers from a previous
    # stage / dataset on the same shard.
    env["FLASHGS_SKIP_GPU_CHECK"] = env.get("FLASHGS_SKIP_GPU_CHECK", "1")
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    with log_path.open("w") as logf:
        rc = subprocess.call(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    return rc, time.time() - t0, str(log_path)


def shard_runner(dataset_list, gpu, out_configs_dir, out_runs_dir, out_logs_dir,
                 paths, smoke, env_extra, status_cb):
    """Run one GPU's share of datasets sequentially. Returns per-dataset status."""
    results = []
    for ds in dataset_list:
        cfg_path, kept, dropped = materialise_config(
            ds, paths, out_configs_dir, out_runs_dir / ds,
            cuda_device=gpu, smoke=smoke,
        )
        (out_runs_dir / ds).mkdir(parents=True, exist_ok=True)
        if not cfg_path or not kept:
            status_cb(gpu, ds, "skipped",
                      f"no scenes available locally (dropped {len(dropped)})")
            results.append((ds, "skipped", 0.0, None,
                            {"kept": kept, "dropped": dropped}))
            continue
        status_cb(gpu, ds, "running",
                  f"{len(kept)} scenes (dropped {len(dropped)})")
        rc, dt, log_path = run_one_dataset(
            ds, cfg_path, gpu, out_logs_dir, paths, env_extra,
        )
        if rc == 0:
            status_cb(gpu, ds, "ok", f"{dt:.0f}s")
            results.append((ds, "ok", dt, log_path,
                            {"kept": kept, "dropped": dropped}))
        else:
            status_cb(gpu, ds, "FAIL",
                      f"rc={rc} after {dt:.0f}s -- see {log_path}")
            results.append((ds, "fail", dt, log_path,
                            {"kept": kept, "dropped": dropped, "rc": rc}))
    return results


# ---------------------------------------------------------------------------
# Aggregation: read raw CSVs -> per-dataset means -> Table 9
# ---------------------------------------------------------------------------

def _f(x):
    try:
        v = float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return v if v is None or math.isfinite(v) else None


def _latest_csv(d):
    paths = sorted(Path(d).glob("vs_baseline_*.csv"))
    return paths[-1] if paths else None


def aggregate_dataset(csv_path):
    """Return dict per dataset: {side -> per-target list of e2e_means}.

    Aggregation: per-camera mean already in the CSV; we average per-camera
    rows within a (scene) group to get per-target means; the per-dataset
    mean is then the arithmetic mean of per-target means.
    """
    by_scene = defaultdict(list)
    n_cams = 0
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            by_scene[row["scene"]].append(row)
            n_cams += 1
    per_target = defaultdict(list)            # side -> list of per-target means
    per_target_phase = {                      # side -> phase -> list
        s: defaultdict(list) for s in SIDES
    }
    for scene, rows in by_scene.items():
        for s in SIDES:
            cam_means = [_f(r.get(f"{s}_e2e_ms")) for r in rows]
            cam_means = [v for v in cam_means if v is not None]
            if cam_means:
                per_target[s].append(statistics.fmean(cam_means))
            for phase in ("preprocess", "sort", "render"):
                vals = [_f(r.get(f"{s}_{phase}_ms")) for r in rows]
                vals = [v for v in vals if v is not None]
                if vals:
                    per_target_phase[s][phase].append(statistics.fmean(vals))
    # Per-dataset = arithmetic mean over targets.
    per_dataset_e2e = {}
    for s in SIDES:
        if per_target[s]:
            per_dataset_e2e[s] = statistics.fmean(per_target[s])
    per_dataset_pk = {}
    for s in SIDES:
        per_dataset_pk[s] = {
            phase: (statistics.fmean(vals) if vals else None)
            for phase, vals in per_target_phase[s].items()
        }
    return {
        "n_targets": len(by_scene),
        "n_cameras": n_cams,
        "e2e_per_target": per_target,
        "e2e_per_dataset": per_dataset_e2e,
        "perkernel_per_dataset": per_dataset_pk,
    }


def per_dataset_speedup(per_target_dict, ref="flash"):
    """Row-level mean speedup of each baseline vs the reference (PolySplat).

    Matches Table 9's "row-level mean speedup within each dataset" wording.
    Skips targets where either side is missing.
    """
    out = {}
    refs = per_target_dict.get(ref, [])
    for s in SIDES:
        if s == ref:
            continue
        others = per_target_dict.get(s, [])
        ratios = []
        for r_ref, r_o in zip(refs, others):
            if r_ref and r_o and r_ref > 0:
                ratios.append(r_o / r_ref)
        if ratios:
            out[s] = statistics.fmean(ratios)
    return out


def geom_mean(values):
    vals = [v for v in values if v and v > 0 and math.isfinite(v)]
    if not vals:
        return None
    return math.exp(statistics.fmean(math.log(v) for v in vals))


# ---------------------------------------------------------------------------
# LaTeX emission (matches the format of the existing tab:main fragment)
# ---------------------------------------------------------------------------

LATEX_HEADER = r"""\begin{table}[h]
\caption{Per-dataset forward-pass wall-clock (ms) and pairwise
speedups. All wall-clock columns report same-protocol per-target
means. Speedup columns are
the row-level mean speedup within each dataset; the bottom row is
the dataset-balanced geometric mean, computed from the unrounded
per-dataset numbers, and is therefore not required to be additive
or averageable across the per-row mean speedups. \emph{Cams} is the
camera count after uniform-$20$ sampling.}
\label{tab:main}
\centering
\footnotesize
\setlength{\tabcolsep}{2.6pt}
\renewcommand{\arraystretch}{1.05}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l r r r r r r r r r r r}
\toprule
& & & \multicolumn{5}{c}{Wall-clock (ms)}
& \multicolumn{4}{c}{$\times$ speedup of \polysplat\ vs.\ } \\
\cmidrule(lr){4-8}\cmidrule(l){9-12}
Dataset & Targets & Cams & \polysplat
& \flashgs & \gsplat & \flashthree & \threedgs
& \flashgs & \gsplat & \flashthree & \threedgs \\
\midrule
"""

def _fmt_ms(v):
    return f"${v:.2f}$" if v is not None else r"$-$"


def _fmt_x(v):
    return f"${v:.2f}$" if v is not None else r"$-$"


def _fmt_geo(v):
    """Bold, mathmode geom-mean cell. Falls back to '-' when unknown."""
    return r"$\mathbf{" + f"{v:.2f}" + r"}$" if v is not None else r"$-$"


def _latex_footer(geo_base, geo_gsplat, geo_f3dgs, geo_3dgs):
    """Hand-built footer to avoid str.format brace-escaping headaches."""
    return (
        "\\midrule\n"
        "\\multicolumn{8}{r}{\\textbf{Geom-mean (dataset-balanced)}\\quad}\n"
        f"& {_fmt_geo(geo_base)} & {_fmt_geo(geo_gsplat)} & "
        f"{_fmt_geo(geo_f3dgs)} & {_fmt_geo(geo_3dgs)} \\\\\n"
        "\\bottomrule\n"
        "\\end{tabular}}\n"
        "\\par\\smallskip\n"
        "\n"
        "\\end{table}\n"
    )


def emit_latex(per_dataset_rows, missing_datasets):
    """Render Table 9 as a LaTeX fragment.

    ``per_dataset_rows`` is a list of dicts, one per dataset, in the order
    of ``DATASETS``. Each dict has keys: dataset, n_targets, n_cameras,
    e2e (dict side->mean), speedup (dict side->mean ratio).
    """
    lines = [LATEX_HEADER]
    geom_inputs = {s: [] for s in TABLE9_BASELINES}
    for row in per_dataset_rows:
        ds = row["dataset"]
        # For the table escape underscores in the bucket name (e.g.
        # flashgs_data, worldengine_navtest, seathru-nerf is fine as-is).
        ds_tex = ds.replace("_", r"\_")
        e2e = row["e2e"]
        sp = row["speedup"]
        cells = [
            f"{ds_tex:<18}",
            f"${row['n_targets']}$",
            f"${row['n_cameras']}$",
            _fmt_ms(e2e.get("flash")),
            _fmt_ms(e2e.get("base")),
            _fmt_ms(e2e.get("gsplat")),
            _fmt_ms(e2e.get("f3dgs")),
            _fmt_ms(e2e.get("3dgs")),
            _fmt_x(sp.get("base")),
            _fmt_x(sp.get("gsplat")),
            _fmt_x(sp.get("f3dgs")),
            _fmt_x(sp.get("3dgs")),
        ]
        lines.append("  & ".join(cells) + r" \\" + "\n")
        for s in TABLE9_BASELINES:
            if s in sp:
                geom_inputs[s].append(sp[s])
    geo = {s: geom_mean(geom_inputs[s]) for s in TABLE9_BASELINES}
    lines.append(_latex_footer(
        geo["base"], geo["gsplat"], geo["f3dgs"], geo["3dgs"],
    ))
    if missing_datasets:
        lines.append("% NOTE: the following datasets were not benched on this run "
                     "(missing scenes locally or compare.py error):\n")
        for ds in missing_datasets:
            lines.append(f"%   - {ds}\n")
    return "".join(lines)


# ---------------------------------------------------------------------------
# Aggregator entry point
# ---------------------------------------------------------------------------

def aggregate_and_emit(out_root, run_meta=None):
    raw_runs = Path(out_root) / "raw_runs"
    per_dataset_rows = []
    missing = []
    for ds in DATASETS:
        ds_dir = raw_runs / ds
        latest = _latest_csv(ds_dir) if ds_dir.is_dir() else None
        if not latest:
            missing.append(ds)
            continue
        agg = aggregate_dataset(latest)
        if not agg["e2e_per_dataset"]:
            missing.append(ds)
            continue
        sp = per_dataset_speedup(agg["e2e_per_target"])
        per_dataset_rows.append({
            "dataset": ds,
            "n_targets": agg["n_targets"],
            "n_cameras": agg["n_cameras"],
            "e2e": agg["e2e_per_dataset"],
            "perkernel": agg["perkernel_per_dataset"],
            "speedup": sp,
            "csv": str(latest),
        })

    # ----- table9.csv ----------------------------------------------------
    csv_path = Path(out_root) / "table9.csv"
    fieldnames = ["dataset", "n_targets", "n_cameras"]
    for s in SIDES:
        fieldnames.append(f"{s}_e2e_ms")
    for s in TABLE9_BASELINES:
        fieldnames.append(f"x_{s}_over_polysplat")
    fieldnames.append("source_csv")
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in per_dataset_rows:
            out = {
                "dataset": row["dataset"],
                "n_targets": row["n_targets"],
                "n_cameras": row["n_cameras"],
                "source_csv": row["csv"],
            }
            for s in SIDES:
                v = row["e2e"].get(s)
                out[f"{s}_e2e_ms"] = f"{v:.4f}" if v is not None else ""
            for s in TABLE9_BASELINES:
                v = row["speedup"].get(s)
                out[f"x_{s}_over_polysplat"] = f"{v:.4f}" if v is not None else ""
            w.writerow(out)
        # headline geom-mean row
        geo_row = {"dataset": "geom_mean(dataset_balanced)",
                   "n_targets": "", "n_cameras": "", "source_csv": ""}
        for s in SIDES:
            geo_row[f"{s}_e2e_ms"] = ""
        for s in TABLE9_BASELINES:
            vals = [r["speedup"].get(s) for r in per_dataset_rows
                    if r["speedup"].get(s) is not None]
            gm = geom_mean(vals)
            geo_row[f"x_{s}_over_polysplat"] = f"{gm:.4f}" if gm is not None else ""
        w.writerow(geo_row)

    # ----- table9.tex ----------------------------------------------------
    tex_path = Path(out_root) / "table9.tex"
    tex_path.write_text(emit_latex(per_dataset_rows, missing))

    # ----- summary.md ----------------------------------------------------
    md_path = Path(out_root) / "summary.md"
    lines = ["# Table 9 reproduction summary\n",
             f"- generated_utc: {_dt.datetime.now(_dt.timezone.utc).isoformat()}\n",
             f"- output_root: `{out_root}`\n",
             f"- datasets reported: {len(per_dataset_rows)}/{len(DATASETS)}\n"]
    if missing:
        lines.append(f"- datasets missing: {', '.join(missing)}\n")
    if run_meta:
        lines.append(f"- backend paths: `{json.dumps(run_meta.get('paths', {}))}`\n")
        lines.append(f"- gpu shard: `{json.dumps(run_meta.get('shard', {}))}`\n")
    lines.append("\n## Per-dataset E2E (ms) and row-level mean speedup vs PolySplat\n\n")
    lines.append(
        "| dataset | targets | cams | polysplat | flashgs | gsplat | flashthree | 3dgs |"
        " x flashgs | x gsplat | x flashthree | x 3dgs |\n"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for row in per_dataset_rows:
        e = row["e2e"]
        sp = row["speedup"]

        def _ms(s):
            v = e.get(s)
            return f"{v:.2f}" if v is not None else "-"

        def _xx(s):
            v = sp.get(s)
            return f"{v:.2f}x" if v is not None else "-"

        lines.append(
            f"| {row['dataset']} | {row['n_targets']} | {row['n_cameras']} | "
            f"{_ms('flash')} | {_ms('base')} | {_ms('gsplat')} | {_ms('f3dgs')} | {_ms('3dgs')} | "
            f"{_xx('base')} | {_xx('gsplat')} | {_xx('f3dgs')} | {_xx('3dgs')} |\n"
        )
    lines.append("\n## Headline geometric mean (dataset-balanced)\n\n")
    for s in TABLE9_BASELINES:
        vals = [r["speedup"].get(s) for r in per_dataset_rows
                if r["speedup"].get(s) is not None]
        gm = geom_mean(vals)
        nice = SIDE_TO_TEX[s].replace("\\", "")
        lines.append(f"- vs {nice}: **{gm:.2f}x**\n" if gm is not None
                     else f"- vs {nice}: -\n")
    md_path.write_text("".join(lines))

    print(f"[aggregate] wrote {csv_path}")
    print(f"[aggregate] wrote {tex_path}")
    print(f"[aggregate] wrote {md_path}")
    return per_dataset_rows, missing


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------

def parse_shard(spec, gpus):
    """Parse a 'gpu_id:dataset,dataset|gpu_id:...' spec or fall back to default.

    If ``spec`` is None we use ``DEFAULT_SHARD`` filtered to the supplied
    list of GPU IDs (so passing --gpus 0,1 will rotate the default split).
    """
    if spec:
        out = {}
        for part in spec.split("|"):
            if not part.strip():
                continue
            gpu, ds_csv = part.split(":", 1)
            out[gpu.strip()] = [d.strip() for d in ds_csv.split(",") if d.strip()]
        return out
    if not gpus:
        return DEFAULT_SHARD
    if list(gpus) == DEFAULT_GPUS:
        return DEFAULT_SHARD
    # Round-robin assignment across the user-supplied GPU list.
    out = defaultdict(list)
    for i, ds in enumerate(DATASETS):
        out[gpus[i % len(gpus)]].append(ds)
    return dict(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--gpus", default=os.environ.get("POLYSPLAT_GPUS", ",".join(DEFAULT_GPUS)),
        help="comma-separated GPU IDs to use (default: %s)" % ",".join(DEFAULT_GPUS),
    )
    ap.add_argument(
        "--shard", default=os.environ.get("POLYSPLAT_SHARD"),
        help="explicit shard, e.g. '0:dl3dv,llff|1:eyeful,h3dgs'. "
             "Datasets not listed are skipped.",
    )
    ap.add_argument(
        "--out-root", default=os.environ.get("POLYSPLAT_OUT_ROOT"),
        help="output root (default: bench_results/table9_<timestamp>)",
    )
    ap.add_argument(
        "--smoke", action="store_true",
        default=bool(int(os.environ.get("POLYSPLAT_SMOKE", "0"))),
        help="quick smoke run (5 cameras, 5 measure runs)",
    )
    ap.add_argument(
        "--aggregate-only", action="store_true",
        help="skip benching; just aggregate from --out-root",
    )
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    shard = parse_shard(args.shard, gpus)

    repo_root = Path(__file__).resolve().parents[2]      # .../PolySplat
    if args.aggregate_only and not args.out_root:
        ap.error("--aggregate-only requires --out-root")
    if args.out_root:
        out_root = Path(args.out_root)
    else:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = repo_root / "bench_results" / f"table9_{ts}"

    if args.aggregate_only:
        if not out_root.is_dir():
            ap.error(f"--out-root does not exist: {out_root}")
        meta_path = out_root / "_meta.json"
        run_meta = None
        if meta_path.is_file():
            try:
                run_meta = json.loads(meta_path.read_text())
            except (OSError, json.JSONDecodeError):
                pass
        print(f"[aggregate-only] reading from {out_root}")
        aggregate_and_emit(out_root, run_meta)
        return

    paths = resolve_paths()
    out_root.mkdir(parents=True, exist_ok=True)
    out_configs_dir = out_root / "configs"; out_configs_dir.mkdir(exist_ok=True)
    out_runs_dir = out_root / "raw_runs"; out_runs_dir.mkdir(exist_ok=True)
    out_logs_dir = out_root / "logs"; out_logs_dir.mkdir(exist_ok=True)

    # Hostname and login name identify the machine a run came from, and
    # _meta.json travels with any shared bench_results bundle. Redact both by
    # default; set POLYSPLAT_RECORD_IDENTITY=1 when debugging a multi-host run.
    _record_identity = os.environ.get("POLYSPLAT_RECORD_IDENTITY") == "1"
    metadata_paths = paths if _record_identity else {
        key: (f"<{key}>" if value is not None else None)
        for key, value in paths.items()
    }
    run_meta = {
        "started_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "paths": metadata_paths,
        "shard": shard,
        "smoke": args.smoke,
        "host": os.uname().nodename if _record_identity else "<redacted>",
        "user": os.environ.get("USER", "?") if _record_identity else "<redacted>",
    }
    (out_root / "_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")

    print("=" * 80)
    print(f"Table 9 reproducer  (output: {out_root})")
    print(f"  shard: {json.dumps(shard)}")
    if args.smoke:
        print("  smoke mode: 5 cameras x 5 runs (NOT representative)")
    print(f"  backend paths:")
    for k, v in paths.items():
        print(f"    {k:<24} {v}")
    print("=" * 80)

    # ----- launch one shell-thread per GPU in parallel ------------------
    import threading
    status_lock = threading.Lock()

    def status(gpu, ds, state, msg):
        with status_lock:
            t = _dt.datetime.now().strftime("%H:%M:%S")
            print(f"[{t}] GPU{gpu:<2} {state:<8} {ds:<22} {msg}", flush=True)

    threads = []
    results = {}
    for gpu, ds_list in shard.items():
        def runner(_gpu=gpu, _ds_list=ds_list):
            results[_gpu] = shard_runner(
                _ds_list, _gpu,
                out_configs_dir, out_runs_dir, out_logs_dir,
                paths, args.smoke, env_extra=None, status_cb=status,
            )
        t = threading.Thread(target=runner, name=f"gpu-{gpu}", daemon=False)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    # ----- per-shard summary log ----------------------------------------
    per_shard = {}
    for gpu, rows in results.items():
        per_shard[gpu] = [
            {"dataset": ds, "status": st, "wall_s": round(dt, 1),
             "log": log,
             "kept_scenes": len(detail.get("kept", [])),
             "dropped_scenes": len(detail.get("dropped", []))}
            for (ds, st, dt, log, detail) in rows
        ]
    run_meta["per_shard"] = per_shard
    run_meta["finished_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    (out_root / "_meta.json").write_text(json.dumps(run_meta, indent=2) + "\n")

    # ----- aggregate -----------------------------------------------------
    print()
    print("=" * 80)
    print("aggregating ...")
    print("=" * 80)
    aggregate_and_emit(out_root, run_meta)
    print()
    print(f"Done. Table 9 LaTeX fragment: {out_root}/table9.tex")


if __name__ == "__main__":
    main()
