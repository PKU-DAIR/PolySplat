# Reproducing the main results table on a fresh machine

This document targets one scenario: `run_table9.py` already works somewhere,
and you now want a **complete** reproduction of the paper's main results table
on a brand-new machine — PolySplat against FlashGS / gsplat / FlashThree /
3DGS, across 12 dataset buckets and 76 targets.

One full pass on 2 × H100-80GB takes roughly **80 minutes**.

------------------------------------------------------------------------

## 1. Hardware and environment

- **Two NVIDIA GPUs** (any recent architecture: H100, A100 and L40 are all
  fine). Defaults are GPU 0 and GPU 1, overridable with `POLYSPLAT_GPUS`.
  The heaviest targets (`h3dgs/campus_full`, `eyeful/table`) peak at about
  22 GB on a single GPU.
- **CUDA + PyTorch** versions must match whatever you built FlashGS / gsplat /
  3DGS against. The reference numbers were produced with CUDA 12.x and
  PyTorch 2.x.
- **~250 GB of free disk** for the prepared data tree, plus ~5 GB for the raw
  CSVs.

All five backends (the PolySplat build, the pinned upstream FlashGS baseline,
gsplat, gaussian-splatting, flash3dgs) must be built before the run. The
JIT-compiled ones (gsplat, flash3dgs) spend an extra 1–3 minutes on their
first launch filling the Torch extension cache; subsequent launches are warm.

------------------------------------------------------------------------

## 2. Lay out the five backend trees

The orchestrator shells out to `scripts/compare_vs_baseline/compare.py` inside
the PolySplat benchmark-harness tree. That companion tree contains the
multi-backend adapters and is separate from this CUDA-extension release. Point
`POLYSPLAT_FLASHGS_DIR` at a checkout of that harness. All four
upstream comparator trees must also be present.

```bash
# Pick any prefix.
export POLYSPLAT_REPOS_ROOT=/opt/polysplat-repos
export POLYSPLAT_FLASHGS_DIR=/path/to/polysplat-benchmark-harness

git clone https://github.com/InternLandMark/FlashGS.git \
  "$POLYSPLAT_REPOS_ROOT/cmp/flashgs_upstream"
git clone https://github.com/nerfstudio-project/gsplat.git \
  "$POLYSPLAT_REPOS_ROOT/gsplat"
git clone https://github.com/graphdeco-inria/gaussian-splatting.git \
  "$POLYSPLAT_REPOS_ROOT/gaussian-splatting"
git clone https://github.com/LingjunGao/flash3dgs.git \
  "$POLYSPLAT_REPOS_ROOT/flash3dgs"

git -C "$POLYSPLAT_REPOS_ROOT/cmp/flashgs_upstream" checkout cdfc4e4002318423eda356eed02df8e01fa32cb6
git -C "$POLYSPLAT_REPOS_ROOT/gsplat" checkout 4e02c700911cf100d3a10f85ea328ff1857dff8d
git -C "$POLYSPLAT_REPOS_ROOT/gaussian-splatting" checkout 54c035f7834b564019656c3e3fcc3646292f727d
git -C "$POLYSPLAT_REPOS_ROOT/flash3dgs" checkout 83b6524ba7e20f8d53b9c4b0e6e80e475dab6553

# Build/install each per its own README, e.g.:
( cd "$POLYSPLAT_FLASHGS_DIR"                     && python setup.py build_ext --inplace )
( cd "$POLYSPLAT_REPOS_ROOT/cmp/flashgs_upstream" && python setup.py build_ext --inplace )
( cd "$POLYSPLAT_REPOS_ROOT/gsplat"               && pip install -e . )
( cd "$POLYSPLAT_REPOS_ROOT/gaussian-splatting"   && pip install -e submodules/diff-gaussian-rasterization )
( cd "$POLYSPLAT_REPOS_ROOT/flash3dgs"            && pip install -e . )
```

Any tree that is not at `$POLYSPLAT_REPOS_ROOT/<name>` can be pointed at
individually:

```
POLYSPLAT_FLASHGS_DIR=...           # companion tree containing compare.py + the PolySplat-side build
POLYSPLAT_FLASHGS_BASELINE_DIR=...  # baseline pinned to commit cdfc4e4002
POLYSPLAT_GSPLAT_DIR=...
POLYSPLAT_GS3D_DIR=...
POLYSPLAT_FLASH3DGS_DIR=...
```

Self-check after installing (every backend should report OK):

```bash
PYTHONPATH=$POLYSPLAT_REPOS_ROOT/FlashGS python -c "
import importlib
for mod, label in [
    ('flash_gaussian_splatting', 'head'),
    ('gsplat', 'gsplat'),
    ('diff_gaussian_rasterization', '3dgs'),
]:
    try:
        importlib.import_module(mod); print(f'OK   {label}')
    except Exception as e:
        print(f'FAIL {label}: {e}')
"
```

------------------------------------------------------------------------

## 3. Get the data across (~237 GB)

If you already have a prepared data tree elsewhere, `rsync` is the fastest
route:

```bash
rsync -av --progress \
    <source-host>:/path/to/polysplat/ \
    /your/path/to/polysplat/
```

Wherever it lives, the layout must be:

```
$POLYSPLAT_DATA_ROOT/
├── trained_3dgs/<bucket>/<scene>_30k/    # 12 buckets, 76 trained models (speed)
├── flashgs_data/<scene>/                  # 13 canonical MipNeRF360 + T&T + DB scenes
└── <bucket>/<scene>/<images_dir>/         # PSNR ground truth (11 buckets; PSNR only)
```

(For the main results table you only need `trained_3dgs/` and
`flashgs_data/`; the ground-truth images are for PSNR.)

If you do **not** have a prepared tree, build one from the public manifests
with [`data/setup_76.sh`](../../data/README.md). Do not rely on a temporary
directory layout copied off some development machine.

------------------------------------------------------------------------

## 4. Run

```bash
POLYSPLAT_DATA_ROOT=/your/path/to/polysplat \
POLYSPLAT_GPUS=0,1 \
  bash scripts/benchmark/run_table9.sh
```

That is the whole invocation. Notes:

- If the five backend trees are not under `$POLYSPLAT_REPOS_ROOT/<name>`, add
  the corresponding `POLYSPLAT_*_DIR` variables.
- `POLYSPLAT_GPUS` accepts any two GPU IDs; the default is `0,1`.
- On a single-GPU machine, pass one ID. The script round-robins all 12
  datasets onto that GPU (~150 minutes, versus ~80 minutes on two GPUs).
- `POLYSPLAT_SMOKE=1` is smoke-test mode: 5 cameras × 5 runs per dataset,
  about 5 minutes end to end. Smoke-test first on a new machine to catch
  missing libraries and wrong paths before committing to a full run.
- The orchestrator uses threads to drive both GPUs in parallel. Each GPU
  processes its assigned datasets serially, so `nvidia-smi` will show ~10 s
  idle gaps between datasets while subprocesses start. That is expected.

To detach after launching:

```bash
nohup env POLYSPLAT_DATA_ROOT=/your/path/to/polysplat \
        POLYSPLAT_GPUS=0,1 \
    bash scripts/benchmark/run_table9.sh \
    > /tmp/table9.log 2>&1 &
echo "PID=$!"
```

Follow progress with:

```bash
tail -f bench_results/table9_<timestamp>/_orchestrator.log
```

------------------------------------------------------------------------

## 5. Output files

Everything lands in `bench_results/table9_<timestamp>/` (relocatable with
`POLYSPLAT_OUT_ROOT=...` or `--out-root`):

| File | Description |
|---|---|
| `table9.tex` | LaTeX fragment for the paper's main results table |
| `table9.csv` | 12 rows plus a headline geometric-mean row; machine-readable |
| `summary.md` | Human-readable summary: per-dataset numbers plus the headline geomean |
| `raw_runs/<dataset>/vs_baseline_<timestamp>.csv` | Raw per-camera × per-backend measurements (aggregator input) |
| `logs/<dataset>.log` | Full `compare.py` stdout/stderr per dataset |
| `configs/<dataset>.json` | The config actually used, with paths rewritten for this host |
| `_meta.json` | Metadata: path resolution, GPU sharding, host, per-dataset wall-clock |

------------------------------------------------------------------------

## 6. Re-aggregate without re-running

If the measurements are already done and you only want to regenerate
`table9.tex` — after editing the LaTeX template, or after filling in a
missing dataset:

```bash
python scripts/benchmark/run_table9.py \
    --aggregate-only \
    --out-root /path/to/table9_<timestamp>
```

The aggregator scans `raw_runs/*/vs_baseline_*.csv`, takes the newest CSV per
dataset, and rewrites `table9.{csv,tex}` and `summary.md`.

------------------------------------------------------------------------

## 7. Resuming after an interrupted run

The script has no built-in resume, but the output layout makes continuation
straightforward: re-run the missing datasets into the same out-root.

```bash
# Say the original run died partway through and h3dgs is missing:
POLYSPLAT_GPUS=0 \
  python scripts/benchmark/run_table9.py \
  --shard "0:h3dgs" \
  --out-root /path/to/table9_<timestamp>     # same out-root as the original

# Then re-aggregate; the new CSV is picked up automatically:
python scripts/benchmark/run_table9.py --aggregate-only \
  --out-root /path/to/table9_<timestamp>
```

Because the aggregator takes the **newest** CSV in each `raw_runs/<dataset>/`,
a re-run automatically supersedes the older measurement.

------------------------------------------------------------------------

## 8. Checking the result against the paper

On a clean reproduction, four of the five backend columns should land within
±1 %. `flash3dgs` (FlashThree) is the exception: ~5 % run-to-run variation is
**normal**, because its early-sorting heuristic is sensitive to GPU context
and picks slightly different kernels on each launch.

Health checks:

| What you should see | Where |
|---|---|
| PolySplat / FlashGS / gsplat / 3DGS columns within ±1 % of the paper | `table9.csv` |
| Dataset-balanced geometric-mean speedups `1.26× / 2.27× / 4.58× / 6.48×` | last row of `table9.csv`, or `summary.md` |
| All 12 datasets present, no `missing` note at the end of `table9.tex` | tail of `table9.tex` |

If `flash3dgs` is off by more than ~10 %, the usual cause is a stale Torch
extension cache. Clear it and re-run:

```bash
rm -rf /tmp/flash3dgs_torch_ext_gpu*
```

------------------------------------------------------------------------

## 9. Common errors

**`compare.py driver not found`** — `POLYSPLAT_FLASHGS_DIR` is not pointing at
a directory containing `scripts/compare_vs_baseline/compare.py`. Check the
path.

**`baseline_commit / baseline_worktree mismatch`** — the baseline tree at
`POLYSPLAT_FLASHGS_BASELINE_DIR` is at the wrong commit. Either reset it to
`cdfc4e4002`, or delete the directory and let the driver rebuild the worktree
on its first run.

**`GPU precheck saw busy`** — another process is occupying the GPU. The
orchestrator passes `FLASHGS_SKIP_GPU_CHECK=1` internally, so this only
surfaces when you invoke `compare.py` by hand.

**A dataset collapses to 0 scenes** — directories are missing under
`$POLYSPLAT_DATA_ROOT/trained_3dgs/<bucket>/`. Check that the bucket exists
and that all `*_30k` subdirectories are present (h3dgs also needs `*_full`).

**Subprocess killed by SIGKILL (rc=-9)** — out of GPU memory. The largest
target, `h3dgs/campus_full`, peaks around 22 GB; make sure nothing else is
resident on the GPU.

------------------------------------------------------------------------

## 10. One-line summary

On a fresh machine with all five backends under `$POLYSPLAT_REPOS_ROOT` and
the data tree at `$DATA`:

```bash
POLYSPLAT_DATA_ROOT=$DATA POLYSPLAT_GPUS=0,1 \
    bash /path/to/PolySplat/scripts/benchmark/run_table9.sh
```

Output: `<repo>/bench_results/table9_<timestamp>/table9.tex`, ready to
`\input{}` into the manuscript.
