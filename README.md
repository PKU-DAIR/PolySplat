# PolySplat: Workload-Regime-Aware Rasterization for 3D Gaussian Splatting

Official PyTorch/CUDA implementation of **PolySplat: Workload-Regime-Aware Rasterization for 3D Gaussian Splatting**.

PolySplat is a CUDA forward-pass rasterizer for 3D Gaussian Splatting (3DGS) built for consistent acceleration across diverse workload regimes—including scenes with up to 56.5M Gaussians and 9K interactive rendering. It introduces three-way adaptive tile-key dispatch (`preprocess.cu`), asynchronous shared-memory feature staging (`render.cu`), and centralized persistent tile scheduling (`render.cu`), achieving a **1.542×** dataset-balanced geometric-mean speedup over upstream FlashGS across all 76/76 benchmark targets at strict lossless quality.

## Requirements

- NVIDIA GPU with compute capability ≥ 8.0 (H100 / A100)
- CUDA Toolkit ≥ 12.1 (`CUDA_HOME` exported, `nvcc` available)
- Python ≥ 3.10 and CUDA-enabled PyTorch ≥ 2.1
- C++17 compiler (`g++ ≥ 9`), `setuptools`, `pybind11`

GLM 0.9.9.8 is vendored under `csrc/glm/`; CUB/CCCL is used from the system CUDA Toolkit.

## Installation

```bash
pip install -r requirements.txt
python setup.py build_ext --inplace   # build polysplat extension in-place
# or install into the current environment:
pip install .
```

## Quick Start

Given a standard INRIA-format trained scene directory (`point_cloud/iteration_30000/point_cloud.ply` and `cameras.json`), render all views to `<scene_dir>/test_out/`:

```bash
python example.py /path/to/scene_dir
```

Python API usage:

```python
import json
import torch
from example import Scene, Camera, Rasterizer

device = torch.device("cuda:0")
bg_color = torch.zeros(3, dtype=torch.float32)

scene = Scene(device)
scene.loadPly("scene_dir/point_cloud/iteration_30000/point_cloud.ply")

with open("scene_dir/cameras.json") as f:
    cams = [Camera(c) for c in json.load(f)]

rast = Rasterizer(scene, MAX_NUM_RENDERED=2**27, MAX_NUM_TILES=2**20)
img = rast.forward(
    scene, cams[0], bg_color,
    render_variant="preranges_smem_persistent_lite_e2e",
)
```

Use `preranges_smem_persistent_lite_e2e` for fused end-to-end wall-clock rendering, or `preranges_smem_persistent_lite` when profiling individual `preprocess` / `sort` / `render` stages.

## Benchmarking & Reproduction

Run all timing experiments on an otherwise idle GPU.

```bash
# Single-scene end-to-end & per-stage timing
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark/bench_polysplat.py \
    /path/to/scene_dir --cameras 20 --warmup 10 --runs 50

# Batch evaluation across dataset buckets
CUDA_VISIBLE_DEVICES=0 python scripts/benchmark/batch_bench.py \
    --root /path/to/3dgs_models --warmup 10 --runs 50 \
    --out-csv bench_results/all_scenes.csv --out-md bench_results/all_scenes.md

# Pinned 76-target comparison against upstream FlashGS (cdfc4e4002)
python scripts/benchmark/bench_flashgs_vs_polysplat_76.py \
    --flashgs-dir /path/to/flashgs --data-root /path/to/polysplat-76 --gpu 0

# Numerical correctness verification
pip install -r requirements-eval.txt
python scripts/correctness/check.py --config scripts/correctness/config.smoke.json
```

See [`data/README.md`](data/README.md) for constructing the 76-target benchmark from upstream sources and [`scripts/benchmark/README_table9.md`](scripts/benchmark/README_table9.md) for multi-backend evaluation against FlashGS, gsplat, Flash3DGS, and INRIA 3DGS.

## Repository Structure

```text
├── csrc/
│   ├── ops.h & pybind.cpp         # C++ interface and Python bindings
│   ├── glm/                       # Vendored GLM library
│   └── cuda_rasterizer/           # CUDA kernels (preprocess, sort, gather, render)
├── data/                          # 76-target benchmark manifests and constructor
├── scripts/
│   ├── benchmark/                 # Single-scene, batch, and cross-backend benchmarks
│   └── correctness/               # Pixel-level and ground-truth quality checks
├── example.py                     # High-level Rasterizer wrapper and CLI example
└── setup.py                       # CUDA extension build script
```

## License

Released under the [MIT License](LICENSE). Portions derived from FlashGS and vendored GLM notices are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
