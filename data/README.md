# PolySplat 76-target benchmark constructor

This directory contains the **construction recipe**, not a dataset
release.  It downloads data from its original publishers, prepares
INRIA 3DGS inputs, trains the paper targets, and checks the result
against frozen metadata.  Third-party images, COLMAP reconstructions,
and trained models are deliberately excluded from this repository.

## Reproducibility boundary

The paper benchmark has exactly 76 targets:

| acquisition state | targets | meaning |
|---|---:|---|
| automatic public source | 49 | the constructor can fetch these directly |
| public, terms/manual step required | 27 | the user must accept the upstream terms and/or provide the documented input |
| no upstream acquisition route | 0 | every paper target has a documented source |

Thus, all **76/76** paper targets have a reproducible upstream
construction route.  Two H3DGS Campus targets come from Inria's public
Campus scene/result archives.  The three WorldEngine targets come from
the official OpenDriveLab WorldEngine `navtest` release and require an
explicit acknowledgement of its CC-BY-NC-SA-4.0 terms.  The constructor
never replaces a target with similarly named or visually similar data.
`--allow-incomplete` changes the exit policy, not the meaning of
“complete”.

See [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md) before downloading
anything.  “Publicly downloadable” does not imply that redistribution
is permitted.

## Quick start

Prerequisites are Linux, Git, Git LFS, `curl`, about 400 GB of free
space, and an NVIDIA CUDA environment suitable for the reference 3DGS
implementation.  Training is pinned to physical **GPU 0** by the
constructor.

```bash
# Show every target and its acquisition state.  No network or GPU use.
./data/setup_76.sh status

# Check tools and GPU 0.
./data/setup_76.sh doctor

# Preview every command without changing the work directory.
./data/setup_76.sh all --root /path/to/polysplat-76 --dry-run \
  --accept-restricted --allow-community-mirrors --allow-incomplete

# Fetch, prepare, train, and verify every target whose terms/input are ready.
./data/setup_76.sh all --root /path/to/polysplat-76 \
  --accept-restricted --allow-community-mirrors --allow-incomplete
```

Stages are independently resumable:

```bash
./data/setup_76.sh bootstrap --root /path/to/polysplat-76
./data/setup_76.sh fetch     --root /path/to/polysplat-76
./data/setup_76.sh prepare   --root /path/to/polysplat-76
./data/setup_76.sh train     --root /path/to/polysplat-76
./data/setup_76.sh verify    --root /path/to/polysplat-76
```

Restrict a run by bucket or target:

```bash
./data/setup_76.sh all --root /path/to/polysplat-76 \
  --datasets llff,zipnerf

./data/setup_76.sh all --root /path/to/polysplat-76 \
  --targets fern_30k,berlin_30k
```

The shell wrapper only selects Python and forwards arguments.  The
actual CLI is `python data/build_76.py --help`.

## Manual and gated inputs

Run `status` for the exact list and paths.  In summary:

- Tanks and Temples targets require acceptance of its upstream terms.
  The frozen public constructor is a community conversion, so both
  `--accept-restricted` and `--allow-community-mirrors` are required.
- DL3DV scenes must be obtained by the user under the DL3DV terms and
  placed at the paths printed by `status`.
- UrbanScene3D Residence requires the user-provided images plus the
  Mega-NeRF refined camera poses, converted to the standard COLMAP
  layout printed by `status`.
- WorldEngine is fetched from the official OpenDriveLab Hugging Face
  release only after `--accept-restricted` is supplied.  This flag
  records the user's acknowledgement; it does not change or waive the
  upstream CC-BY-NC-SA-4.0 license.

No click-through terms are silently accepted by the script.

## Campus and WorldEngine reconstruction

The five targets that previously appeared unavailable are ordinary
upstream constructions:

- `campus_30k` and `campus_full`: download Inria's official Campus
  calibration and result archives, then convert the scaffold PLY or
  flatten `merged.hier`, exactly as for SmallCity.
- the three `worldengine_navtest/*_30k` targets: stream the first three
  scenes from the pinned official WorldEngine `part001.tar.gz`; convert
  the MTGS checkpoint's static `background + skybox` components to an
  INRIA PLY; reconstruct all 10 Hz cameras from
  `video_scene_dict.pkl`; self-render JPEG training views on GPU 0;
  create a deterministic COLMAP text model; and train the reference
  3DGS implementation for 30,000 iterations.

The WorldEngine archive is about 34 GB, but the three benchmark scenes
are its first three contiguous members.  The fetch helper reads the TAR
as a stream and closes the transfer immediately after the third scene,
so a normal run transfers only the needed prefix (roughly 1–2 GB).
The archive URL is pinned to the publisher commit, and its full-file
SHA-256/LFS OID is frozen in the manifest.

To reconstruct only these three targets:

```bash
./data/setup_76.sh all --root /path/to/polysplat-76 \
  --datasets worldengine_navtest --accept-restricted
```

## Output layout

```text
<root>/
├── downloads/                  # resumable upstream archives
├── raw/                        # extracted upstream material
├── prepared/                   # standard INRIA training inputs
├── tools/
│   ├── gaussian-splatting/     # pinned reference trainer
│   └── nerfbaselines/          # pinned acquisition helper
├── envs/                       # isolated Python environments
├── flashgs_data/<scene>/       # official canonical pretrained models
└── trained_3dgs/<bucket>/<target>/
    ├── cameras.json
    ├── point_cloud.ply         # compatibility symlink
    └── point_cloud/iteration_30000/point_cloud.ply
```

The canonical 13 are the official GraphDeco pretrained models.  The
other regular targets use the pinned reference trainer for 30,000
iterations.  SmallCity and Campus targets are deterministic conversions
of the official hierarchical releases and do not run 30K optimization.

## Frozen protocol

- reference trainer, acquisition helper, and benchmark comparator commits:
  [configs/software-lock.json](configs/software-lock.json)
- target order, acquisition state, input adapter, and training options:
  [manifests/benchmark-76-v1.json](manifests/benchmark-76-v1.json)
- exact benchmark camera subset:
  [manifests/cameras-76-v1.json](manifests/cameras-76-v1.json)
- paper reference artifact fingerprints:
  [manifests/reference-artifacts-76-v1.json](manifests/reference-artifacts-76-v1.json)

Seventy-five targets use 20 camera indices spaced uniformly across the
complete `cameras.json`, including both endpoints.  SeaThru Panama has
18 cameras and uses all 18.  The timing protocol is 10 warm-up renders
and 50 CUDA-event measurements per camera.

Random seeds and source revisions are fixed, but freshly trained files
are not promised to be byte-identical across GPU architectures, CUDA
libraries, or COLMAP conversions.  Verification therefore has two
levels:

1. structural checks (required): target identity, camera metadata,
   iteration, and readable PLY;
2. frozen SHA-256 checks (optional `--strict-hash`): byte identity with
   the artifacts used for the paper.

## Failure and resume behavior

Downloads use `.part` files and `curl --continue-at -`.  Every expensive
stage writes a completion marker only after validating its outputs.
Re-running the same command skips completed targets, while child-process
output is streamed to the terminal (and can be captured with `tee`).

Without `--allow-incomplete`, `all` and `verify` return non-zero unless
all 76 targets exist.  With it, they may return success after building
the inputs currently provisioned, while still printing the actual count
and all missing target IDs.

## Maintainer-only manifest freezing

The repository contains no reference models.  A maintainer who has the
paper model tree can regenerate fingerprints without copying data:

```bash
python data/tools/freeze_reference.py \
  --models-root /path/to/paper-assets \
  --benchmark-raw /path/to/paper-benchmark/raw \
  --output-dir data/manifests
```

Review the diff carefully.  Changing a target, camera list, or artifact
hash defines a new benchmark version.
