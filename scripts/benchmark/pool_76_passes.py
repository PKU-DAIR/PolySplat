#!/usr/bin/env python3
"""Pool two reversed-order 76-target passes exactly the way the released
`..._pooled/summary.md` did.

For each backend and target the camera means are averaged within each pass and
then across the two passes; target speedup is FlashGS ms / PolySplat ms; each
dataset is the arithmetic mean of its target speedups; the headline is the
geometric mean of the 12 equally weighted dataset speedups.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def load(pass_dir: Path) -> dict[tuple[str, str], dict]:
    out = {}
    with (pass_dir / "target_summary.csv").open() as f:
        for r in csv.DictReader(f):
            if r.get("error"):
                continue
            out[(r["dataset"], r["target"])] = dict(
                ps=float(r["polysplat_mean_ms"]),
                fg=float(r["flashgs_mean_ms"]),
                cams=int(r["matched_cameras"]),
            )
    return out


def gmean(v: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in v) / len(v))


def summarize(passes: list[dict]) -> tuple[dict, float]:
    keys = set(passes[0])
    for p in passes[1:]:
        keys &= set(p)
    per_ds: dict[str, list[float]] = defaultdict(list)
    per_ds_ms: dict[str, list[tuple[float, float]]] = defaultdict(list)
    tgt_speedups = []
    for k in sorted(keys):
        ps = sum(p[k]["ps"] for p in passes) / len(passes)
        fg = sum(p[k]["fg"] for p in passes) / len(passes)
        sp = fg / ps
        per_ds[k[0]].append(sp)
        per_ds_ms[k[0]].append((ps, fg))
        tgt_speedups.append(sp)
    ds = {}
    for d, sps in per_ds.items():
        mss = per_ds_ms[d]
        ds[d] = dict(
            targets=len(sps),
            speedup=sum(sps) / len(sps),
            ps_ms=sum(m[0] for m in mss) / len(mss),
            fg_ms=sum(m[1] for m in mss) / len(mss),
            wins=sum(1 for s in sps if s > 1.0),
        )
    return ds, gmean(tgt_speedups)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("passes", nargs="+", type=Path)
    ap.add_argument("--label", default="")
    ap.add_argument("--compare", type=Path, default=None,
                    help="a released pooled dataset_summary.csv to diff against")
    args = ap.parse_args()

    loaded = [load(p) for p in args.passes]
    ds, tgt_gm = summarize(loaded)
    headline = gmean([v["speedup"] for v in ds.values()])

    per_pass = []
    for i, p in enumerate(loaded, 1):
        d, _ = summarize([p])
        per_pass.append(gmean([v["speedup"] for v in d.values()]))

    base = {}
    if args.compare and args.compare.exists():
        with args.compare.open() as f:
            for r in csv.DictReader(f):
                base[r["dataset"]] = float(r["polysplat_speedup"])

    print(f"# 76-target pooled result {args.label}")
    print(f"passes: {', '.join(p.name for p in args.passes)}\n")
    hdr = (f"{'dataset':22s} {'tgts':>5s} {'PolySplat ms':>13s} {'FlashGS ms':>11s} "
           f"{'speedup':>9s} {'wins':>5s}")
    if base:
        hdr += f" {'baseline':>9s} {'delta':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for d in sorted(ds):
        v = ds[d]
        line = (f"{d:22s} {v['targets']:5d} {v['ps_ms']:13.4f} {v['fg_ms']:11.4f} "
                f"{v['speedup']:9.4f} {v['wins']:3d}/{v['targets']:<2d}")
        if base and d in base:
            line += f" {base[d]:9.4f} {(v['speedup']/base[d]-1)*100:+7.2f}%"
        print(line)
    print("-" * len(hdr))
    tot_w = sum(v["wins"] for v in ds.values())
    tot_t = sum(v["targets"] for v in ds.values())
    print(f"{'targets':22s} {tot_t:5d}  wins {tot_w}/{tot_t}")
    for i, g in enumerate(per_pass, 1):
        print(f"pass {i} dataset-balanced geomean : {g:.6f}x")
    print(f"**two-pass pooled dataset-balanced** : {headline:.6f}x")
    print(f"target-level geometric mean          : {tgt_gm:.6f}x")
    if base:
        rel = gmean([base[d] for d in ds if d in base])
        print(f"released pooled (same method)        : {rel:.6f}x")
        print(f"relative improvement                 : {(headline/rel-1)*100:+.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
