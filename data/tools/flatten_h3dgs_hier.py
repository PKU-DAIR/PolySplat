#!/usr/bin/env python3
"""Flatten depth-0 leaves from an H3DGS ``merged.hier`` into 3DGS PLY."""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np


NODE_COMPRESSED = np.dtype([
    ("parent", "<i4"), ("start", "<i4"), ("start_children", "<i4"),
    ("depth", "<i2"), ("count_children", "<i2"),
    ("count_leafs", "<i2"), ("count_merged", "<i2"),
])
NODE_PLAIN = np.dtype([
    ("depth", "<i4"), ("parent", "<i4"), ("start", "<i4"),
    ("count_leafs", "<i4"), ("count_merged", "<i4"),
    ("start_children", "<i4"), ("count_children", "<i4"),
])
OUT_FLOATS = 62


@dataclass
class Layout:
    path: Path
    compressed: bool
    gaussian_count: int
    node_count: int
    pos: int
    rot: int
    scale: int
    opacity: int
    sh: int
    nodes: int


def inspect(path: Path) -> Layout:
    with path.open("rb") as handle:
        raw_count = struct.unpack("<i", handle.read(4))[0]
        compressed = raw_count < 0
        count = -raw_count if compressed else raw_count
        pos = 4
        rot = pos + count * 12
        scale = rot + count * (8 if compressed else 16)
        opacity = scale + count * (6 if compressed else 12)
        sh = opacity + count * (2 if compressed else 4)
        node_count_offset = sh + count * (96 if compressed else 192)
        handle.seek(node_count_offset)
        node_count = struct.unpack("<i", handle.read(4))[0]
    dtype = NODE_COMPRESSED if compressed else NODE_PLAIN
    return Layout(path, compressed, count, node_count, pos, rot, scale,
                  opacity, sh, node_count_offset + 4)


def leaf_mask(layout: Layout, chunk: int = 5_000_000) -> np.ndarray:
    dtype = NODE_COMPRESSED if layout.compressed else NODE_PLAIN
    mask = np.zeros(layout.gaussian_count, dtype=np.bool_)
    with layout.path.open("rb") as handle:
        handle.seek(layout.nodes)
        processed = 0
        while processed < layout.node_count:
            nodes = np.fromfile(handle, dtype=dtype,
                                count=min(chunk, layout.node_count - processed))
            if not nodes.size:
                break
            leaves = nodes[nodes["depth"] == 0]
            for start, count in zip(leaves["start"], leaves["count_leafs"]):
                mask[int(start):int(start) + int(count)] = True
            processed += nodes.size
            print(f"hierarchy nodes {processed:,}/{layout.node_count:,}", flush=True)
    if processed != layout.node_count:
        raise RuntimeError("hierarchy node array is truncated")
    return mask


def header(count: int) -> bytes:
    properties = ["x", "y", "z", "nx", "ny", "nz"]
    properties += [f"f_dc_{index}" for index in range(3)]
    properties += [f"f_rest_{index}" for index in range(45)]
    properties += ["opacity", "scale_0", "scale_1", "scale_2",
                   "rot_0", "rot_1", "rot_2", "rot_3"]
    lines = ["ply", "format binary_little_endian 1.0",
             f"element vertex {count}"]
    lines += [f"property float {name}" for name in properties]
    lines += ["end_header"]
    return ("\n".join(lines) + "\n").encode("ascii")


def inverse_sigmoid(alpha: np.ndarray) -> np.ndarray:
    alpha = np.clip(alpha, 1e-6, 1.0 - 1e-6)
    return np.log(alpha) - np.log1p(-alpha)


def flatten(hierarchy: Path, output: Path, chunk: int = 250_000) -> int:
    layout = inspect(hierarchy)
    print(f"hierarchy compressed={layout.compressed} "
          f"gaussians={layout.gaussian_count:,} nodes={layout.node_count:,}")
    selected = leaf_mask(layout)
    count = int(selected.sum())
    half_or_float = np.float16 if layout.compressed else np.float32
    pos = np.memmap(hierarchy, "r", offset=layout.pos, dtype=np.float32,
                    shape=(layout.gaussian_count, 3))
    rot = np.memmap(hierarchy, "r", offset=layout.rot, dtype=half_or_float,
                    shape=(layout.gaussian_count, 4))
    scale = np.memmap(hierarchy, "r", offset=layout.scale, dtype=half_or_float,
                      shape=(layout.gaussian_count, 3))
    opacity = np.memmap(hierarchy, "r", offset=layout.opacity, dtype=half_or_float,
                        shape=(layout.gaussian_count, 1))
    sh = np.memmap(hierarchy, "r", offset=layout.sh, dtype=half_or_float,
                   shape=(layout.gaussian_count, 48))
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output.open("wb") as handle:
        handle.write(header(count))
        for begin in range(0, layout.gaussian_count, chunk):
            end = min(begin + chunk, layout.gaussian_count)
            choose = selected[begin:end]
            if not choose.any():
                continue
            xyz = np.asarray(pos[begin:end][choose], dtype=np.float32)
            size = xyz.shape[0]
            values = np.empty((size, OUT_FLOATS), dtype=np.float32)
            values[:, :3] = xyz
            values[:, 3:6] = 0
            sh_values = np.asarray(sh[begin:end][choose], dtype=np.float32).reshape(size, 16, 3)
            values[:, 6:9] = sh_values[:, 0]
            values[:, 9:54] = sh_values[:, 1:].transpose(0, 2, 1).reshape(size, 45)
            values[:, 54:55] = inverse_sigmoid(
                np.asarray(opacity[begin:end][choose], dtype=np.float32)
            )
            values[:, 55:58] = np.asarray(scale[begin:end][choose], dtype=np.float32)
            values[:, 58:62] = np.asarray(rot[begin:end][choose], dtype=np.float32)
            handle.write(values.tobytes())
            written += size
            print(f"hierarchy leaves {written:,}/{count:,}", flush=True)
    if written != count:
        raise RuntimeError(f"wrote {written} vertices, expected {count}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hierarchy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count = flatten(args.hierarchy, args.output)
    print(f"wrote {args.output} ({count:,} vertices)")


if __name__ == "__main__":
    main()
