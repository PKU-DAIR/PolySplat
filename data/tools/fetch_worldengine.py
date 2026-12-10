#!/usr/bin/env python3
"""Stream only the requested scenes from WorldEngine navtest part001.

The official archive is about 34 GB, but the three benchmark scenes are the
first three members.  Streaming TAR mode lets us stop as soon as those scene
directories have been consumed, without mirroring or downloading the rest of
the WorldEngine release.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath


ARCHIVE_PREFIX = PurePosixPath("navtest/assets")


def scene_from_member(name: str) -> str | None:
    path = PurePosixPath(name)
    try:
        relative = path.relative_to(ARCHIVE_PREFIX)
    except ValueError:
        return None
    return relative.parts[0] if relative.parts else None


def destination_for(output: Path, scene: str, member_name: str) -> Path:
    path = PurePosixPath(member_name)
    relative = path.relative_to(ARCHIVE_PREFIX / scene)
    if not relative.parts:
        return output / scene
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise RuntimeError(f"unsafe archive member: {member_name}")
    return output / scene / Path(*relative.parts)


def complete(output: Path, scene: str) -> bool:
    root = output / scene
    return (
        (root / ".extract-complete").is_file()
        and (root / "background" / f"{scene}.ckpt").is_file()
        and (root / "video_scene_dict.pkl").is_file()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    args = parser.parse_args()

    requested = set(args.scenes)
    pending = {scene for scene in requested if not complete(args.output, scene)}
    if not pending:
        print("WorldEngine scenes already extracted")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        args.url,
        headers={"User-Agent": "PolySplat-benchmark-constructor/1.0"},
    )
    print(
        f"streaming official WorldEngine part001 for {len(pending)} scene(s); "
        "the transfer stops after the last requested scene"
    )
    seen: set[str] = set()
    with urllib.request.urlopen(request) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as bundle:
            for member in bundle:
                scene = scene_from_member(member.name)
                if scene in pending:
                    seen.add(scene)
                    destination = destination_for(args.output, scene, member.name)
                    if member.isdir():
                        destination.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        source = bundle.extractfile(member)
                        if source is None:
                            raise RuntimeError(
                                f"cannot read archive member: {member.name}"
                            )
                        partial = destination.with_name(destination.name + ".part")
                        with partial.open("wb") as handle:
                            shutil.copyfileobj(source, handle, 8 * 1024 * 1024)
                        os.chmod(partial, member.mode & 0o777)
                        partial.replace(destination)
                    else:
                        raise RuntimeError(
                            f"unsupported archive member type: {member.name}"
                        )
                elif seen == pending and scene is not None:
                    # The official archive groups every scene contiguously.  Once
                    # another scene starts, all requested members are complete.
                    break

    missing = sorted(
        scene
        for scene in pending
        if not (
            (args.output / scene / "background" / f"{scene}.ckpt").is_file()
            and (args.output / scene / "video_scene_dict.pkl").is_file()
        )
    )
    if missing:
        raise RuntimeError(
            "requested scene(s) were not complete in the pinned archive: "
            + ", ".join(missing)
        )
    for scene in pending:
        (args.output / scene / ".extract-complete").write_text(
            "complete\n", encoding="utf-8"
        )
    print(f"extracted {len(pending)} WorldEngine scene(s) to {args.output}")


if __name__ == "__main__":
    main()
