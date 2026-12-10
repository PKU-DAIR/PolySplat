from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1]


def load(name: str) -> dict:
    with (DATA_DIR / "manifests" / name).open(encoding="utf-8") as handle:
        return json.load(handle)


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.benchmark = load("benchmark-76-v1.json")
        cls.cameras = load("cameras-76-v1.json")
        cls.references = load("reference-artifacts-76-v1.json")

    def test_exact_target_set(self) -> None:
        targets = self.benchmark["targets"]
        self.assertEqual(len(targets), 76)
        self.assertEqual(len({(x["bucket"], x["id"]) for x in targets}), 76)
        self.assertEqual(len({x["output"] for x in targets}), 76)
        self.assertEqual(
            Counter(x["bucket"] for x in targets),
            Counter({
                "dl3dv": 2, "eyeful": 2, "flashgs_data": 13, "h3dgs": 4,
                "llff": 8, "mill19": 2, "nerfstudio": 12,
                "seathru-nerf": 4, "tanksandtemples": 21,
                "urbanscene3d": 1, "worldengine_navtest": 3, "zipnerf": 4,
            }),
        )

    def test_availability_boundary(self) -> None:
        profiles = self.benchmark["profiles"]
        actual = Counter(
            profiles[target["profile"]]["availability"]
            for target in self.benchmark["targets"]
        )
        self.assertEqual(
            actual,
            Counter({"automatic": 49, "manual_terms": 27}),
        )

    def test_all_targets_have_upstream_routes(self) -> None:
        profiles = self.benchmark["profiles"]
        self.assertNotIn(
            "unavailable",
            {
                profiles[target["profile"]]["availability"]
                for target in self.benchmark["targets"]
            },
        )
        worldengine = profiles["worldengine"]
        self.assertEqual(
            worldengine["archive_sha256"],
            "047e5b5305cb7b146b837c94f3bcb163"
            "173bf576ba6e9f325888e563ff8d61a5",
        )
        self.assertIn(
            "97ea601ead247616edb8dc149e2c444c09127a7d",
            worldengine["archive"],
        )
        self.assertEqual(len(worldengine["asset_sha256"]), 3)
        for hashes in worldengine["asset_sha256"].values():
            self.assertEqual(set(hashes), {"checkpoint", "video_scene_dict"})
            self.assertTrue(all(len(value) == 64 for value in hashes.values()))

    def test_camera_subset(self) -> None:
        targets = self.cameras["targets"]
        self.assertEqual(len(targets), 76)
        self.assertEqual(sum(x["selection_count"] for x in targets), 1518)
        self.assertEqual(
            Counter(x["selection_count"] for x in targets),
            Counter({20: 75, 18: 1}),
        )
        panama = next(x for x in targets if x["id"] == "panama_30k")
        self.assertEqual(panama["selection_count"], 18)
        for target in targets:
            self.assertEqual(target["selection_count"], len(target["selection"]))
            self.assertEqual(
                len({camera["index"] for camera in target["selection"]}),
                target["selection_count"],
            )

    def test_manifests_have_identical_keys(self) -> None:
        def keys(payload: dict) -> set[tuple[str, str]]:
            return {(x["bucket"], x["id"]) for x in payload["targets"]}

        expected = keys(self.benchmark)
        self.assertEqual(keys(self.cameras), expected)
        self.assertEqual(keys(self.references), expected)

    def test_reference_fingerprints(self) -> None:
        for target in self.references["targets"]:
            self.assertEqual(len(target["point_cloud"]["sha256"]), 64)
            self.assertEqual(len(target["cameras"]["sha256"]), 64)
            self.assertGreater(target["point_cloud"]["vertices"], 0)
            self.assertGreater(target["camera_count"], 0)


if __name__ == "__main__":
    unittest.main()
