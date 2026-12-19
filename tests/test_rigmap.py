"""Original neutral fixture. No Blender dependency."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rigmap import resolve


def rows(names=None):
    names = names or {}
    guide = json.loads((ROOT / "assets/guide.example.json").read_text())
    return [
        dict(name=names.get(k, k), parent=names.get(p, p), head=h, tail=t)
        for k, (p, h, t) in guide.items()
    ]


class Mapping(unittest.TestCase):
    def test_alias_profiles(self):
        for name in (
            "mixamorig:LeftArm",
            "leftUpperArm",
            "upperarm_l",
            "J_Bip_L_UpperArm",
        ):
            data = rows({"arm1": name, "pelvis": "mixamorig:Hips", "shin-1": "calf_r"})
            report = resolve(data)
            self.assertEqual(report["mapping"]["arm1"], name)
            self.assertEqual(resolve(data, report)["mapping"], report["mapping"])
            data[0]["tail"][2] += 0.1
            with self.assertRaisesRegex(ValueError, "Stale"):
                resolve(data, report)

    def test_ambiguous(self):
        data = rows({"arm1": "LeftArm"})
        data.append(dict(data[5], name="Other:LeftArm"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            resolve(data)
        self.assertEqual(
            resolve(data, {"arm1": "LeftArm"})["mapping"]["arm1"], "LeftArm"
        )

    def test_invalid(self):
        for change in [
            dict(head=[-0.1, 0, 1.31]),
            dict(parent="arm-1"),
            dict(parent="fore1"),
            dict(constrained=True),
            dict(parent="ghost"),
        ]:
            data = rows()
            data[5].update(change)
            with self.assertRaises(ValueError):
                resolve(data)
