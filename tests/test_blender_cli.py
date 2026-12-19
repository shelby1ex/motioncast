"""Optional CLI integration. Set MOV2RIG_TEST_BLENDER=1 with Blender on PATH."""

import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from test_interchange import fixture, motion

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "assets/guide.example.json"


def actor(path, broken=False):
    """One small octahedron per guide link. OBJ coordinates use Y up."""
    guide = json.loads(GUIDE.read_text())
    lines = []
    for i, (name, (_, head, tail)) in enumerate(guide.items()):
        center = (np.array(head) + tail) * 0.5
        if broken and name == "boot1":
            center[2] -= 0.18
        lines.append("o segment_" + name)
        lines.append("s 1")
        for axis in np.eye(3):
            for sign in (1, -1):
                x, y, z = center + axis * sign * 0.022
                lines.append(f"v {x} {z} {-y}")
        for xyz in itertools.product((0, 1), repeat=3):
            a, b, c = [6 * i + 1 + 2 * j + s for j, s in enumerate(xyz)]
            if sum(xyz) % 2:
                b, c = c, b
            lines.append(f"f {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n")


@unittest.skipUnless(
    os.environ.get("MOV2RIG_TEST_BLENDER") == "1" and shutil.which("blender"),
    "Set MOV2RIG_TEST_BLENDER=1 with Blender installed",
)
class BlenderCLI(unittest.TestCase):
    def replay(self, path, fmt, rejected=False):
        out = path / fmt
        cmd = [
            sys.executable,
            str(ROOT / "scripts/replay.py"),
            str(path / "archive"),
            str(out),
            "--actor",
            "A=" + str(path / "actor.obj"),
            "--bind",
            "A=" + str(GUIDE),
            "--format",
            fmt,
            "--mesh-qa",
            "--strict",
        ]
        result = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, timeout=120
        )
        if rejected:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((out / ("A." + fmt)).exists())
        else:
            self.assertEqual(
                result.returncode, 0, result.stdout[-2500:] + result.stderr
            )
            self.assertTrue((out / ("A." + fmt)).is_file())
        report = json.loads((out / ("A." + fmt + ".qa.json")).read_text())
        return report

    def test_source_free_delivery(self):
        for rate in ("24", "30", "30000/1001"):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)
                actor(path / "actor.obj")
                fixture(path / "job", rate=rate, n=13)
                motion.pack(path / "job", path / "archive")
                shutil.rmtree(path / "job")
                report = self.replay(path, "fbx")
                check = report["round_trip"]
                self.assertEqual(check["frames"], 13)
                self.assertLess(check["timing_frames"], 0.1)
                self.assertLessEqual(check["max_position_mm"], 1)
                self.assertLessEqual(check["max_angle_deg"], 0.5)
                self.assertEqual(check["mesh"], "untested")
                report = self.replay(path, "glb")
                from fractions import Fraction
                import struct

                data = (path / "glb" / "A.glb").read_bytes()
                meta = json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])
                samplers = meta["animations"][0]["samplers"]
                end = max(meta["accessors"][s["input"]]["max"][0] for s in samplers)
                self.assertAlmostEqual(end * float(Fraction(rate)), 12, places=4)
                for stage in ("baked", "reopened"):
                    mesh = report[stage]
                    self.assertEqual(mesh["frames"], list(range(13)))
                    self.assertEqual(len(mesh["meshes"]), 17)
                    self.assertEqual(
                        mesh["status"],
                        "checked",
                        {
                            k: v["alerts"]
                            for k, v in mesh["meshes"].items()
                            if v["alerts"]
                        },
                    )

    def test_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            actor(path / "actor.obj", broken=True)
            fixture(path / "job", rate="30", n=13)
            motion.pack(path / "job", path / "archive")
            report = self.replay(path, "glb", rejected=True)
            for stage in ("baked", "reopened"):
                mesh = report[stage]
                self.assertEqual(mesh["status"], "review")
                boot = mesh["meshes"]["segment_boot1"]
                self.assertGreater(boot["floor_mm"], 8.0)
                self.assertIn([0, "floor"], boot["alerts"])
