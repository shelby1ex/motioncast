"""Synthetic portable motion fixtures. No input movie, model or Blender required."""

import json
from fractions import Fraction
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bvh
import motion
import solve
from source import digest
from test_motion import performer


def fixture(job, ids=("A",), rate="30000/1001", n=31):
    job.mkdir()
    (job / "source.mp4").write_bytes(b"synthetic digest placeholder")
    source = digest(job / "source.mp4")
    take = dict(sha256=source, frames=n, rate=rate)
    (job / "take.json").write_text(json.dumps(take))
    pose, boxes = performer(n)
    np.savez(
        job / "pose.npz",
        pose=np.stack([pose] * len(ids), axis=1),
        boxes=np.stack([boxes] * len(ids), axis=1),
        ids=ids,
        source=source,
    )
    report = dict(
        source=source,
        frames=n,
        rate=rate,
        formation=True,
        tracks={},
        status="checked",
        warnings=[],
        regressions=[],
        private="/private/file",
        pose_hash=digest(job / "pose.npz"),
    )
    keys = solve.solve(pose, boxes, float(Fraction(rate)), False, spatial=True)
    # Asymmetric actor and a full turn with translation. Keep endpoints equal
    # in root space, so loop seams and handedness can be measured independently.
    spin = Rotation.from_euler("Y", np.linspace(0, 360, n), degrees=True)
    for name in ("arm1", "fore1", "hand1"):
        keys[name][:, 0] += 0.025
    for i, name in enumerate(ids):
        data = {}
        for k, v in keys.items():
            xyz = spin.apply(v[:, :3])
            xyz[:, 0] += (1 if i % 2 else -1) * np.linspace(-1, 1, n)
            xyz[:, 2] += i * 0.4
            q = (spin * Rotation.from_quat(v[:, 3:])).as_quat()
            data[k] = np.column_stack([xyz, q])
        file = job / (name + ".npz")
        np.savez(
            file,
            source=source,
            rate=rate,
            formation=True,
            pose_hash=digest(job / "pose.npz"),
            **data
        )
        report["tracks"][name] = dict(
            provenance=dict(pose="approved", rig="automatic", accepted=["settle"]),
            selected="approved",
            solve="automatic",
            rig_hash=digest(file),
            review={"11": [[0, 1], [n - 1, n - 1]]},
        )
    (job / "qa.json").write_text(json.dumps(report))


class Interchange(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = self.root / "job"
        self.arc = self.root / "archive"

    def make(self, ids=("A",)):
        fixture(self.job, ids)
        return motion.pack(self.job, self.arc)

    def test_four_source_free(self):
        ids = ["D", "Ada", "Z", "Bob"]
        m = self.make(ids)
        with np.load(self.job / "Ada.npz") as f:
            original = dict(f)
        shutil.rmtree(self.job)
        new, data = motion.read(self.arc, strict=True)
        self.assertEqual(m, new)
        self.assertEqual(ids, list(data))
        self.assertEqual(
            set(f.name for f in self.arc.iterdir()),
            {"manifest.json", *(name + ".npz" for name in ids)},
        )
        self.assertNotIn("/private", json.dumps(m))
        for key in original:
            np.testing.assert_array_equal(original[key], data["Ada"][key])

    def test_rejected_and_stale(self):
        fixture(self.job, ("A", "B"))
        file = self.job / "qa.json"
        report = json.loads(file.read_text())
        for status, warnings, strict in [
            ("rejected", [], False),
            ("review", ["inspect"], True),
        ]:
            file.write_text(json.dumps(dict(report, status=status, warnings=warnings)))
            with self.assertRaises(ValueError):
                motion.pack(self.job, self.arc, strict)
            self.assertFalse(self.arc.exists())
        motion.pack(self.job, self.arc)
        with self.assertRaises(ValueError):
            bvh.export(self.arc, self.root / "blocked", strict=True)
        shutil.copy(self.job / "A.npz", self.job / "B.npz")
        with self.assertRaises(ValueError):
            motion.pack(self.job, self.root / "mixed")

    def test_corrupt(self):
        m = self.make()
        file = self.arc / "manifest.json"
        for field, val in (
            ("parent", "a" * 64),
            ("rate", "12"),
            ("ids", ["B"]),
            ("schema", "future"),
            ("revision", "0" * 64),
        ):
            file.write_text(json.dumps(dict(m, **{field: val})))
            with self.assertRaises(ValueError):
                motion.read(self.arc)
        file.write_text(json.dumps(m))
        actor = self.arc / "A.npz"
        with np.load(actor) as arrays:
            saved = dict(arrays)
        for value in (
            saved["head"][:-1],
            saved["head"] * 0,
            saved["head"] * np.nan,
            np.array([object()]),
        ):
            np.savez(actor, **dict(saved, head=value))
            # Even after recomputing hashes semantic checks must fail.
            m["tracks"]["A"]["sha256"] = digest(actor)
            m.pop("revision")
            m["revision"] = motion.fingerprint(m)
            file.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                motion.read(self.arc)

    def test_edits(self):
        m = self.make()
        before = motion.read(self.arc)[1]["A"]
        a = self.root / "a"
        b = self.root / "b"
        mirrored = motion.edit(self.arc, a, [dict(op="mirror")])
        self.assertIn("12", mirrored["tracks"]["A"]["review"])
        self.assertEqual(m["revision"], mirrored["parent"])
        result = motion.edit(a, b, [dict(op="mirror"), dict(op="speed", factor=1)])
        self.assertIn("11", result["tracks"]["A"]["review"])
        after = motion.read(b)[1]["A"]
        for k in motion.BONES:
            np.testing.assert_array_equal(before[k], after[k])
        with self.assertRaises(FileExistsError):
            motion.edit(a, b, [])
        for op in [
            dict(op="speed", factor=0),
            dict(op="loop", count=0),
            dict(op="trim", start=-1, end=31),
            dict(op="trim", start=0, end=32),
        ]:
            with self.assertRaises(ValueError):
                motion.edit(a, self.root / "bad", [op])
        single = motion.edit(a, self.root / "one", [dict(op="trim", start=30, end=31)])
        self.assertEqual(single["tracks"]["A"]["review"], {"12": [[0, 0]]})

    def test_resampling_and_seam(self):
        self.make()
        out = self.root / "edited"
        m = motion.edit(
            self.arc, out, [dict(op="speed", factor=0.5), dict(op="loop", count=2)]
        )
        self.assertEqual(m["frames"], 121)
        track = motion.read(out)[1]["A"]
        root = track["pelvis"]
        np.testing.assert_allclose(np.diff(root[:, 0]), -2 / 60, atol=1e-6)
        self.assertTrue(((root[1:, 3:] * root[:-1, 3:]).sum(1) > 0.99).all())
        self.assertFalse(any("seam" in w for w in m["warnings"]))
        fast = motion.edit(
            out,
            self.root / "fast",
            [
                dict(op="trim", start=0, end=60),
                dict(op="speed", factor=2),
                dict(op="in_place"),
            ],
        )
        self.assertEqual(fast["frames"], 31)
        self.assertLess(
            abs(motion.read(self.root / "fast")[1]["A"]["velocity"][:, 0]).max(), 1e-8
        )

    def test_single_frame_export_and_stale_qa(self):
        self.make()
        file = self.job / "qa.json"
        file.write_text(
            json.dumps(dict(json.loads(file.read_text()), pose_hash="0" * 64))
        )
        with self.assertRaises(ValueError):
            motion.pack(self.job, self.root / "stale")
        one = self.root / "one"
        motion.edit(
            self.arc,
            one,
            [dict(op="trim", start=0, end=1), dict(op="speed", factor=0.1)],
        )
        _, tracks = motion.read(one)
        self.assertEqual(tracks["A"]["rate"].shape, ())
        np.testing.assert_array_equal(tracks["A"]["velocity"], [[0.0, 0.0, 0.0]])
        result = bvh.export(one, self.root / "single")
        self.assertEqual(result["frames"], 1)

    def test_loss_and_strict(self):
        fixture(self.job)
        actor = self.job / "A.npz"
        with np.load(actor) as data:
            keys = dict(data)
        keys["hand1"][2, 0] += 0.05
        np.savez(actor, **keys)
        file = self.job / "qa.json"
        report = json.loads(file.read_text())
        report["tracks"]["A"]["rig_hash"] = digest(actor)
        file.write_text(json.dumps(report))
        motion.pack(self.job, self.arc)
        with self.assertRaises(ValueError):
            bvh.export(self.arc, self.root / "blocked", strict=True)
        self.assertFalse((self.root / "blocked").exists())
        report = bvh.export(self.arc, self.root / "delivered")
        self.assertEqual(report["status"], "review")
        self.assertGreater(report["tracks"]["A"]["pivot_fit_max_mm"]["handL"], 49)

    def test_bvh(self):
        for rate in ("24", "30", "30000/1001"):
            root = self.root / rate.replace("/", "_")
            root.mkdir()
            fixture(root / "job", ("A", "B"), rate)
            motion.pack(root / "job", root / "arc")
            result = bvh.export(root / "arc", root / "exports")
            for name, sign in (("A", -1), ("B", 1)):
                report = result["tracks"][name]
                self.assertLess(report["round_trip"]["max_position_mm"], 1)
                self.assertLess(report["round_trip"]["max_angle_deg"], 0.5)
                self.assertLess(max(report["pivot_fit_max_mm"].values()), 1)
                text = (root / "exports" / (name + ".bvh")).read_text()
                self.assertNotIn("ear", text)
                self.assertIn("JOINT handL", text)
                period, *lines = text.split("Frame Time: ")[1].splitlines()
                self.assertLess(
                    abs(float(period) * float(Fraction(rate)) - 1) * 31, 0.1
                )
                samples = np.loadtxt(lines)
                self.assertEqual(samples.shape, (31, 54))
                np.testing.assert_allclose(
                    samples[:, 0], sign * np.linspace(-100, 100, 31), atol=1e-5
                )
                np.testing.assert_allclose(np.diff(samples[:, 3]), 12, atol=1e-5)
            bvh.export(root / "arc", root / "still", in_place=True, only=["B"])
            rows = np.loadtxt((root / "still/B.bvh").read_text().splitlines()[-31:])
            self.assertEqual(np.ptp(rows[:, 0]), 0)
