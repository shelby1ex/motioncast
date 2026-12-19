"""Regression tests for private edit decisions and delivery evidence."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import quality
from source import load, digest
from test_interchange import fixture


class EditTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = self.root / "job"
        self.base = self.root / "approved"
        for path in (self.job, self.base):
            fixture(path, n=100)
        self.m = load(self.job)
        self.edits = self.root / "edits.json"
        with np.load(self.job / "pose.npz") as f:
            self.data = dict(f)
        wrist = self.data["pose"][90, 0, 15]
        wrist[0] += 10
        wrist[3] = 1
        self.edits.write_text(json.dumps({"set": [["A", 90, 15, *wrist[:3].tolist()]]}))
        np.savez(self.job / "pose.npz", **self.data)

    def test_wrist_conflict(self):
        before = digest(self.base / "pose.npz")
        for refine in (False, True):
            np.savez(self.job / "pose.npz", **self.data)
            p, _, _, tracks = quality.select_poses(
                self.job, self.m, self.base, edits=self.edits, refine=refine
            )
            self.assertEqual(tracks["A"]["conflicts"][0]["frame"], 90)
            self.assertEqual(tracks["A"]["conflicts"][0]["joint"], 15)
            self.assertEqual(tracks["A"]["selected"], "approved")
            self.assertEqual(digest(self.base / "pose.npz"), before)
            with np.load(self.job / "candidate.npz") as f:
                np.testing.assert_array_equal(f["pose"], self.data["pose"])

    def test_conflict_reaches_review_and_archive(self):
        import motion, viewer

        r = quality.motion(
            self.job, self.m, True, self.base, edits=self.edits, agent=True
        )
        self.assertIn("A has unresolved edit conflicts", r["warnings"])
        (self.job / "qa.json").write_text(json.dumps(r))
        self.assertIn(
            [90, 90, "edit conflict", 15],
            viewer.timeline(self.job, self.m, ["A"])["A"]["events"],
        )
        archive = self.root / "archive"
        motion.pack(self.job, archive)
        m, _ = motion.read(archive)
        self.assertEqual(m["tracks"]["A"]["review"]["conflict"], [[90, 90]])
        with self.assertRaises(ValueError):
            motion.read(archive, strict=True)

    def test_controls_keep_untouched_data(self):
        import edits

        self.data["pose"][40, 0, 15, 3] = 1
        original = self.data["pose"].copy()
        manual = {"hide": [["A", 1, 7]], "set": [["A", 2, 15, 90, 50, 0]]}
        data, mask = edits.apply(original, ["A"], manual)
        self.assertFalse(mask[40, 0, 15])
        self.assertTrue(mask[7, 0, 15])
        self.assertEqual(data[2, 0, 15, 3], 1)
        np.testing.assert_array_equal(data[8:], original[8:])
        with self.assertRaises(ValueError):
            edits.apply(original, ["A"], dict(set=manual["set"] * 2))
        out = self.root / "edited.npz"
        self.edits.write_text(json.dumps(manual))
        edits.direct(self.job / "pose.npz", self.edits, out)
        with self.assertRaises(FileExistsError):
            edits.direct(self.job / "pose.npz", self.edits, out)

    def test_declined_proposals_leave_whole_solution_unchanged(self):
        from constraints import BONES

        original = quality.motion(self.job, self.m, True, agent=True, edits=self.edits)
        with np.load(self.job / "A.npz") as f:
            expected = {k: f[k] for k in BONES}
        r = quality.motion(
            self.job,
            self.m,
            True,
            agent=True,
            edits=self.edits,
            refine=True,
            smoothing=True,
        )
        self.assertTrue(r["tracks"]["A"]["pose_choice"]["changed"])
        np.testing.assert_array_equal(
            np.load(self.job / "pose.npz")["pose"], self.data["pose"]
        )
        with np.load(self.job / "A.npz") as f:
            for k in BONES:
                np.testing.assert_array_equal(f[k], expected[k])
        self.assertEqual(
            r["tracks"]["A"]["rig_choice"]["input"],
            original["tracks"]["A"]["rig_choice"]["selected"],
        )

    def test_accept_only_one_interval_and_reject_stale_choices(self):
        detail = quality.select_poses(
            self.job, self.m, edits=self.edits, agent=True, smoothing=True
        )[3]["A"]
        decision = self.root / "choices.json"
        rows = [
            dict(
                stage="pose",
                id="A",
                frames=[a, b],
                proposal=detail["pose_choice"]["proposal"],
                reviewer="test",
                reason="Inspect the accent",
                decision=action,
            )
            for a, b, action in [
                (86, 89, "accept"),
                (90, 90, "protect"),
                (91, 95, "decline"),
            ]
        ]

        def select():
            decision.write_text(json.dumps(dict(source=self.m["sha256"], choices=rows)))
            return quality.select_poses(
                self.job,
                self.m,
                edits=self.edits,
                agent=True,
                smoothing=True,
                decisions=decision,
            )[0]

        p = select()
        before = self.data["pose"]
        np.testing.assert_array_equal(p[:86], before[:86])
        np.testing.assert_array_equal(p[90:], before[90:])
        self.assertFalse(np.array_equal(p[86:90], before[86:90]))
        with self.assertRaisesRegex(ValueError, "Stale"):
            select()
        np.savez(self.job / "pose.npz", **self.data)
        rows[0]["frames"] = [86, 90]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            select()

    def test_supplied_rig_and_archive_retain_all_channels(self):
        import motion
        from constraints import BONES

        with np.load(self.base / "A.npz") as f:
            parts = {k: f[k] for k in BONES}
        rig = self.root / "rig.npz"
        np.savez(
            rig,
            **parts,
            id="A",
            formation=True,
            rate=self.m["rate"],
            source=self.m["sha256"]
        )
        r = quality.motion(self.job, self.m, True, agent=True, rig_inputs={"A": rig})
        self.assertEqual("supplied", r["tracks"]["A"]["solve"])
        self.assertIn("A supplied rig lacks matching 2D pose evidence", r["warnings"])
        (self.job / "qa.json").write_text(json.dumps(r))
        motion.pack(self.job, self.root / "portable")
        m, tracks = motion.read(self.root / "portable")
        self.assertEqual(m["tracks"]["A"]["provenance"]["rig"], "supplied")
        for k, v in parts.items():
            np.testing.assert_array_equal(tracks["A"][k], v)
        with self.assertRaisesRegex(ValueError, "Wrong source"):
            quality.motion(self.job, self.m, False, agent=True, rig_inputs={"A": rig})

    def test_fork_inherits_edits_without_inference(self):
        from unittest.mock import patch
        import run

        src = self.job / "source.mp4"
        self.m.update(width=720, height=720, input_sha256=digest(src))
        (self.job / "take.json").write_text(json.dumps(self.m))
        (self.job / "anchors.auto.json").write_text(
            json.dumps({"A": [[0, 360, 360, 500]]})
        )
        np.savez(
            self.job / "raw.npz",
            raw=self.data["pose"],
            boxes=self.data["boxes"],
            ids=["A"],
            source=self.m["sha256"],
        )
        before = digest(self.job / "pose.npz")

        def resume(parent, *extra):
            with patch.object(
                sys,
                "argv",
                [
                    "run",
                    str(src),
                    str(parent),
                    "--format",
                    "qa",
                    "--resume",
                    "--agent",
                    *map(str, extra),
                ],
            ):
                return run.process(run.options())

        with self.assertRaisesRegex(ValueError, "fork"):
            resume(self.job)
        fork = self.root / "v2"
        r = resume(self.job, "--fork", fork, "--edits", self.edits)
        new = self.root / "v3"
        again = resume(fork, "--fork", new)
        self.assertEqual(r["capture"]["edit_hash"], again["capture"]["edit_hash"])
        self.assertEqual(again["parent_qa_hash"], digest(fork / "qa.json"))
        self.assertEqual(before, digest(self.job / "pose.npz"))
        np.testing.assert_array_equal(
            np.load(new / "pose.npz")["pose"][90], self.data["pose"][90]
        )
        (fork / "intent.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "original"):
            resume(fork, "--fork", self.root / "v4")


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        import delivery

        self.api = delivery
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name) / "source"
        fixture(self.job)
        self.out = Path(tmp.name) / "output"
        self.out.mkdir()
        self.file = self.out / "motion.html"
        self.file.write_text("<html>review fixture</html>")
        self.report = json.loads((self.job / "qa.json").read_text())
        self.targets = {"actor.A": "a" * 64, "map.A": "b" * 64}

    def verdict(self, d=None):
        return self.api.inspect(
            self.out,
            self.job,
            self.targets,
            d,
            "reviewer",
            "Visible contact",
            "Frames 0, 10, 30",
        )

    def record(self):
        self.api.record(
            self.out, self.job, self.report, {"format": "html"}, self.targets
        )

    def test_legacy_pending_and_warning_blocks(self):
        self.assertEqual("pending", self.verdict())
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.verdict("approve")
        self.report["delivery_warnings"] = ["inspect mesh"]
        self.record()
        with self.assertRaisesRegex(ValueError, "Resolve"):
            self.verdict("approve")
        self.assertEqual("rejected", self.verdict("reject"))
        self.assertEqual("rejected", self.verdict())

    def test_approval_binds_files_settings_and_inputs(self):
        self.record()
        self.assertEqual("pending", self.verdict())
        self.assertEqual("approved", self.verdict("approve"))
        self.assertEqual("approved", self.verdict())
        with self.assertRaises(FileExistsError):
            self.verdict("reject")
        for file in [
            self.file,
            self.job / "pose.npz",
            self.job / "A.npz",
            self.job / "take.json",
            self.job / "source.mp4",
            self.out / "inspection.json",
        ]:
            content = file.read_bytes()
            file.write_bytes(content + b" ")
            with self.assertRaises(ValueError):
                self.verdict()
            file.write_bytes(content)
        for k, v in self.targets.items():
            self.targets[k] = "c" * 64
            with self.assertRaises(ValueError):
                self.verdict()
            self.targets[k] = v
        self.assertEqual("approved", self.verdict())

    def test_rejected_cannot_issue_receipt(self):
        self.report["status"] = "rejected"
        with self.assertRaises(ValueError):
            self.record()


class IntervalChecks(unittest.TestCase):
    def test_cross_stage_and_mixed_track_choices(self):
        import choices

        orig = {"arm": np.zeros((16, 7)), "foot": np.ones((16, 7))}
        trial = {k: x + 0.5 for k, x in orig.items()}
        _, detail = choices.choose([], "A", "rig", orig, trial)
        rows = [
            dict(
                id="A",
                stage="rig",
                decision=kind,
                frames=span,
                proposal=detail["proposal"],
            )
            for kind, span in [
                ("accept", [0, 3]),
                ("protect", [4, 8]),
                ("decline", [9, 15]),
            ]
        ]
        for actor, stage in [("A", "pose"), ("B", "rig"), ("A", "rig")]:
            got, _ = choices.choose(rows, actor, stage, orig, trial)
            for k, x in orig.items():
                np.testing.assert_array_equal(got[k][4:], x[4:])
                expected = trial if (actor, stage) == ("A", "rig") else orig
                np.testing.assert_array_equal(got[k][:4], expected[k][:4])

    def test_known_regression_prevents_technical_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp) / "job"
            fixture(d, n=30)
            m = dict(load(d), width=720, height=720)
            with np.load(d / "pose.npz") as f:
                data = dict(f)
            data["pose"][14, 0, 15, 0] += 12
            np.savez(d / "pose.npz", **data)
            points = [
                [i, "A", k, *data["pose"][i, 0, k, :2].tolist()]
                for i in (13, 14, 15)
                for k in (0, 11, 15, 16)
            ]
            (d / "points.json").write_text(
                json.dumps(dict(source=m["sha256"], points=points))
            )
            info = quality.select_poses(d, m, agent=True, smoothing=True)[3]
            choices = [
                dict(
                    id="A",
                    frames=[10, 18],
                    decision="accept",
                    stage="pose",
                    proposal=info["A"]["pose_choice"]["proposal"],
                    reason="Measure accent",
                    reviewer="test",
                )
            ]
            (d / "actions.json").write_text(
                json.dumps(dict(source=m["sha256"], choices=choices))
            )
            report = quality.motion(
                d,
                m,
                False,
                labels=d / "points.json",
                agent=True,
                decisions=d / "actions.json",
                smoothing=True,
            )
            self.assertIn(
                "A interval selection failed independent landmark checks",
                report["warnings"],
            )
            self.assertEqual(report["status"], "review")
