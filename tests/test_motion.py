"""Synthetic regressions. No footage, external models, or network access required."""

import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import capture
import constraints
import detect
import quality
import run
import solve
import stage


def performer(n=121, turn=False):
    # Pose coordinates in pixels, depth in metres.
    angles = np.linspace(0, 2 * np.pi, n) if turn else np.zeros(n)
    rot = Rotation.from_euler("y", angles[:, None])
    b = np.tile([360.0, 360.0, 500.0], (n, 1))
    p = np.zeros((n, 33, 4), dtype="f")
    p[:, :, 3] = 0.94

    def set_joint(k, x, y, z):
        a = rot.apply([x, y, z])
        p[:, k, :2] = b[:, :2] + a[:, :2] * [300, -300]
        p[:, k, 2] = a[:, 2]

    set_joint(0, 0, 0.68, 0.09)
    for k, s in enumerate((1, -1)):
        for index, x, y, z in [
            (7, 0.08, 0.69, 0),
            (11, 0.19, 0.46, 0),
            (13, 0.28, 0.22, 0.06),
            (15, 0.32, 0.01, 0.14),
            (17, 0.32, -0.04, 0.16),
            (19, 0.32, -0.05, 0.16),
            (23, 0.105, 0, 0),
            (25, 0.13, -0.36, 0.025),
            (27, 0.14, -0.71, 0),
            (29, 0.14, -0.79, -0.02),
            (31, 0.14, -0.79, 0.116),
        ]:
            set_joint(index + k, x * s, y, z)
    set_joint(2, 0.035, 0.71, 0.075)
    set_joint(5, -0.035, 0.71, 0.075)
    return p, b


def candidate(x, h=430, score=0.94):
    return [x, 280.0, h, score, x, 150.0]


class CastTests(unittest.TestCase):
    def test_crossing_survives_occlusion_and_order_shuffle(self):
        rows = {}
        for i in range(26):
            pair = [candidate(140 + i * 14, 500), candidate(490 - i * 14, 402)]
            if 10 <= i <= 15:
                pair.pop(1)
            if i % 2:
                pair.reverse()
            if i in (1, 20):
                pair.append(candidate(650))
            rows[3 * i] = pair
        anchors, r = detect.track(rows, 30)
        self.assertEqual(2, r["count"])
        self.assertGreater(anchors["A"][-1][1], anchors["B"][-1][1])
        self.assertTrue(r["tracks"]["B"]["missed_intervals"])

    def test_empty_or_overcrowded_fails(self):
        for row in ([], [candidate(100 * i) for i in range(5)]):
            with self.assertRaises(ValueError):
                detect.track({0: row, 3: row}, 30)

    def test_duplicate_suppression(self):
        self.assertEqual(
            len(detect.select([candidate(125), candidate(134), candidate(310)])), 2
        )

    def test_shared_stage_keeps_depth_at_crossing(self):
        p, b = performer()
        pose = np.stack((p, p), axis=1)
        boxes = np.stack((b, b), axis=1)
        pose[:, :, :, 0] += (
            np.linspace(-130, 130, len(p))[:, None, None]
            * np.array([1, -1])[None, :, None]
        )
        boxes[:, 0, 2] *= 1.11
        path = stage.paths(pose, boxes, 30)
        self.assertLess(path[0, 0, 0], path[0, 1, 0])
        self.assertGreater(path[-1, 0, 0], path[-1, 1, 0])
        self.assertGreater(path[60, 0, 1] - path[60, 1, 1], 0.57)


class SpatialTests(unittest.TestCase):
    def test_full_turn_reaches_back_and_returns(self):
        p, b = performer(turn=True)
        keys = solve.solve(p, b, 30, False, spatial=True)
        constraints.validate(keys, len(p))
        r = Rotation.from_quat(keys["pelvis"][:, 3:]).as_matrix()
        yaw = np.unwrap(np.arctan2(r[:, 0, 2], r[:, 2, 2]))
        self.assertGreater(np.ptp(yaw), np.pi * 1.89)
        self.assertLess(r[len(p) // 2, 2, 2], -0.95)
        self.assertLess(np.max(abs(np.diff(yaw))), 0.15)
        for k in ("head", "boot1", "boot-1", "chest"):
            self.assertLess(
                Rotation.from_quat(keys[k][60, 3:]).as_matrix()[2, 2], -0.85
            )

    def test_jump_requires_both_feet_and_preserves_timing(self):
        p, b = performer()
        raised = 60 * np.maximum(0, 1 - ((np.arange(len(p)) - 60) / 8) ** 2)
        q = p.copy()
        q[:, 27, 1] -= raised
        q[:, 31, 1] -= raised
        self.assertLess(stage.airborne(q, b[:, 2], 30).max(), 0.001)
        p[:, :, 1] -= raised[:, None]
        z = stage.airborne(p, b[:, 2], 30)
        self.assertGreater(z.max(), 0.14)
        self.assertEqual(60, z.argmax())
        keys = solve.solve(p, b, 30, False, spatial=True)
        for bone in ("pelvis", "boot1", "boot-1"):
            self.assertGreater(keys[bone][60, 1] - keys[bone][10, 1], 0.13)
            self.assertAlmostEqual(keys[bone][10, 1], keys[bone][-10, 1], places=3)

    def test_contact_lock_and_fixed_link_lengths(self):
        p, b = performer()
        p[:, 27, 0] += 3 * np.sin(np.arange(len(p)) * 0.18)
        keys = solve.solve(p, b, 30, False, spatial=True)
        for bone in keys.values():
            bone[:, 0] += 0.01 * np.sin(np.arange(len(p)) * 0.2)
        before = constraints.measure(keys, p, b[:, 2], 30)
        constraints.settle(keys, p, b[:, 2], 30)
        after = constraints.measure(keys, p, b[:, 2], 30)
        self.assertLess(after["contact_mm"], before["contact_mm"])
        self.assertLess(after["length_range_mm"], 0.002)

    def test_twist_does_not_move_endpoints(self):
        p, b = performer(40)
        keys = solve.solve(p, b, 30, False)
        q = keys["fore1"][:, 3:]
        q[16] = (Rotation.from_quat(q[16]) * Rotation.from_euler("y", np.pi)).as_quat()
        self.assertGreater(constraints.angles(keys).max(), 160)
        wrist = keys["hand1"][:, :3].copy()
        constraints.untwist(keys, p, b[:, 2], 30)
        self.assertLess(constraints.angles(keys).max(), 15)
        np.testing.assert_array_equal(wrist, keys["hand1"][:, :3])

    def test_capsule_check_and_quaternion_sign(self):
        p, b = performer(12)
        keys = solve.solve(p, b, 30, False)
        self.assertTrue(
            np.all(constraints.clearance(keys, keys["head"][:, :3])[0] > 0.9)
        )
        q = keys["head"][:, 3:].copy()
        q[5:] *= -1
        self.assertTrue(np.allclose(constraints.consistent(q), keys["head"][:, 3:]))


class GuardTests(unittest.TestCase):
    def test_spike_repair_and_manual_lock(self):
        p, b = performer(36)
        p[15, 15, 0] += 125
        p[26, 15, 0] += 150
        p[26, 15, 3] = 1
        improved, log, _ = quality.repair(p, b, 30)
        self.assertTrue(any(x["accepted"] for x in log))
        self.assertLess(abs(improved[15, 15, 0] - p[14, 15, 0]), 1)
        self.assertEqual(improved[26, 15, 0], p[26, 15, 0])
        self.assertEqual(improved[15, 15, 3], 0)

    def test_independent_scores_and_rejection(self):
        p, b = performer(20)
        labels = [[i, k, *p[i, k, :2]] for i in (1, 5, 12, 19) for k in (0, 15, 16, 27)]
        good = quality.evaluate(p, labels, b[:, 2])
        p[:, 27, 0] += 45
        bad = quality.evaluate(p, labels, b[:, 2])
        self.assertEqual(0.75, bad["pck05"])
        self.assertFalse(quality.wins(bad, good))
        self.assertTrue(quality.wins(good, bad))
        self.assertFalse(quality.wins(None, None))

    def test_source_and_reference_guard(self):
        p, b = performer(36)
        with tempfile.TemporaryDirectory() as d:
            j = Path(d)
            base = j / "approved"
            base.mkdir()
            m = dict(rate="30", frames=len(p), sha256="src", width=720, height=720)
            for job, offset in [(j, 20), (base, 0)]:
                data = p.copy()
                data[:, 15, 0] += offset
                np.savez(
                    job / "pose.npz",
                    pose=data[:, None],
                    boxes=b[:, None],
                    ids=["A"],
                    source="src",
                )
            selected, _, _, report = quality.select_poses(j, m, base)
            np.testing.assert_array_equal(p, selected[:, 0])
            self.assertEqual("approved", report["A"]["selected"])
            with self.assertRaises(ValueError):
                quality.read_pose(j, dict(m, sha256="other"))
            pts = j / "check.json"
            pts.write_text(
                json.dumps(dict(source="src", points=[[1, "A", 15, 400, 300]] * 2))
            )
            with self.assertRaises(ValueError):
                quality.checks(pts, m, ["A"])

    def test_strict_review_stops_export(self):
        with self.assertRaises(SystemExit):
            run.export(
                SimpleNamespace(strict=True, job=None), {"warnings": ["unresolved"]}
            )

    def test_deterioration_is_not_averaged_away(self):
        metric = dict(
            direction_deg=4,
            contact_mm=2,
            peak_deg=25,
            flip_frames=0,
            body_frames=1,
            floor_mm=0,
            length_range_mm=0.001,
        )
        for key in metric:
            new = dict(metric, contact_mm=0.01)
            new[key] = metric[key] + 1
            self.assertFalse(constraints.no_regression(new, metric))

    def test_baseline_regression_blocks_even_a_draft(self):
        with self.assertRaises(SystemExit):
            run.export(SimpleNamespace(job=None, strict=False), {"regressions": ["A"]})

    def test_crossing_collapse_is_visible_to_review(self):
        p, b = performer(24)
        with tempfile.TemporaryDirectory() as d:
            j = Path(d)
            np.savez(
                j / "pose.npz",
                pose=np.stack([p, p], axis=1),
                boxes=np.stack([b, b], axis=1),
                ids=["A", "B"],
                source="src",
            )
            report = quality.motion(
                j, {"frames": 24, "sha256": "src", "rate": "30"}, True
            )
            self.assertEqual(report["status"], "review")
            self.assertEqual(report["overlap"]["A/B"], [[0, 23]])

    def test_retry_respects_hidden_frames(self):
        p, b = performer(24)
        p[5:9, :, 3] = 0
        with tempfile.TemporaryDirectory() as d:
            j = Path(d)
            edits = j / "edits.json"
            edits.write_text(json.dumps({"hide": [["A", 5, 8]]}))
            out, meta = quality.revisit(
                j,
                {"width": 720, "height": 720},
                p[:, None],
                b[:, None],
                ["A"],
                30,
                None,
                edits,
            )
            np.testing.assert_array_equal(out[:, 0], p)
            self.assertEqual(meta["A"]["requested_frames"], 0)

    def test_physical_repair_retains_verified_bones(self):
        p, b = performer(30)
        keys = solve.solve(p, b, 30, False, True)
        keys["hand1"][12:15, :3] = keys["head"][12:15, :3]
        before = constraints.measure(keys, p, b[:, 2], 30)
        self.assertGreaterEqual(before["body_frames"], 3)
        after, report = constraints.correct(keys, p, b[:, 2], 30)
        self.assertTrue(constraints.no_regression(report["after"], before))
        constraints.validate(after, len(p))

    def test_wrong_pose_binding_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            j = Path(d)
            np.savez(j / "pose.npz", source="same")
            np.savez(j / "A.npz", source="same", rate="30", pose_hash="stale")
            with self.assertRaises(ValueError):
                quality.approved_rig(j, "A", dict(sha256="same", rate="30", frames=40))

    def test_intervals_include_both_boundaries(self):
        self.assertEqual(capture.spans(np.array([1, 1, 0, 0, 1])), [[0, 1], [4, 4]])


if __name__ == "__main__":
    unittest.main()
