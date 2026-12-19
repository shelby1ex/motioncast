"""Original synthetic fixtures for the optional refinement and review paths."""

from pathlib import Path
import json
import tempfile
from types import SimpleNamespace
import unittest
import cv2
import numpy as np

from test_motion import candidate, performer, constraints, detect, quality, solve
import viewer
import review
import source


class Identity(unittest.TestCase):
    def test_two_pairs_and_spectator(self):
        rows = {}
        for f in range(31):
            items = [
                candidate(base + x, 400)
                for base in (0, 700)
                for x in (130 + 14 * f, 550 - 14 * f)
            ]
            if f in (6, 20):
                items.append(candidate(1550, 380, 0.8))
            if f == 14:
                items.pop(1)
            rows[f] = items[::-1] if f % 2 else items
        tracks, report = detect.track(rows, 30, 4, {})
        self.assertEqual(sorted(tracks, key=lambda n: tracks[n][-1][1]), list("BADC"))
        self.assertTrue(any(report["disputed"].values()))
        for name in tracks:
            direction = 1 if name in "AC" else -1
            self.assertTrue(
                np.all(np.diff(np.array(tracks[name])[:, 1]) * direction >= -0.01)
            )

    def test_reacquires_after_prolonged_occlusion(self):
        rows = {
            f: [candidate(120 + 6 * f, 400)]
            + ([] if 12 <= f < 31 else [candidate(980 - 3 * f, 360)])
            for f in range(80)
        }
        anchors, report = detect.track(rows, 30, 2, {})
        self.assertTrue(report["coarse_fallback"]["B"])
        self.assertLess(report["disputed"]["B"][-1][1], 40)
        for who, x in (("A", 594), ("B", 743)):
            self.assertAlmostEqual(anchors[who][-1][1], x, delta=18)

    def test_ambiguity_and_appearance(self):
        _, uncertain, gap = detect.assign(
            np.array([[0.1, 0.1, 0.3, 0.3], [0.1, 0.1, 0.3, 0.3]]), 2
        )
        self.assertEqual(uncertain, {0, 1})
        self.assertAlmostEqual(gap, 0)
        row = candidate(100, 100)
        row[1] = 100
        colors = [
            detect.descriptor(np.full((200, 200, 3), c, np.uint8), row)
            for c in ([0, 0, 230], [230, 0, 0])
        ]
        penalty = detect.appearance(colors, colors[::-1])
        self.assertGreater(penalty[0, 0], penalty[0, 1])
        self.assertFalse(detect.appearance(colors[:1] * 2, colors).any())


class BoundedReview(unittest.TestCase):
    def test_repeated_harmful_and_improving_trials(self):
        original, boxes = performer(30)
        bad = original.copy()
        bad[12, 15, 0] += 16
        bad[12, 15, 3] = 0
        harmful = bad.copy()
        harmful[12, 15, 0] += 150
        for trial, accepted in ((original, True), (bad, False), (harmful, False)):
            selected, log, _ = quality.bounded(bad, boxes, 30, trial)
            self.assertLessEqual(len(log), 2)
            self.assertEqual(log[0]["accepted"], accepted)
            if trial is bad:
                self.assertEqual(log[0]["reason"], "repeated proposal")
            np.testing.assert_array_equal(selected, original if accepted else bad)
        bad[12, 15, 3] = 1.0
        bad[12, 15, 0] += 100
        selected, _, _ = quality.bounded(bad, boxes, 30, original)
        np.testing.assert_array_equal(selected[12, 15], bad[12, 15])

    def test_two_round_limit_and_determinism(self):
        p, b = performer(30)
        p[11:14, 15, 3] = 0
        p[12, 15, 0] += 15
        alt = p.copy()
        alt[12, 15, 0] -= 8
        out, log, _ = quality.bounded(p, b, 30, alt)
        self.assertEqual([e["pass_number"] for e in log], [1, 2])
        repeat, again, _ = quality.bounded(p, b, 30, alt)
        self.assertEqual(again, log)
        np.testing.assert_array_equal(out, repeat)

    def test_supported_short_gap(self):
        pose, boxes = performer(30)
        pose[11:14, 15, 3] = 0
        pose[12, 15, 0] += 10
        selected, log, _ = quality.bounded(pose, boxes, 30)
        self.assertTrue(log[0]["accepted"])
        self.assertEqual(selected[12, 15, 0], pose[11, 15, 0])
        pose[:18, 15, 3] = 0
        selected, log, _ = quality.bounded(pose, boxes, 30)
        self.assertEqual(log[0]["reason"], "unsupported gap")
        np.testing.assert_array_equal(selected, pose)

    def test_jump_and_contact_protection(self):
        p, b = performer(48)
        keys = solve.solve(p, b, 30, False)
        p[16:24, :, 1] -= 58
        events = constraints.supports(keys, p, b[:, 2], 30)
        self.assertFalse(any(e["frames"][0] <= 19 <= e["frames"][1] for e in events))
        for v in keys.values():
            v[:, 0] += np.linspace(0, 0.06, len(p))
        original = keys["hand1"].copy()
        mask = np.zeros(len(p), bool)
        mask[6:10] = True
        constraints.stabilize(keys, events, mask)
        np.testing.assert_array_equal(keys["hand1"][mask], original[mask])
        self.assertFalse(np.array_equal(keys["hand1"][30:], original[30:]))

    def test_fixed_support_and_seat(self):
        p, b = performer(36)
        h = b[:, 2]
        keys = solve.solve(p, b, 30, False)
        for bone in keys.values():
            bone[:, 0] += np.linspace(0, 0.04, len(p))
        result, report = constraints.correct(keys, p, h, 30, refine=True)
        self.assertTrue(report["trials"]["ground"]["accepted"])
        self.assertLess(
            report["support_after"][0]["slip_mm"],
            report["support_before"][0]["slip_mm"],
        )
        np.testing.assert_allclose(
            result["boot1"][:, :3] - result["shin1"][:, :3],
            keys["boot1"][:, :3] - keys["shin1"][:, :3],
            atol=1e-6,
        )
        keys["pelvis"][:, 1] = 0.48
        keys["hand1"][:, 1] = 0.05
        keys["shin-1"][:, 1] = 0.08
        events = constraints.supports(keys, p, h, 30)
        self.assertTrue({"pelvis", "hand1", "shin-1"} <= {e["link"] for e in events})
        before = keys["pelvis"].copy()
        constraints.stabilize(keys, events)
        np.testing.assert_array_equal(before, keys["pelvis"])


class Packet(unittest.TestCase):
    def test_local_comparison_and_private_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            n = 24
            p, b = performer(n)
            video = job / "source.mp4"
            writer = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (720, 720)
            )
            self.assertTrue(writer.isOpened())
            for f in range(n):
                writer.write(np.full((720, 720, 3), f * 8, np.uint8))
            writer.release()
            m = dict(
                sha256=source.digest(video),
                rate="30",
                frames=n,
                width=720,
                height=720,
                audio=False,
            )
            (job / "take.json").write_text(json.dumps(m))
            p[0, 11, 3] = 0
            p[9, 15, 3] = 0
            p[-1, 13, 3] = 0
            np.savez(
                job / "pose.npz",
                pose=p[:, None],
                boxes=b[:, None],
                ids=["A"],
                source=m["sha256"],
            )
            report = quality.motion(job, m, False, refine=True)
            report["tracks"]["A"]["private"] = "/private/labels"
            report["tracks"]["A"]["edited"] = [[7, 23]]
            (job / "qa.json").write_text(json.dumps(report))
            timeline = viewer.timeline(job, m, ["A"])
            self.assertNotIn("private", json.dumps(timeline))
            for e in (
                [0, 0, "missing", 11],
                [9, 9, "interpolated", 15],
                [7, 7, "edited", 23],
                [23, 23, "missing", 13],
            ):
                self.assertIn(e, timeline["A"]["events"])
            out = job / "packet"
            review.packet(SimpleNamespace(job=job, baseline=job, out=out, limit=4))
            index = json.loads((out / "index.json").read_text())
            self.assertTrue(index)
            for name, item in index.items():
                self.assertEqual(cv2.imread(str(out / name)).shape[1], 1440)
                self.assertTrue(item["baseline"])
                self.assertEqual(source.digest(out / name), item["sha256"])


class OfflineControls(unittest.TestCase):
    def test_issue_navigation_without_webgl(self):
        """Exercise the timeline handlers with DOM controls and a stub player."""
        import shutil
        import subprocess

        node = shutil.which("node")
        if not node:
            self.skipTest("Optional JavaScript runtime unavailable")
        code = (viewer.assets / "viewer.js").read_text()
        timeline = code[
            code.index(" const track=get(") : code.index(" function show(f)")
        ]
        harness = """
const assert=require("node:assert/strict");
const elements={}, n=31, still=false;
function element(){return {value:'',style:{},append(){},replaceChildren(){},
  add(option){if(!this.value)this.value=option.name}}}
const get=id=>elements[id]??=element(), controls=get("position");
const document={createElement:element};
function Option(name){this.name=name}
const data={timeline:{
 A:{pose:"automatic",rig:"automatic",events:[[0,0,"missing",15],[13,14,"identity",-1],[30,30,"review",23]]},
 B:{pose:"approved",rig:"approved",events:[[0,30,"fallback",-1],[27,27,"rotation",-1]]}
}};
let running=true;
function stop(){running=false}
function seek(f){controls.value=f;readFrame(f)}
"""
        checks = """
assert.match(get('decision').textContent,/left wrist/);
for(const [id,f] of [['next',13],['next',30],['next',0],['previous',30]]){
  get(id).onclick();assert.equal(controls.value,f);assert.equal(frame.value,f);
}
assert.equal(running,false);
track.value='B';track.onchange();get('previous').onclick();
assert.equal(frame.value,27);assert.match(get('decision').textContent,/fallback/);
frame.value=22;frame.onchange();assert.equal(controls.value,22);
"""
        subprocess.run([node, "-e", harness + timeline + checks], check=True)
