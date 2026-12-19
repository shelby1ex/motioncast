"""Guards for rejected experiments and the public archive command."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import detect
import motion
import quality
from test_interchange import fixture
from source import load


class Selection(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.job = Path(directory.name) / "job"
        fixture(self.job)
        self.m = load(self.job)

    def test_identity_audit_does_not_replace_selected_crops(self):
        self.m.update(frames=5, rate="30")
        standard = {"A": [[0, 10, 12, 50], [4, 11, 12, 50]]}
        candidate = {"A": [[0, 100, 120, 50], [4, 110, 120, 50]]}
        results = [
            (standard, dict(seed=0, count=1)),
            (candidate, dict(seed=0, disputed={"A": [[1, 4]]})),
        ]
        cap = MagicMock()
        with patch.object(detect, "load", return_value=self.m), patch.object(
            detect, "detector"
        ), patch.object(detect.cv2, "VideoCapture", return_value=cap), patch.object(
            detect, "people", return_value=np.empty((0, 6))
        ), patch.object(
            detect, "track", side_effect=results
        ):
            detect.detect(self.job, None, refine=True)
        self.assertEqual(
            json.loads((self.job / "anchors.auto.json").read_text()), standard
        )
        self.assertEqual(
            json.loads((self.job / "anchors.proposal.json").read_text()), candidate
        )
        report = json.loads((self.job / "tracking.json").read_text())
        self.assertFalse(report["identity_audit"]["selected"])

    def test_candidate_needs_independent_evidence(self):
        p, boxes, ids = quality.read_pose(self.job, self.m)
        trial = p[:, 0].copy()
        trial[:, 15, 0] += 50
        standard = quality.repair(p[:, 0], boxes[:, 0], float(30000 / 1001))[0]
        with patch.object(quality, "bounded", return_value=(trial, [], {})):
            chosen, _, _, details = quality.select_poses(self.job, self.m, refine=True)
        np.testing.assert_array_equal(chosen[:, 0], standard)
        self.assertTrue(details["A"]["standard_fallback"])
        self.assertFalse(details["A"]["correction_kept"])

    def test_model_binding(self):
        report = self.job / "qa.json"
        qa = json.loads(report.read_text())
        qa["capture"] = {"model_hash": "1" * 64}
        report.write_text(json.dumps(qa))
        with self.assertRaisesRegex(ValueError, "capture model"):
            motion.pack(self.job, self.job / "mixed", model=self.job / "source.mp4")
        motion.pack(self.job, self.job / "good")
        self.assertEqual(motion.read(self.job / "good")[0]["model_hash"], "1" * 64)
