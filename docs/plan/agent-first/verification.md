# Testing agent-assisted motion

[Improvement plan](index.md) · [Decision record](decisions.md) · [Existing test requirements](../v0.2-v0.3/verification.md)

The wrist probe below reproduces current behavior. The remaining checks are acceptance criteria. See [current results](../../validation.md#agent-first-evaluation). No controlled agent-alone comparison has passed yet.

## Wrist selection reproducer

Run from the repository root at [0cee46b](https://github.com/dextune/mov2rig/tree/0cee46b4deb4e4a4737ffe9b15e00e9bbbfc5e17) with the [capture dependencies](../../../references/capture.md). The fixture supplies a processed pose. The probe models the state immediately after capture restores a manual coordinate. It exercises 2D selection only.

```bash
PYTHONPATH=scripts:tests python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import json, numpy as np
from test_interchange import fixture
from source import load
from quality import select_poses

with TemporaryDirectory() as tmp:
    ref = Path(tmp) / "reference"
    fixture(ref, n=100)
    for name, baseline in (("alone", None), ("compared", ref)):
        job = Path(tmp) / name
        fixture(job, n=100)
        with np.load(job / "pose.npz") as f:
            data = dict(f)
        wrist = data["pose"][90, 0, 15]
        x = float(wrist[0])
        wrist[0], wrist[3] = x + 10, 1
        np.savez(job / "pose.npz", **data)
        edits = job / "edits.json"
        edits.write_text(json.dumps({"set": [["A", 90, 15, *wrist[:3].tolist()]]}))
        p, _, _, detail = select_poses(job, load(job), baseline=baseline, edits=edits)
        print(name, detail["A"]["selected"], float(p[90, 0, 15, 0]) - x)
PY
```

Observed output, in source pixels, was `alone automatic 10.0` and `compared approved 0.0`. Here `alone` means selection without a reference. Neither run measures agent performance. The injected change tests preservation, with no claim that moving the wrist improves accuracy.

The [permanent regressions](../../../tests/test_agent.py) now exercise this case. Assert the edited coordinate survives exactly or an explicit conflict blocks approval and identifies A, frame 90, joint 15 and both revisions. Confirm the reference hash never changes. Test again through capture, resume, retry, refinement, missing labels and a rejected proposal. Include an unedited high-confidence detector point as a control.

## Paired evaluation before changing a default

1. **Freeze the task.** Choose authorized holdouts covering solo motion, similar clothing, crossings, occlusion, rapid gestures, planted feet, deliberate slides, contact, jumps and a supplied rig. Set required identities, reference events, outputs, constraints and scoring rules before any run. Keep the historical recording for regression only.
2. **Run A independently.** The same agent works without MOV2RIG instructions, scripts or prior outputs. It may use its usual general-purpose tools and custom code. Record the tools, model version, effort, time budget, source, target, environment and render settings. Preserve the result before exposing any competing output.
3. **Run B with MOV2RIG.** Start in a separate clean context with identical user instructions, inputs, available general tools, hardware and budget. Allow the agent to skip any helper. Record the initial tool candidate, every fallback, the agent’s corrections and the actual delivery. Never feed A into B. A third automatic-only run can isolate a failure.
4. **Control variation.** Use at least three independent pairs per case as a starting minimum. Alternate execution order, isolate caches and match seeds when available. Record each pair and range. Investigate inconsistent outcomes on fresh holdouts. Three pairs alone cannot establish general equivalence.
5. **Review independently.** Freeze both outputs before scoring. Randomize display order and hide method names. Compare synchronized playback at normal and reduced speed, then inspect marked frames and nearby unflagged frames. Record the reviewer’s choice and visible reason by actor and interval. Resolve disagreement with a second independent review or mark inconclusive.

### Acceptance rules

| Dimension | Proposed pass condition for B against A |
| --- | --- |
| Intent and identity | Honor every requested assignment and protected edit. No new identity switches, missing people, reversed turns or lost intentional contacts. Preserve group order at every marked event. |
| Timing | Compare each event with independent source labels. Absolute frame error cannot increase. Retain the historical target of 90 and 103 within one frame for that recording. Check duration, beat alignment and the audio tail. |
| Visible joints | At least 12 distinct visible labels on three or more frames per actor, including each relevant difficult interval. Mean, p95 and each joint mean error cannot increase. PCK at 5% of the same reviewed standing height cannot decrease. Use the same visible points and source coordinates for both runs. |
| Physical motion | Apply the [seven existing measures](../../../scripts/constraints.py) with the existing 0.001 tolerance per unit on comparable rigs and fixed support intervals. Preserve coverage. Check takeoff, landing, slide distance, contact duration and gesture peaks separately. |
| Final appearance and file | No new visible defect or worse blind assessment on any critical interval. Inspect the actual mesh, silhouette, framing, playback and requested format. Reopen files and retain the [interchange tolerances](../v0.2-v0.3/verification.md#interchange-experiment-and-tolerances). |
| Performance | Measure end-to-end elapsed time including review, retries and fallback. Compare paired medians per case. Require no increase for default promotion and stay within the agreed budget on every run. Report agent calls, token usage when available, inference passes, CPU time and peak memory separately. |

Keep held-out labels inaccessible to both workflows. Use separate development labels for `--checks`, since those labels can influence selection. If A uses a different skeleton, compare common observable landmarks in matched views and record unsupported metrics. Missing required evidence, an unusable baseline or disagreement leaves that scope unverified. Never infer hidden depth from a single view.

### Regression and delivery checks

- Accept one proposal and reject another on the same actor. Confirm the selected changes, neighboring frames and all unaffected tracks. Run the same job with all proposals declined and verify unchanged agent transforms.
- Attempt to reuse approval after changing a pose, timing, model, bone map or output file. Reject stale approval. Validate legacy archives, strict mode, source-free replay and every requested export. Preserve the prior revision on failure.
- Run `python -m unittest discover -s tests -v` and repeat with `MOV2RIG_TEST_BLENDER=1` for adapter work. Record skipped checks. Inspect final notices and embedded content using the [project checklist](../../../AGENTS.md).

### Promotion decision

Promote only the tested scope when every required quality case passes, resources meet the declared limits and a repeatable benefit is visible in quality or time. A faster result cannot offset worse motion. A fallback may rescue a delivery but earns no credit for the rejected method. If B skips a tool, record that tool as untested for the case. Keep an inconclusive method optional. Disable a regressing method for automatic selection and use the agent’s independent route.

For each decision record the revision, case, reviewer, A and B settings, evidence coverage, per-actor differences, timing, retries, fallbacks, visual verdict, failures, permitted scope and rollback reference. Keep recordings, edit files and private identifiers out of public reports.
