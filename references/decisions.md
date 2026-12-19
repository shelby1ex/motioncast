# Agent review and delivery

MOV2RIG is **agent-first**. The agent decides how to interpret the source, which changes to accept and whether the final files meet the user’s brief. The [four-performer demo](../README.md) used **GPT Astra 6.3**. These review steps apply across agents.

Choose the route from the available evidence. Preserve the best existing motion. Inspect source playback before using a new estimate. A numerical improvement can still erase an accent, invent a turn or move a planted foot. If no helper improves the shot, use independent work and keep the earlier revision.

## Start from the strongest input

| Input | Route |
| --- | --- |
| Source video | Inspect cuts, cast, timing and intended contact. Use manual anchors or compare a batch draft with the staged review below. |
| Corrected 2D landmarks | Run `python "$S/scripts/edits.py" pose.npz changes.json revised.npz` for exact point edits. Use `run.py VIDEO NEW_JOB --agent --pose revised.npz --format qa` to bypass detection and capture. |
| Agent-solved character motion | Add `--rig-input A=motion-A.npz` to an agent run. This replaces A's solve and stage placement. Use the original group coordinates. Supply one assignment per preserved performer. |
| Validated motion archive | Use [replay and conversion](interchange.md). No source decoding, capture, weights or new solve is needed. |

Use [the pose layout and edit format](capture.md#read-the-data-and-correct-errors). A direct edit applies inclusive `hide` intervals first, then `set` points with visibility 1. It never filters neighboring frames. Keep the edit list and pass it through `--edits` when importing the original pose to retain explicit lock information. Keep pose and visibility arrays finite. Reject mixed sources, duplicate edits and wrong dimensions.

A supplied rig NPZ needs scalar `source` (normalized video SHA-256), `id`, rational string `rate`, boolean `formation` and the 29 named [part transforms](../scripts/constraints.py) in world meters, XYZ followed by XYZW quaternion per frame. Use float32 or float64. A matching `pose_hash` links it to the selected pose file. Missing or different pose evidence triggers review. Never invent a pose binding to clear a warning. Use `--actor` for a target mesh and `--rig` for its armature name.

## Inspect and choose intervals

Use [the capture setup](capture.md) and start outside the checkout. These examples assume a continuous group shot. Omit `--formation` for fixed lanes.

```bash
python "$S/scripts/run.py" "$INPUT" draft --model "$POSE_MODEL" \
  --agent --formation --propose-smoothing --format qa
python "$S/scripts/review.py" draft --packet --out sheets
```

The opt-in agent route starts from valid observations with gaps interpolated for solving. It skips the standard capture smoothing, spike removal and overlapping-root separation. The spatial solver still estimates depth, orientation and travel. Expect noisier unfiltered tracks. Inspect crossings, fast wrists and support before using them. For a reliable existing take, import its transforms or compare the original batch draft rather than assuming this starting pose is better.

- Read `qa.json` per performer. Compare the input and proposed pose in `candidate.npz`, the selected `pose.npz`, and the selected and proposed rig files such as `A.npz` and `A.proposal.npz`. Inspect the surrounding frames, first and last samples, and at least one unflagged segment. In agent mode the final two packet columns show the proposed **rig** for the current selected pose. Recompute the rig after changing a pose.
- `--retry` needs the original model. `--refine` enables extra analysis. `--propose-smoothing` includes temporal filtering in the pose proposal. No unchosen proposal changes the selected arrays. An independently supplied baseline still enforces the [comparison rules](automation.md#compare-with-reviewed-work).
- Write a private decision file. Copy `source` from the report and `proposal` from the relevant `tracks.A.pose_choice` or `tracks.A.rig_choice`. The hash binds both input and proposal. Use zero-based inclusive frames. Record what was visible and who inspected it.

```json
{
  "source": "NORMALIZED_SOURCE_SHA256",
  "choices": [
    {"id":"A","stage":"pose","frames":[12,16],"proposal":"POSE_CHOICE_HASH","decision":"accept","reviewer":"reviewer-id","reason":"The stationary wrist jitter disappears without changing the beat."},
    {"id":"A","stage":"pose","frames":[17,24],"proposal":"POSE_CHOICE_HASH","decision":"protect","reviewer":"reviewer-id","reason":"The sharp hand accent is visible in the source."}
  ]
}
```

Choose `accept` to apply all proposed channels for that actor and interval. Choose `decline` to keep the input or `protect` to document intentional motion. Both preserve the original interval for that stage and revision. Use explicit landmark edits for individual joints. Recheck adjacent frames for sudden changes. Stale and overlapping choices fail. Review the pose first, then use its new rig proposal hash for any rig choices. Supply the complete choice list on each revision.

```bash
python "$S/scripts/run.py" "$INPUT" draft --resume --fork revised \
  --agent --formation --propose-smoothing --decisions choices.json \
  --format both --web web
```

Use a fresh `--fork` when resuming an agent job, an exported job or a job with explicit edits. Reapply the original manual anchors, formation, comparison, rig inputs and proposal flags. A fork inherits the saved edit list unless you supply a complete replacement or explicitly use `--withdraw-edits`. Keep source and reviewed directories intact. Change crops in a fresh capture.

If the baseline wins, inspect `conflicts`, `choice_conflicts`, `conflict_revisions` and the original edits. The candidate stays separate. Resolve the discrepancy by revising the edits, supplying independent comparison evidence or explicitly withdrawing a mistaken change. A fallback cannot silently represent an applied edit. Use `--strict` to stop before rendering a flagged draft.

## Approve the inspected export

The runner, archive replay and BVH export create a private `inspection.json` in the output folder. Leave that folder intact. Use its source job or portable archive as the origin. Repeat the exact `--actor`, `--map`, `--bind` and `--rig-input` files used during export. Keep receipts, inputs and notes private.

```bash
python "$S/scripts/delivery.py" revised/output --origin revised
# After opening and inspecting every deliverable, substitute the actual observations.
python "$S/scripts/delivery.py" revised/output --origin revised \
  --decision approve --reviewer "$REVIEWER" --reason "$REASON" --evidence "$INSPECTED"
python "$S/scripts/delivery.py" revised/output --origin revised --require-approved
```

Follow [the format checks](export.md). Record frames, views, files and the observed result. A technical pass starts pending. Reject poor motion with `--decision reject` even if technical checks passed. Warnings, edit conflicts and stale bindings block approval. A verdict is write-once. Revise into a fresh directory. Legacy exports without inspection evidence remain pending. Lower-level scripts can create working files without receipts. Use a supported export route for a recorded handoff.

The receipt checks hashes and records reviewer testimony. It cannot authenticate a reviewer, inspect visual quality by itself or grant distribution rights. An approved delivery makes no claim about performance on independent recordings.
