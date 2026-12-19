# Why the agent retains control

[Improvement plan](index.md) · [Acceptance protocol](verification.md)

**14 December 2026 · Design decisions for the next implementation**

The project owner requires assisted work to perform at least as well as the agent working alone. The following decisions explain how to meet that requirement. The observations refer to [revision 0cee46b](https://github.com/dextune/mov2rig/tree/0cee46b4deb4e4a4737ffe9b15e00e9bbbfc5e17). The dated implementation entry below tracks the safeguards and their evaluation.

## Evidence and limits

| Observation | What it establishes |
| --- | --- |
| [Earlier evaluation](../../validation.md#tracking-and-landmarks) on 287 visible points in ten frames | Retry averaged 11.08 px with 262 points inside the threshold. Reviewed poses averaged 6.76 px with 285 inside. The reviewed work was stronger on this sample. Those points also informed selection, so a fresh holdout is necessary. |
| [Later rerun](../../validation.md#tracking-decision) on the same 538 frames | Reviewed crossings occurred at 90 and 103. Standard tracking gave 95 and 104. A dense candidate gave 95 and 108. The final audit retained the standard transforms. The earlier raw labels were unavailable for this run. |
| [Selection probe](verification.md#wrist-selection-reproducer) | With no independent labels, selecting the reference track removed a new 10 px wrist change from the selected pose. The candidate survived separately. A synthetic job reproduced the behavior without private media. |
| [Physical checks](../../validation.md#physical-checks) | In the earlier reviewed example, sole drift dropped from 3.303 to 2.492 mm per supported transition and proximity alerts fell from 26 to zero. These measurements support keeping correction tools available. They cannot determine artistic intent. |

The historical reviewed job is useful evidence about specific failures. It does not establish a controlled agent-alone baseline, population-wide accuracy or a speed comparison. Risks to sharp gestures and intentional contact remain hypotheses to test.

## D1 · Let the agent select stages

**Reason.** The [one-command example](../../../SKILL.md#run-and-compare) makes a full batch easy to run before inspecting difficult frames. Camera cuts, a chosen performer or a supplied animation can require a different starting point. Running every stage also adds avoidable work.

**Choice.** Start with source inspection and a task-specific route. Keep the batch runner available for a quick draft and reproducible comparisons. Removing it would make routine processing harder.

**Revisit when** paired runs show that a specific shortcut saves time while preserving the same controls and passing all quality cases for that route.

## D2 · Preserve edits through selection

**Reason.** [Capture](../../../scripts/capture.py) restores explicit coordinates after smoothing. [Selection](../../../scripts/quality.py) can subsequently choose a whole reference track. The reference protects a known result, yet an edit listed in QA may be absent from the selected motion.

**Choice.** Store explicit edit intent and check it after selection. Keep both revisions and report a conflict when they disagree. A forced coordinate splice could break continuity or move the joint onto a different person. An unconditional reference win could undo the correction. The agent resolves the conflict with the source in view.

**Revisit when** a proposed merge preserves every locked sample, track identity and neighboring motion across the test set. A conflict always requires disclosure.

## D3 · Treat movement changes as proposals

**Reason.** [Repair](../../../scripts/quality.py) rewards lower acceleration. [Contact correction](../../../scripts/constraints.py) rewards physical proxy improvements. A sharp wrist accent, deliberate slide or hand touching the face can look like a defect under those objectives. Even a retained reference rig may pass through further correction.

**Choice.** Retain a comparison against the untouched selection. Show proposed changes, protected intervals and resulting movement on the final mesh. Keep the two-round retry limit and allow earlier exit. Removing all correction would discard the measured benefits above.

**Revisit when** a narrowly defined operation passes the paired benchmark on positive cases and intentional-motion controls. Explicit locks and the agent’s right to decline stay in force.

## D4 · Separate technical checks from delivery approval

**Reason.** [Export](../../../scripts/run.py) can write a file named `motion` after internal checks alone. A file may decode correctly while the wrong performer leads a crossing. Requiring a previous approved job for every delivery would also prevent first-time use.

**Choice.** Keep technical reports and draft exports. Bind agent approval to inspected artifacts. Keep unresolved, stale and rejected states visible through conversion and replay. Avoid a single score that lets a smoother foot cancel an identity error.

**Revisit when** new output formats require a different verification procedure. Each format still needs evidence for the file the user receives.

## D5 · Compare against independent agent work

**Reason.** Matching an old automatic pipeline leaves the gap to reviewed work unresolved. Counting fallback as success hides that gap. Running two full workflows for every user request would add cost and delay.

**Choice.** Run independent paired trials when promoting a feature. During ordinary work, use the relevant approved take if available and inspect each delivery. Report fallback, quality, time and resource use separately. An unproven method stays optional for diagnosis.

**Revisit when** the agent version, input domain, solver, model, defaults or output route changes. Repeat the affected trials and preserve prior results.

## Maintaining the record

Append a dated decision when changing a default. Identify the decision it supersedes, scope, observed failure or benefit, alternative considered, trade-off, evidence link, responsible reviewer and rollback revision. Preserve prior measurements and distinguish a proposal from an implemented or verified capability. Publish only cleared aggregate evidence.

## D6 · Preserve reviewed work and keep new motion selection optional

**14 December 2026 · Implemented controls · No new motion default**

The [evaluation](../../validation.md#agent-first-evaluation) exposed two distinct risks. Returning to an old track can omit a new edit. Starting from unfiltered observations can introduce several spurious crossings. Always choosing the newest pose, always choosing the reference and always disabling filtering would each lose useful evidence.

The runner now retains both revisions on an edit conflict and surfaces the affected joints. An agent can bring an existing solution, decline changes or accept bounded intervals. Export inspection is bound to the actual files and kept separate from motion quality. The CLI still offers batch processing. Default promotion remains on hold because the independent editing trial only establishes exact data handling on those fixtures. It provides no evidence of faster end-to-end dance work.

Keep [the pre-change revision](https://github.com/dextune/mov2rig/tree/782d09f14b286c83f056f3b62a628761ae3551bb) available for reproduction. Roll back a failing helper by omitting it and restoring the untouched parent job, preserving later edits for review. Use a separate checkout for older readers. Revisit the decision after independent held-out recordings, blinded visual review and comparable end-to-end resource measurements.
