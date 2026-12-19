# Agent-first motion review

**14 December 2026 · P0 and P1 implemented · P2 partially evaluated**

[Decision record](decisions.md) · [Acceptance protocol](verification.md) · [Reviewed code](https://github.com/dextune/mov2rig/tree/0cee46b4deb4e4a4737ffe9b15e00e9bbbfc5e17) · [Earlier plan](../v0.2-v0.3/index.md)

The agent chooses how to interpret the recording, correct motion and approve the result. MOV2RIG supplies observations, alternative solutions, measurements and reliable exports. The user’s explicit choices take priority. A tool earns a default role only when the assisted agent matches or improves on the same agent working independently.

The original plan below covers the ten v0.2 and v0.3 work items. See the [operating guide](../../../references/decisions.md) for implemented commands and [evaluation results](../../validation.md#agent-first-evaluation) for limits. Independent direct edits were tested. End-to-end parity remains open.

## How a job should work

1. **Inspect the source first.** The agent records the cast, identity cues, cuts, timing, intentional contact, difficult intervals, target rig and requested outputs. Start with the smallest useful tool. A clean shot may need only capture and a preview. An existing animation may need only verification and conversion.
2. **Keep separate revisions.** Preserve source observations, the last approved take, the current agent edit and any automatic proposal. The agent may supply its own tracks, anchors, joint edits or rig mapping. Bypass a method that loses motion detail.
3. **Review changes in context.** Compare the moving source, current edit and proposal at the same timestamps. Show changes before and after each disputed interval. Check the entire group for identity and spacing, then inspect the final character from a second angle. Include unflagged frames.
4. **Choose or revise.** The agent accepts, rejects or revises a proposal for a named track and interval, with a short observable reason. Recompute dependent motion and inspect the boundaries. If evidence is missing, retain the edit and prior take separately and flag the conflict. Never silently merge conflicting revisions.
5. **Verify delivery.** Render a preview, inspect the actual requested file, then record the agent’s decision for that exact file. A failed tool can be skipped. Corrupt inputs, rejected motion, failed output checks and unresolved distribution restrictions remain blocking for the affected deliverable.

## Implementation sequence

| Priority | Work and affected files | Completion evidence |
| --- | --- | --- |
| P0.1 | Protect edits in [capture](../../../scripts/capture.py), [selection](../../../scripts/quality.py) and [resume](../../../scripts/run.py). Track explicit locks independently of detector confidence. Compare the selected pose against the edit list after every fallback. | The [wrist test](verification.md#wrist-selection-reproducer) either retains the exact edit or raises a visible conflict. A retry, resume or fallback cannot lose it silently. |
| P0.2 | Separate automatic checks from agent approval in [run](../../../scripts/run.py), [motion](../../../scripts/motion.py), [replay](../../../scripts/replay.py) and [review](../../../scripts/review.py). Add a local decision record and validate it at delivery. | An unreviewed draft remains usable for inspection. No stale, unresolved or rejected result can claim agent approval through any output path. |
| P1.1 | Update [agent instructions](../../../SKILL.md), [automation guidance](../../../references/automation.md) and [interchange guidance](../../../references/interchange.md). Document stage selection, explicit bypasses, direct agent work and recovery before showing batch examples. | Complete a direct-edit job and a conversion-only job without running unrelated detection, repair or model downloads. |
| P1.2 | Isolate optional proposals in [detection](../../../scripts/detect.py), [quality](../../../scripts/quality.py), [stage placement](../../../scripts/stage.py) and [constraints](../../../scripts/constraints.py). Show changes and decisions in the [viewer](../../../assets/viewer.js). | Turning proposals on and declining them leaves agent-selected transforms unchanged. Tests cover crossings, sharp gestures, slides, jumps and intentional contact. |
| P2 | Run the [paired evaluation](verification.md), then update [validation](../../validation.md), [contributor guidance](../../../AGENTS.md), the [PR template](../../../.github/pull_request_template.md) and README with measured coverage and limits. | Publish a per-feature default, optional or withheld decision with an evidence link and rollback revision. Unmeasured cases stay unverified. |

Land P0 before enabling any new automatic selection. P1 work can proceed in parallel once the revision format is stable. Run P2 per feature so that a tracking failure does not delay a verified exporter.

## What happens to the existing features

| Existing scope | Proposed authority |
| --- | --- |
| Q1 identity tracking | Suggest IDs and uncertain spans. Preserve explicit anchors. Keep dense matching diagnostic while crossing accuracy is unresolved. |
| Q2 pose repair and Q3 contact correction | Show the unmodified agent input beside standard and experimental candidates. Let the agent protect ranges and choose changes. Include smoothing, retries, root separation, arm clearance and foot locking. |
| Q4 timeline and Q5 mesh checks | Keep diagnostics available independently. Show the actual coverage, skipped checks and affected frames. Let the agent reject a visually poor numerical pass. |
| E1 archives and E2 edits | Preserve ancestry. Apply requested edits to a new revision. Recheck changed timing, side labels, support and formation before delivery. |
| E3 BVH, E4 rig mapping and E5 FBX | Preserve the selected motion and explicit bone map. Surface ambiguous matches. Verify round trips separately from source accuracy. Keep GLB, HTML and MP4 available independently. |

## Decision record for each job

Use a versioned private sidecar. Reuse the existing source, capture, pose and rig digests. Record the parent revision, performer, frame range, affected joints or rig channels, input and proposal hashes, evidence inspected, decision, concise reason, reviewer and selected revision. Bind delivery approval to the target asset, settings and final artifact hashes. Use zero-based inclusive review ranges and retain half-open edit ranges.

Keep three facts separate.

- **Technical status** retains the existing `checked`, `review` and `rejected` meanings and `--strict` behavior.
- **Agent decision** starts pending. A reviewer can reject a technical pass. Resolve an edit conflict by explicitly retaining, revising or withdrawing the edit, then rerun affected checks. Approval never bypasses a hard failure.
- **Comparative evidence** records untested, passed or failed for a defined benchmark. A first-time job can receive visual approval without a benchmark. It cannot establish a performance claim.

A change to motion invalidates dependent outputs. A new character invalidates its mesh and delivery checks. A new encoding requires reopening that file. Keep old jobs readable as unreviewed when evidence is absent. Keep the standalone CLI usable for drafts and technical exports without an agent or a hosted service.

## Rollout and rollback

Implement each change in a separate commit. Exercise it first on copies with selection disabled. Keep the previous reader and the last approved files intact. On a regression, withdraw the affected default, preserve the competing revisions and return to the agent-selected path. If the old take conflicts with a newer instruction, reopen review before reuse. Record the failing case and the decision that supersedes the old one.

This documentation change adds no dependency, model, service, asset, packaging change or exported content. Keep private evidence outside Git and outside shared viewers. Follow the [licensing guide](../../licensing.md) for subsequent changes, retain Blender API work in the existing adapter and review any new distribution path independently.
