# Acceptance tests for v0.2 and v0.3

[Combined plan](index.md) · [Dependency review](dependencies.md) · [Existing measurements](../../validation.md)

All thresholds below are proposed release criteria unless explicitly identified as existing checks or measured results. Record software versions, model and fixture digests, build flags, commands, CPU time, peak memory, warnings and evidence per track. Keep recordings and labels private.

## Establish the comparison

1. Run the existing suite from the repository root with `python -m unittest discover -s tests -v`. Preserve default CLI behavior, existing job readers, strict export behavior and the licensing tests.
2. Freeze a copy of the approved job, source digest, actor order, rate, anchors and manual edits. Compare the old automatic pipeline, new automatic pipeline before fallback, reviewed job, and actual selected motion. Count replacements and fallbacks separately.
3. Reuse the earlier private recording only if access and intended use are authorized. The existing report covers 538 frames at 30 fps, 287 visible landmarks and two crossings. The retry averaged 11.08 px versus 6.76 px for the reviewed poses. All four new pose tracks and all four new solves were rejected. These numbers apply to that clip only.
4. Reserve independent clips for acceptance. Include a single performer, similar outfits, direction reversal, occlusion, floor choreography and an airborne interval. Annotate before viewing proposed results. Keep development labels separate from final held-out labels. If the original recording or a required holdout is unavailable, report that comparison as pending.
5. Run release tests first on deterministic generated data and then on authorized recordings. A synthetic pass does not establish production accuracy. Do not advertise an automatic improvement if the only passing result came from fallback.

## Keep the current quality floor

- Apply [the existing comparison](../../../scripts/quality.py) per actor. Require at least 12 unique labels over at least three frames. Mean, p95 and every sampled joint mean must be no worse. PCK at 5% of standing height must be no lower. Preserve the 10% joint divergence guard, unresolved interval checks and reviewed fallback on insufficient labels.
- Preserve the seven [physical comparisons](../../../scripts/constraints.py) against the reviewed rig. Do not loosen the existing 0.001 tolerance in each metric's units. Compare on equivalent stages and also check the final result against the untouched approved motion. Missing previously available measurements fail the check.
- A new default needs a repeatable improvement on its target cases and no regression on the held-out material. For mixed results retain the existing default, isolate the failing change and publish its limitations. A reviewer can reject a numerical pass after inspecting visible defects.
- Keep `checked`, `review`, `rejected` and `--strict` semantics. No baseline means internal checks only. Protect all outputs, including new motion formats, from rejected jobs. Store permission decisions separately.

## Required cases

| Work | Fixtures and failure injection | Pass condition |
| --- | --- | --- |
| Q1 | Two crossing pairs, equal clothing, shuffled detections, a spectator, missed frames and deliberate swaps | Zero identity switches on unambiguous synthetic cases. Preserve manual IDs. Flag unresolved pairs. For the earlier clip target both reviewed crossings at frames 90 and 103 within one frame and the final order B A D C before fallback. |
| Q2 | A good retry, a harmful repair, exhausted retries, overridden joints and a repeated proposal | Stop within two rounds per interval. Preserve approved files and explicit edits. Record every decision. Repeat runs produce identical selected arrays under the same pinned environment. |
| Q3 | Planted foot, hand support, kneeling, seated pose above the floor, jump and deliberate body contact | Reduce slip or penetration on positive cases. Never ground the airborne control or pull the seated control through the chair. Compare support coverage and detect new contact errors. |
| Q4 | Warnings at frame zero, crossing, final frame and multiple IDs. Offline playback and reduced speed | Seek every marker to its exact frame. Match report and labels. Show missing data distinctly. Retain notices and omit private review data from a public export. |
| Q5 | A cleared synthetic skinned mesh and variants with bad weights, floor penetration, folded geometry and a missing mesh | Detect injected defects and identify the affected frame or region. A clean control passes. Skipped geometry never counts as a passed mesh check. |
| E1 | Round trip one and four actors. Remove the source and inference engine. Mutate one hash, rate, ID, parent or array shape at a time | Unedited arrays and ordering match exactly. Retarget without inference. Reject malformed revisions, cycles, nonfinite values and incompatible skeletons. |
| E2 | Identity edit, trim at each boundary, double mirror, slow and fast playback, turn across 180 degrees and looping with travel | Preserve identity within floating point tolerance. Double mirror restores pose and side labels. Document endpoint rounding. No duplicate seam frame, quaternion flip, silent audio drift or stale baseline reuse. |
| E3 | BVH at 24, 30 and 30000/1001 fps with root travel, asymmetric rest offsets, full turns and two actors crossing | Validate channel counts, order and units. Reopen in an independent importer. Preserve the frame count and relative placement. Apply the round-trip criteria below. |
| E4 | Synthetic naming variations, left/right inversion, missing parents, duplicate aliases and renamed bones | Match all declared required roles on supported fixtures. Fail closed on ambiguity, reject stale maps and honor a valid explicit override. Verify rest and bent poses. |
| E5 | FBX armature export with multiple unrelated actions in the source and deliberately shifted import time | One intended animation and armature only. No mesh, texture, camera, script or unrelated action. Reject timing offsets and apply the same round-trip criteria as BVH. |

## Interchange experiment and tolerances

A local feasibility probe on Blender 4.3.2 used a hand-authored two-bone BVH at 30 fps. The pelvis traveled 0, 5 and 10 cm on X over frames 1–3. The spine offset was 50 cm upward. Pelvis Z angles were 0°, 10°, 20° and spine Z angles were 0°, 12°, 0°. Import used a scale of 0.01, forward −Z and up Y. FBX export used only the armature, with leaf bones, NLA strips, all-actions baking and simplification disabled. Each import started in an empty scene.

| Blender FBX import setting | Measured maximum world-space bone-head error |
| --- | ---: |
| `anim_offset=1.0` | 50.00003 mm |
| `anim_offset=0.0` | 0.00031 mm or less |

The shifted control duplicated the first sample and missed the last. Check the actual frame origin in each importer. Never apply a universal offset or optimize alignment after comparison. This probe tested Blender's built-in operators only. It did not run a future MOV2RIG exporter or certify another application.

For synthetic representable motion, compare against the canonical anatomical skeleton at every source sample after the declared axis and scale conversion. Require identical sample count, no frame offset, maximum joint position error of 1 mm, maximum joint orientation error of 0.5° and cumulative timing error below 0.1 frame. Compare rotations as orientations and separately check continuous turn direction and count. Report any loss between the original part transforms and the canonical skeleton separately. Do not silently discard changing bone lengths, unsupported channels or root translation.

## Release record

For each feature record the revision, reviewer, fixtures, automatic and selected scores, rejected cases, time and memory changes, visual decision and a rollback command or prior release reference. Include the exact application and importer version for compatibility claims. Test a clean run without Blender for core-only outputs and report missing optional tools explicitly.

Examine the final file list, applicable license texts and embedded resources. Confirm an unreviewed weight, foreign character or private clip blocks the affected public package. Preserve independently releasable features. Update the [validation report](../../validation.md) only with measured results and the [inventory](../../../THIRD_PARTY_NOTICES.md) when a component changes.
