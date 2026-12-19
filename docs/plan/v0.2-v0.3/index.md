# MOV2RIG v0.2 and v0.3 development plan

**Proposed scope · 14 December 2026 · [reviewed revision](https://github.com/dextune/mov2rig/tree/66658c1f9cb3576e66fb27f9623eba633a3bc70a)**

Build two releases together. v0.2 improves how motion is selected and reviewed. v0.3 makes the selected motion reusable in other projects. Both consume the same frame clock, track IDs and quality decisions. Ship each feature only when its own tests and permissions pass.

[Technology and licensing decisions](dependencies.md) · [Verification and release criteria](verification.md) · [Project policy](../../licensing.md)

## Decision

Proceed with original algorithms, existing local dependencies and synthetic fixtures. No new required library, weight download, remote service or binary distribution is proposed. Use the existing GPL adapter for Blender-specific work. Keep the MIT core usable without Blender. A new implementation may start before a model is cleared by consuming synthetic detections or approved local motion. Commercial clearance for that model remains a separate decision.

All filenames for new modules, schemas and options below are proposals. Existing commands continue to work. The plan adds no runtime behavior.

## Order of work

| Milestone | v0.2 motion quality | v0.3 interoperability | Condition to advance |
| --- | --- | --- | --- |
| M0 | Freeze baseline decisions and synthetic failure cases | Specify skeleton, time and provenance records | Validate old jobs and reject damaged copies. Record the intended distribution. |
| M1 | Q1 tracking and Q4 review display | E1 motion archive and E2 editing | Replay a crossing and reuse a selected track without new inference. |
| M2 | Q2 review loop and Q3 contact correction | E3 BVH and E4 bone mapping | Preserve stronger reference tracks and pass independent motion reconstruction tests. |
| M3 | Q5 character checks | E5 FBX through Blender | Reopen actual files, check evaluated geometry where available and inspect delivered contents. |
| M4 | Compare with the reviewed recording and held-out clips | Validate each format, notices and dependency scope | Publish per-feature evidence. Hold failures out of the default path. |

Keep separate changes for each work item. M1 and M2 can proceed concurrently across versions after the shared contract is frozen. E5 depends on E4. Q5 must pass before an asset-specific render is described as verified. FBX failures do not prevent a verified BVH release.

## M0 — shared data contract

- Keep [capture](../../../scripts/capture.py), [selection](../../../scripts/quality.py) and [export](../../../scripts/run.py) separate. Preserve raw observations, manual edits, candidate results, selected results and approved inputs. Never overwrite a reviewed directory. Keep the original validation labels out of training, parameter tuning and retry selection.
- Define a versioned manifest for each job revision. Record source digest, rational rate, frame count, normalized frame zero, IDs and their order, coordinate axes, units, handedness, rest hierarchy, formation mode, model and settings fingerprints, parent revision and file hashes. Keep the manifest separate from the motion arrays.
- The existing 29 tracks are part transforms. Define an anatomical skeleton with joint pivots and rest offsets before exporting hierarchical motion. Record the conversion from world positions and XYZW quaternions to local joint transforms. Preserve root travel exactly once. Exclude decorative links from the default export skeleton.
- Keep the current zero-based inclusive warning intervals. Define edit ranges as half-open and convert at the boundary. Use one shared time mapping for all performers in a formation. Preserve existing QA status, per-track pose and rig provenance, and warnings. A change in trajectory or timing invalidates affected measurements.
- Keep licensing evidence and motion decisions independent. A clean motion report cannot authorize distribution. Record the affected component and release target when blocking a package.

## v0.2 — motion quality

### Q1 · Reduce identity errors during crossings

Extend [detect.py](../../../scripts/detect.py) around the existing velocity, size and assignment costs. Compare the best and next viable assignments. In ambiguous intervals, resample more densely and match in both directions from clear frames. Use torso color histograms from OpenCV and normalized shoulder, hip and limb geometry only when visible. Freeze appearance updates while people overlap. Discard per-shot descriptors after processing.

Downweight color when clothing is similar or lighting changes. Reject inconsistent identity assignments, preserve explicit anchors and surface the exact disputed interval. Recompute crops and affected inference after identity edits. Validate all tracks together to avoid assigning the same person twice.

### Q2 · Agent-assisted review with bounded retries

Build on [quality.py](../../../scripts/quality.py), [review.py](../../../scripts/review.py) and existing retries. Produce a local review packet showing the source, projection, baseline when available and candidate at the same time. Include a second stage angle for depth and foot checks. Use a local deterministic evaluator and let the agent inspect flagged frames. Do not upload user frames or introduce a hosted inference API.

Propose at most two repair rounds per interval. Try denser observations or alternate crops first, then constrained interpolation only for short supported gaps. Protect manual coordinates. Score candidates with independent internal checks before the final reference comparison. Stop on no improvement, repeated hashes, new warnings or the retry cap. Retain before/after metrics, attempted changes and rejection reasons. A failed proposal must leave the approved motion intact.

### Q3 · Grounding and collision checks

Extend [constraints.py](../../../scripts/constraints.py) and [stage.py](../../../scripts/stage.py). Estimate support from height, speed, adjacent frames and contact duration. Add palm, knee and seated pelvis candidates to foot support. Distinguish floor support from a chair or unknown surface. Apply constrained joint adjustments with fixed lengths and entry/exit blending. Preserve jumps and intended hand contact. Flag ambiguous interactions between dancers for review.

Measure penetration depth, supported slip, lost support and joint direction change on the same intervals before and after correction. Require an actual improvement without a regression elsewhere. Dropping difficult support frames must never improve a score.

### Q4 · Explain uncertainty in the offline viewer

Extend [viewer.py](../../../scripts/viewer.py) and [viewer.js](../../../assets/viewer.js) with a per-person timeline, joint labels, text and color indicators, next/previous issue and seek-to-frame. Separate observed, interpolated, edited, missing and fallback samples. Show why a decision was made. A visibility value is not a calibrated probability. Embed only the compact report required for playback. Exclude private paths, reference labels and temporary crops. Keep existing license notices.

### Q5 · Inspect the actual target character

Add adapter-side checks after baking and after reimporting the intended delivery file. Sample evaluated skinned geometry at contacts, turns and warning frames. Inspect weight coverage, bounds, sole penetration and drift, abnormal deformation and persistent non-adjacent intersections. Use a broad phase before local triangle checks. Exclude adjacent surfaces and intentional contact. Include clothing in the evaluated set when present.

Store the inspected frame set, mesh identifiers, coverage and failure reasons separately from skeleton metrics. An absent mesh gets an explicit untested result. Block a broken target without discarding valid source motion. A motion-only file must be evaluated on a separate cleared test character before claiming character compatibility.

## v0.3 — reusable motion

### E1 · Portable motion archive

Create a motion-only directory with a JSON manifest and per-track NPZ arrays loaded with pickle disabled. Export the selected pose and rig lineage, timing, skeleton, support signals and QA summaries. Validate shapes, finite values, quaternion norms, hashes, matching IDs and known versions. Reject stale or mixed inputs. Keep source clips, audio, meshes, textures, weights, validation labels and machine paths outside the archive.

Add an offline import path that can drive another cleared character without source decoding, capture or pose inference. Existing `--resume` still requires the original video. The current [builder](../../../scripts/build.py) checks the pose digest and the viewer loads a source job. Add explicit archive readers for source-free work. Never forge a source file or bypass original-job checks.

### E2 · Non-destructive motion editing

Keep an ordered JSON edit list for trim, positive speed changes, left/right mirroring and loop count. Apply edits to a new revision. Mirror with a plane reflection, swap anatomical sides and conjugate rotations. Resample rotations on the shortest quaternion path, preserve root travel or select an explicit in-place mode, and test loop seams. Recompute velocities, contacts and affected QA. Default to motion only. Require a separately supplied and synchronized reference for any comparison render after editing.

### E3 · Native BVH writer

Implement an original writer in the MIT core using Python, NumPy and SciPy. Emit one file per actor from the anatomical hierarchy. Declare the axis conversion, centimeter scale, root channels, local rotation order, end sites and frame time. Unwrap Euler angles across frames. Retain stage offsets for a group and expose a distinct in-place option. Reconstruct forward kinematics from the serialized channels and verify independently in Blender. No copied exporter code or external SDK.

### E4 · Safer rig mapping

Keep Blender inspection and baking in [retarget.py](../../../scripts/retarget.py). Accept a neutral JSON skeleton description in the core. Rank original aliases, parent chains, rest directions and symmetry. Prioritize explicit mappings. Detect duplicate, missing, ambiguous or constrained bones before baking. Explain every match and export a reusable map bound to a skeleton fingerprint.

Test original fixtures with Mixamo-style prefixes, VRM humanoid roles and Unreal-style names. Avoid vendor meshes, copied presets and claims of full VRM, Rigify or engine support. Defer control-rig solving. Require a manual map on ambiguity.

### E5 · Optional FBX output

Extend the existing GLB-only adapter output validation with an explicit FBX path. Invoke the locally installed Blender exporter in the GPL adapter. Export the selected armature and baked animation only by default. Disable unrelated actions, extra leaf bones, animation simplification and embedded media. Verify frame zero, fractional rates, units, axes, root transforms and action count after fresh import. Never silently substitute GLB. Keep mesh-inclusive FBX out of this release.

## Outside this scope

No new pose engines, face or finger models, cloud services, camera reconstruction, multi-camera capture, crowd tracking, static auto-rigging, full browser editing or packaged desktop installers. Reopen the [licensing plan](../licensing.md) before changing those boundaries.
