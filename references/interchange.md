# Review, edit and reuse motion

In the [agent-first workflow](decisions.md), start with the motion the agent selected. Preserve that revision, apply edits to a copy and review the result on the intended character before delivery.

Run these examples outside the checkout with `S` set to its absolute path. Follow [setup](../README.md#quick-start) first. Use fresh directories for every revision. Keep source jobs, review sheets, models and motion archives private unless cleared for distribution.

## Choose what to reuse

For a validated archive, go directly to [export](#export-selected-motion). For supplied pose or rig arrays and local approval records, follow [agent review](decisions.md). The batch example below is optional. After export, pass the archive directory as `--origin` for replay and BVH inspection. Editing a revision never transfers a previous verdict.

## Review the source job

```bash
python "$S/scripts/run.py" dance.mp4 take --formation --retry --refine --format both
python "$S/scripts/review.py" take --packet --out sheets --limit 12
```

- The default capture path remains available. With `--refine`, detection also examines every frame. It compares forward and reverse assignments using torso color and visible segment ratios. Dense detection costs extra inference time. The dense proposal failed a crossing test, so only the standard anchors drive capture. Inspect `tracking.json` for disputed intervals, coarse fallback and the audit result. When the initial IDs agree, `anchors.proposal.json` is available for private inspection. Never apply it blindly.
- A resumed job reuses its original detections. Use a fresh job for a new identity audit. With manual anchors the automatic detector is skipped. On resume supply `--model` for alternate crops. Without that model, refinement can only propose local repairs.
- Read the private packet index. Each sheet compares the source crop, selected projection, optional baseline, proposed pose and two candidate rig angles. Pass `--baseline approved` to the packet command for the reference column. The candidate angles visualize the pose solve before final physical corrections. Review the actual delivery separately. Correct an anchor in a fresh job if the identity changes. For individual corrections, follow [capture and correction](capture.md).
- The local evaluator bounds each suspect joint interval to two proposed steps, alternate observation and supported interpolation. It protects manual coordinates. An agent inspects the packet and decides whether to rerun. No remote vision service is invoked. Without independent labels the standard repair remains selected. Compare with `--baseline approved --checks checks.json --strict` as described in [quality control](automation.md#compare-with-reviewed-work).
- Inspect `qa.json` for `standard_fallback`, `reasons`, `retries`, `discarded_support_trial`, support metrics and possible interactions. A rejected support trial keeps the standard correction. Floor estimates cover hands, knees, pelvis and feet. Uncertain seats and interactions need visual review. Contact checks do not solve cloth dynamics.
- In HTML choose a performer, enter a zero-based frame or jump between issues. The timeline distinguishes edits, inferred gaps, reference fallback and warnings. The source job has the richest diagnostics. The portable viewer shows retained review intervals and reconstructed motion alerts only.

## Package and edit

```bash
python "$S/scripts/motion.py" pack take motion-01
python "$S/scripts/motion.py" check motion-01
printf '%s\n' '[{"op":"trim","start":0,"end":60},{"op":"mirror"},{"op":"speed","factor":0.5},{"op":"loop","count":2}]' > changes.json
python "$S/scripts/motion.py" edit motion-01 motion-02 changes.json
python "$S/scripts/motion.py" check motion-02
```

The example needs at least 60 source frames. Edits apply in order to all tracks. Trim includes the start and excludes the end. Speed rounds the number of intervals to the nearest integer, with halves rounded up, and preserves endpoints. A loop shares one endpoint and accumulates horizontal travel. A mismatched seam needs inspection. Add `{"op":"in_place"}` to remove each performer's horizontal travel. This changes the formation.

Only packing needs the original job. Later steps use the manifest and one non-pickled NPZ per actor. The manifest records the rational clock, coordinate conventions, rig lineage, file hashes, support summaries, warnings and revision history. A hash detects accidental changes and cannot authenticate an author. Older reports lack per-actor digests. Recompute those jobs if prior file swaps are possible. For legacy jobs, `pack --model PATH` can record an operator-supplied digest. Save originals separately.

An edit remeasures motion and preserves prior warnings conservatively. It cannot recheck image fidelity without independent source evidence. No raw video, music, model weights or meshes are packaged. Motion and skeleton rights still require review.

## Export selected motion

```bash
python "$S/scripts/motion.py" bvh motion-02 bvh-out
python "$S/scripts/replay.py" motion-02 robots --format glb
python "$S/scripts/replay.py" motion-02 offline --format html --web web
python "$S/scripts/replay.py" motion-02 character --only A --actor A=hero.glb --auto-map --mesh-qa --format glb
python "$S/scripts/replay.py" motion-02 animation --only A --actor A=hero.glb --auto-map --format fbx
```

Use `--strict` on each command to block drafts. Rejected source jobs cannot be packed. Read `delivery.json` or `bvh.json` before distributing an export. Source-free playback is silent. Use the original pipeline for synchronized video and audio.

**BVH.** One 17-joint file per actor, centimeters, Y up, Z facing the camera, YZX rotation channels. The writer converts 29 part transforms to anatomical pivots and records fixed-offset fit loss separately from numeric round-trip error. Fit loss above 1 mm requires review. A reader may flag coincident pelvis/core and chest/neck pivots as zero length. Verify the resulting hierarchy. Import in Blender with scale 0.01, forward −Z, up Y, native rotation order and matching scene rate. Use `--in-place` only when intentionally removing travel.

**Custom rigs.** The Blender adapter accepts the same `--map`, `--bind` and `--rig` assignments as [the regular workflow](rig.md). Use `--auto-map` to rank names and verify hierarchy, side and geometry. The rest pose must face −Y with anatomical left at +X. A valid manual map takes precedence. Save the generated `A.map.json` for the same rig. Changed rest data invalidates its fingerprint. Rig naming conventions alone do not establish control-rig compatibility.

```bash
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P "$S/scripts/retarget.py" -- hero.glb --inspect --skeleton rest.json
python "$S/scripts/rigmap.py" rest.json > bones.json
```

**FBX.** Supply a skinned target or a static target and fitted bind guide for each selected performer. The adapter bakes and exports a single animated armature without mesh or media. It reimports and checks the clock and every bone at every sample. Blender 4.3 uses integer FPS when importing FBX key times. The report records the timestamp sampling step. Check import offsets in your application. No Unity, Unreal, Maya or other consumer certification is implied.

**Mesh review.** Add `--mesh-qa` to a custom actor run or replay. The adapter inspects evaluated skinned surfaces at selected frames before export and after GLB reimport. Check the per-file QA sidecar for floor penetration, potential slip, extreme area changes and overlap candidates. Intentional contact can trigger a warning. Fast events between samples can be missed. FBX only has a pre-export mesh report. Its reopened armature has no surface to inspect. A strict failed mesh check removes the failed file and preserves its diagnostic report.
