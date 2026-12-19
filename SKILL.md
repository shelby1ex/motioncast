---
name: mov2rig
description: Extract body motion from a source video, track one or more performers, retarget each track to a 3D character, and export an offline HTML viewer or an MP4. Use for video motion capture, dance tracking, skeleton overlays, character creation, humanoid rigging, motion transfer to GLB, glTF, FBX, BLEND or OBJ assets, and synchronized comparisons of the source and animated characters.
---

# MOV2RIG

Follow MOV2RIG’s **agent-first** approach. Let the user’s brief guide your decisions. Inspect the footage, choose the tools, accept or reject proposed corrections and verify the delivered files yourself. The [four-performer demo](README.md) used **GPT Astra 6.3**. Use the same review process with other agents.

Preserve the timing and the visible motion of each performer. Keep a separate track per person and use one frame clock for every output. For a production request, create and reopen the actual deliverables. For a feasibility question, answer within the requested scope.

## Establish the inputs

1. Locate the requested source video and check that it decodes. A previous job can resume from its preserved source. Use screenshots for framing and character design only. If the video is missing, request it before extracting motion. If only a composite survives, identify its source region and any covered pixels.
2. Identify the performers, model, layout, audio, time range and output formats. Follow explicit assignments. Otherwise use the main performer or, for a group, assign A, B, C and D from left to right in the first clear frame. Keep those identities when people cross. Exclude spectators. Ask a question only when a choice would materially change the result.
3. Inspect a supplied model before choosing a rig. If the user describes a custom character, build it to that brief. Use the procedural robots when the design is open. Default to MP4 for playback and HTML for interactive inspection. Reuse the same solved motion when both are requested.
4. Set `S` to the absolute directory containing this file and `INPUT` to the absolute source path. Run commands from a fresh job directory outside the skill. The examples use `take` for the processing directory. Preserve the input files and work on copies. Process media locally unless the user authorizes an external service.

## Choose the smallest useful route

Inspect the source, identity cues, cuts, contacts and timing first. Preserve the user's casting and visual choices. Use independent methods when a helper loses detail. Compare movement at normal speed, then scrub difficult intervals and unflagged controls. Keep raw evidence, agent edits, alternatives and accepted revisions separate.

- For an existing 2D pose NPZ and explicit hide/set corrections, use `python "$S/scripts/edits.py" input.npz changes.json result.npz`. The command reopens the new file and preserves untouched samples. Use [capture and correction](references/capture.md) for coordinates. Keep this as a new pose revision. Rebuild dependent rigs before reuse.
- For an existing motion archive use [source-free replay](references/interchange.md) to convert or retarget. Skip capture entirely.
- For a new capture, choose anchors, request proposals only where useful and inspect the actual target mesh. Follow [agent review](references/decisions.md) for interval decisions and file approval.

## Run and compare

Use [Tracking, spatial motion and quality control](references/automation.md) for a continuous shot. Use the batch command below for a comparison draft when automatic processing is useful. For interval control, use [staged review](references/decisions.md#inspect-and-choose-intervals). Choose the strongest result after comparing the source and the actual delivery.

```bash
python "$S/scripts/run.py" "$INPUT" take --model "$POSE_MODEL" --formation --retry --format both --web web
```

- Keep the first clear left-to-right IDs through every crossing. Read `tracking.json` and `qa.json`, then inspect the actual overlap and contact frames. For cuts or changing casts, split the footage first.
- Use `--actor A=hero.glb` to bind a supplied character to a track. Omit `--formation` for fixed lanes. Use `--format qa` for analysis and `--strict` to stop on unresolved warnings.
- When prior reviewed work exists, use a separate job and supply `--baseline approved --checks checks.json --strict`. Keep validation points independent. Reject inferior proposals, keep the previous track and state which result won. An internal consistency check alone cannot establish parity with an agent.
- Inspect every draft. Fix the cause of a review flag before treating the output as finished. Preserve accepted work, suppress private footage from public examples, and never publish job files by default.

## 1. Extract and check each track

Read [Capture and correction](references/capture.md) for setup, pose model selection and the anchor format. Compare the original and normalized timelines. Check rotation, camera movement, shot boundaries and full-body visibility.

```bash
python "$S/scripts/source.py" "$INPUT" take
# Inspect take/sheet.jpg and full-resolution frames, then write anchors.json.
python "$S/scripts/capture.py" take anchors.json --model "$POSE_MODEL" --mirror
python "$S/scripts/overlay.py" take
python "$S/scripts/review.py" take --out review-01
```

Inspect `take/gaps.json` and the paired frames in `review-01`. Scrub `take/overlay.mp4` at crossings, turns and fast hand or foot movements. Correct the crop anchors if a track changes identity. Correct individual joints if the person is right but a limb jumps. Never duplicate a track to simulate independent performers. If the user only wants skeleton data or an overlay, validate and deliver those outputs here.

## 2. Solve motion and animate the character

Read [Rigging and retargeting](references/rig.md). Check proportions, rest pose and ground contact before applying motion.

```bash
python "$S/scripts/solve.py" take
# Run this step for the built-in robots when a GLB or viewer is needed.
python "$S/scripts/build.py" take
```

- The default solver favors frontal, full-body motion in separate lanes. For horizontal travel, compensate for camera movement and evaluate `--travel`. Use `--formation` for shared stage positions, unwrapped turns and short jumps. Inspect long occlusions manually.
- The built-in robot has 29 rigid parts. For a deforming character, use the Blender workflow. Inspect a supplied rig with `retarget.py` and `--inspect`. For a bare mesh, fit a joint guide before binding. Resolve unsupported rig constraints or report the exact limitation. Keep the user's chosen model unless they approve a substitution.
- Check the hands, elbows, knees, toes and intersections with the head from the front and from an oblique or side view. Treat hidden depth, finger curl, gaze and ambiguous contacts as estimates.

## 3. Export and verify

Read [Rendering and delivery](references/export.md) for the dependencies, commands and recovery steps for the chosen format.

- **HTML** embeds the animated GLBs and the viewer. Test offline loading, playback speed, seeking back from the last frame, orbit and reset.
- **MP4** can render the default robots directly via `native.py`. For custom models or a camera that matches the HTML, run `viewer.py` followed by `movie.py`. Use `--layout below --reference source` for robots under the footage. Use `--reference overlay` to include skeletons on the footage. When replacing an existing lower panel, start from the source region so the old panel does not appear twice.
- Check a short sample and critical poses before rendering the full requested range. Decode the finished file. Compare frame count, beats, track identity, framing and the audio tail against the source. If a check fails, rerun from the first incorrect stage.
- For runner, replay and BVH outputs, record [the file decision](references/decisions.md#approve-the-inspected-export) after inspection. Treat unreviewed, stale or conflicting results as drafts. Keep reviewer notes private.
- Deliver the requested files with a brief note on track assignments, model choice and any remaining discrepancies. A single view cannot establish exact 3D coordinates for hidden joints.
