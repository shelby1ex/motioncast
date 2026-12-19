# Tracking, spatial motion and quality control

In MOV2RIG’s [agent-first workflow](decisions.md), the agent chooses which stages to run. Treat batch output as a draft. Compare it with the source and keep the agent’s independent solution wherever it preserves motion more faithfully.

Use this path for a continuous shot with one to four visible performers. Keep the source, model weights, captures, labels, renders and the approved job in private working directories outside the repository. Never substitute a reference screenshot for the source clip.

For local comparison packets, identity audits, motion archives, editing, source-free playback, advanced mapping and BVH or FBX delivery, follow [Review, edit and reuse motion](interchange.md). Keep `--refine` opt-in. Never count an automatic fallback as an accuracy improvement.

## Choose a route

Use [agent review](decisions.md) to protect edits, retain supplied tracks and select pose and rig proposals by interval. The following commands describe the automatic batch path. Keep an independent solution when it better matches the source.

## Run one take

Follow the [capture setup](capture.md) for Python, FFmpeg and the MediaPipe 0.10.21 wheel. Install the renderer dependencies in the [export guide](export.md). Set `S` to the directory containing the instructions, `INPUT` to the video and `POSE_MODEL` to the local wheel.

```bash
python "$S/scripts/run.py" "$INPUT" take --model "$POSE_MODEL" \
  --formation --retry --format both --web web --reference overlay
```

The default delivers an MP4 with the overlay above the robots. Use `--layout solo` to omit the comparison or `--reference source` for unmarked footage. Use `--layout right` to place the stage beside the footage in MP4. HTML uses a responsive stacked view. Run `--format qa` for analysis without a renderer, or `--format html` for an offline viewer. `--web` points to an npm prefix containing Three.js and esbuild. Set `MOV2RIG_MODEL` or place a matching wheel under `deps/` to omit `--model`. With individual TFLite files, pass the landmark model via `--model` and the 224-pixel pose detector via `--detector`.

### Use a supplied character

Inspect the character as described in [Rigging and retargeting](rig.md). Assign one asset per ID. Unassigned tracks use robots. Use `--only` to omit unwanted performers. Use a machine with Blender, Node, Three.js and esbuild. Custom MP4 also needs Playwright and Chromium.

```bash
python "$S/scripts/run.py" "$INPUT" custom --model "$POSE_MODEL" \
  --actor A=hero.glb --actor B=dancer.blend --rig B=Armature \
  --only A B --web web --formation --format html
```

Pass `--map A=bones.json` for nonstandard bone names or `--bind A=guide.json` with a fitted guide for a static mesh. Check torso rotation, scale, sole height and elbows on the actual mesh. The automatic physical checks measure the intermediate humanoid. They cannot certify a custom skin or garment.

## Track and correct

1. Verify `sheet.jpg` and `take.json`. Split cuts, changing casts and entrances into separate jobs. Stabilize pans and zooms before reconstructing travel. The stage solver assumes a stationary camera.
2. Inspect `anchors.auto.json` and `tracking.json`. Detection uses the full image and overlapping tiles in wide shots. A confidence vote estimates the persistent count. The first clear frame assigns IDs left to right. Velocity, displacement, scale and one-to-one assignment propagate identities forward and backward from that frame. Missing detections are interpolated for cropping. Long gaps and matching bodies require inspection.
3. Check the frames immediately before and after each crossing. Compare clothing, body scale and the leading foot. Two people with similar appearance, mirrors or a stationary spectator can confuse detection. Use `--count 4` for a known cast size. Supply `--anchors anchors.json` to bypass automatic tracking. Changed crops require fresh inference.
4. Use `--mirror` to ensemble every estimate. Use `--retry` for a second, shifted and mirrored crop at suspect joints. Reject a retry if the pelvis is off the intended track or the joint lacks confidence or temporal support. Preserve explicit edits. A short interpolated repair must lower local acceleration at both boundaries taken together. Never raise its visibility. Long unsupported spans stay flagged.
5. Use `--formation` for a shared stage. A common pixel scale preserves horizontal order. Apparent size and a filtered floor estimate suggest depth. The solver separates overlapping roots, unwraps signed shoulder and hip axes, and requires simultaneous changes in support and pelvis height for an airborne candidate. Inspect turn direction, takeoff and landing in profile. A single lens cannot recover hidden limbs, true depth or the exact turn count through an occlusion. Omit the flag for fixed lanes.
6. Inspect `qa.json` and the overlay at all flagged intervals. Frame ranges are inclusive and zero-based. The solver tries axial correction, arm clearance against torso and head ellipsoids, a padded retry, and two-axis sole locking with knee reconstruction. It remeasures each trial. A correction must improve a metric and preserve the others within a numerical tolerance of 0.001 in their reported units. Look for mesh intersections between joints even when the proxy checks pass.

## Compare with reviewed work

Keep the already reviewed job read-only. It needs the aligned `pose.npz` and one `ID.npz` per performer from the same normalized source. Use matching track names and order. The archives must retain their source digest, rate and pose binding. A previous stage job requires `--formation`. A rendered video alone cannot supply these checks.

Before running, mark independently visible landmarks on the original frames. In `checks.json`, set `source` to the normalized SHA-256 from `take.json`. Each point is `[frame, ID, MediaPipe index, x, y]` in upright source pixels. Cover start, end, crossings, fast hands and feet. Omit invisible joints. Keep these labels out of capture, fitting and correction. This fragment illustrates the format.

```json
{"source":"REPLACE_WITH_NORMALIZED_SHA256","points":[[8,"A",15,310,203],[8,"B",27,627,543]]}
```

```bash
python "$S/scripts/run.py" "$INPUT" comparison --model "$POSE_MODEL" \
  --baseline approved --checks checks.json --formation --retry --strict
```

- With a baseline, an automatic track must have at least 12 distinct checks over three or more frames. Mean error, p95, every sampled joint mean and PCK at 5% of approved standing height must match or improve. Reject unresolved intervals or any of the 13 main joints diverging over 10% of height from the reviewed track. Keep the entire approved track on failure to avoid splicing incompatible poses. Without labels the approved 2D track wins.
- Compare each new 3D solve with the reviewed rig on the same stage. Check projected limb directions, average sole drift during inferred support, torso and helmet alerts, sudden rotations, ground penetration and bone-length variation. Check the final motion against the untouched rig too. A final regression blocks export even without `--strict`. A source or pose mismatch stops the run.
- Without a baseline, describe the result as internally checked. Keep estimates distinct from measured accuracy. `review` produces clearly named drafts. `--strict` stops on unresolved warnings. `checked` indicates the configured checks ran successfully. Always inspect the visuals.

## Resume and deliver

Use a new export path on every revision. Use `--fork NEW_JOB` to preserve a completed export, active edits or an agent job. Reapply the baseline and any rig inputs. Use the full replacement edit list when revising previous changes. Reuse only the original raw inference with the same video, frame rate and anchors. Omit `--mirror` and `--detector` when resuming. Reapply the baseline and check points on every comparison.

```bash
python "$S/scripts/run.py" "$INPUT" take --resume --fork take-02 --edits edits.json \
  --formation --format html --web web --out revision-02
```

A job contains the unmodified `raw.npz`, the initial processed `candidate.npz`, selected `pose.npz`, solved tracks, and a QA report. Keep the accepted job intact for future comparisons. By default, `output/` contains `motion.html`, `motion.mp4` or their `review` equivalents and the report. Decode the entire MP4. Test playback, seeking, orbit and reset offline. Verify screen order and the first and last audio beats. Share only requested outputs. A comparison HTML embeds the footage.
