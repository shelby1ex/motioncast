# Capture and correction

In the [agent-first workflow](decisions.md), inspect the footage before choosing an estimator. Decide who to track and verify identities on both sides of each crossing. Reuse reliable landmarks when a fresh estimate loses detail.

## Prepare the pose estimator

Decode the footage and estimate poses locally. Check the available tools first. Install missing packages in an isolated environment. The examples use Linux x86-64, Python 3.12 and FFmpeg with libx264 and AAC. Set `S` to the directory containing `SKILL.md` and `INPUT` to the source video. Run the commands in a separate job directory.

```bash
ffmpeg -version
ffprobe -version
python -c 'import cv2, numpy, scipy, ai_edge_litert'
```

If the environment needs the Python packages and pose model, prepare them with the following commands.

```bash
python -m pip install numpy scipy opencv-python-headless ai-edge-litert
mkdir -p deps
python -m pip download --only-binary=:all: --no-deps --dest deps mediapipe==0.10.21
POSE_MODEL="$(find deps -name 'mediapipe-0.10.21-*.whl' -print -quit)"
test -f "$POSE_MODEL"
```

An existing compatible wheel or `pose_landmark_full.tflite` also works. Set `POSE_MODEL` to that file. The script reads the landmark model directly from the wheel, so installing MediaPipe is optional. It expects a single-person model with float32 RGB input of shape `[1,256,256,3]` and output tensors with 195, 117 and 1 elements. A detector, a quantized model or a `.task` bundle has a different interface. Keep model weights out of deliverables. If a wheel is unavailable, use a compatible interpreter or convert another estimator's output to the data format below.

## Establish one timeline

```bash
python "$S/scripts/source.py" "$INPUT" take
```

- Use an empty output directory. The script applies display rotation, makes square pixels and writes a constant-frame-rate `source.mp4`, `take.json` and `sheet.jpg`. It leaves the input untouched. Conflicting or invalid source rates default to 30 fps. Override the rate deliberately for high-speed or broadcast material, such as `--fps 60000/1001`.
- For variable frame rates, match source presentation times. Original frame numbers can differ from the normalized indices. With `frames = N` and `rate = F` from `take.json`, frame `i` occurs at `i/F`. The last animation key falls at `(N-1)/F` and the video ends at `N/F`.
- Preserve the original audio offset, then pad or trim the tail to the frame count. Check beats near the start, middle and end. Keep silent footage silent.
- Mark cuts, fades, entrances, exits and split screens. Track shots separately and rejoin them in timeline order. Leave a missing performer's motion unresolved until the person is visible again. If the only input is a composite, measure the source rectangle and use FFmpeg's `crop=w:h:x:y` on an analysis copy. Report any occluded pixels that cannot be recovered.

## Generate a first track automatically

For a continuous shot with one to four people, run the following commands after preparing the source. Check the detections and gaps before rendering. Use [the full run](automation.md) to retry suspect joints and compare against previous work.

```bash
python "$S/scripts/detect.py" take --model "$POSE_MODEL"
python "$S/scripts/capture.py" take take/anchors.auto.json --model "$POSE_MODEL"
```

## Keep the same ID through a crossing

Use `sheet.jpg` to locate important frames. Within each tile, exclude the 26-pixel caption at the bottom. Multiply the tile-local x and y coordinates by `width/tile_px[0]` and `height/tile_px[1]` respectively. Inspect full-size frames to refine the anchors. Replace the sample indices with valid frames for the current job.

```bash
ffmpeg -v error -i take/source.mp4 -vf "select='eq(n,0)+eq(n,24)'" -fps_mode vfr inspect-%02d.png
```

Create `anchors.json`. Each row holds `[zero-based frame, pelvis center x, pelvis center y, standing height]` in upright `source.mp4` pixels, measured from the upper left. Keep standing height stable when a performer crouches at the same distance from the camera. Measure fresh values for every clip. This illustrative example covers 48 frames.

```json
{
  "A": [[0, 240, 351, 492], [21, 274, 366, 490], [47, 342, 359, 493]],
  "B": [[0, 735, 353, 482], [47, 672, 358, 485]]
}
```

1. Include only the requested people. Use increasing frame indices for each ID. One row can work for a stationary performer. The script interpolates between anchors and holds the nearest value outside the keyed range. The crop is a square with side length 1.24 times the standing height. Add anchors for movement and changes in distance.
2. Compare clothing, shoes and limb trajectories on both sides of a crossing. Add an anchor every two to five frames in ambiguous passages. Sorting by horizontal position on every frame will swap identities. For crowded footage, supplement the crop estimator with a multi-person detector. Assign detections one-to-one using predicted hip velocity, shoulder and hip distances, and appearance. Compare forward and backward assignments at the crossing.
3. Run the extraction and review commands. The `--mirror` option estimates a second pose from a flipped crop, restores image coordinates and swaps anatomical sides back before combining the estimates. If the two points disagree by more than 9% of standing height, the higher-confidence estimate wins with a confidence penalty. The output keeps the original orientation.
4. Check that shoulders, pelvis, wrists and ankles stay on the same person. If the model follows a bystander, revise the crop and rerun inference. Cross-check repeated failures with another pose estimator.

```bash
python "$S/scripts/capture.py" take anchors.json --model "$POSE_MODEL" --mirror
python "$S/scripts/overlay.py" take
python "$S/scripts/review.py" take --out review-01
```

## Review uncertain intervals

Run `review.py` after rebuilding the overlay. It groups overlapping gaps by performer and shows up to 12 of the longest intervals lasting at least 0.15 seconds. Use a new output directory and `--min-seconds 0 --limit 30` to include short gaps. A clean report can still miss swapped limbs or a confident identity error.

- Each column pairs the original crop above the skeleton overlay at the same time. Read the frames before, at the start, near the middle, at the end and after the gap. Yellow captions mark the interval under review.
- In `index.json`, `missing` lists affected joint indices. For a point `(u, v)` within a 300 by 300 tile, compute `source_origin + (u, v) * px_per_tile_pixel` using that column's values. Exclude the 34-pixel title strip. Confirm the point at full resolution.
- When a hand disappears behind the waist, use the elbow direction and the last and next visible positions to constrain arm length and depth. Keep it separate from the other hand. Anchor the first frame where the wrist reappears.

## Read the data and correct errors

`raw.npz` stores predictions. `pose.npz` stores the selected landmarks. Batch capture smooths them. [Agent review](decisions.md) can leave temporal smoothing as an optional proposal. In `pose[T,P,33,4]`, the last axis holds x and y in pixels, pelvis-relative depth in estimated meters toward the camera, and confidence. `ids` stores track order, `boxes[T,P,3]` stores center and height, and `source` holds the normalized video's SHA-256. Match these names, axes, units and anatomical sides when using a different estimator. Document any synthesized depth from 2D observations.

| Landmarks | Performer's left / right |
| --- | --- |
| Nose, eyes, ears | 0, 2/5, 7/8 |
| Shoulders, elbows, wrists | 11/12, 13/14, 15/16 |
| Pinky, index finger, thumb | 17/18, 19/20, 21/22 |
| Hips, knees, ankles | 23/24, 25/26, 27/28 |
| Heels, toes | 29/30, 31/32 |

The filter rejects confidence below 0.32, points outside the image and abrupt single-frame reversals. `gaps.json` records inclusive ranges for major joints. Interpolated points retain zero confidence and appear as filled markers at major joints. The filter holds the nearest valid endpoint, linearly interpolates interior gaps and smooths depth more heavily than x and y. If quick beats disappear, narrow the filter only for the affected joints.

Review gaps over 0.15 seconds, landings, hands near the face and rapid turns against adjacent source frames. If a required joint is rarely observed, isolate the affected shot and rerun inference or correct individual frames. Avoid accepting long interpolations without visual evidence.

In `edits.json`, `hide` invalidates an entire track over an inclusive interval when the estimator locks onto the wrong person. Each `set` entry supplies `[ID, frame, joint, x, y, z]` at confidence 1 before filtering. For an isolated wrist error, set only the wrist. Estimate depth from nearby reliable frames and occlusion order.

```json
{"hide":[["B",17,19]],"set":[["B",18,15,641,231,0.16]]}
```

```bash
python "$S/scripts/capture.py" take anchors.json --reuse --edits edits.json
python "$S/scripts/overlay.py" take
python "$S/scripts/review.py" take --out review-02
python "$S/scripts/solve.py" take
```

Use `--reuse` only with the same source, crops, model and flip settings. Include all prior edits because each pass starts from the raw estimates. When any inference setting changes, remove `--reuse` and specify `--model` plus the intended options. After a pose change, regenerate the solved motion, animated assets and final exports.
