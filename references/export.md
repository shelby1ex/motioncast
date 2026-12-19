# Rendering and delivery

In the [agent-first workflow](decisions.md), the agent opens the actual export and compares it with the source before approval. A `checked` status records technical checks only.

When using the individual commands after a shared stage solve, add `--formation` to `viewer.py` so it preserves world placement. The native renderer reads the layout from the motion archives. The [single-command workflow](automation.md) carries the flag through all stages.

## Choose an output path

| Request | Run in order |
| --- | --- |
| MP4 of built-in robots | `solve.py`, then `native.py` |
| Interactive HTML with orbit controls | `build.py` or a Blender bake, then `viewer.py` |
| MP4 of a custom character or the same camera as the viewer | Animated GLB, `viewer.py`, then `movie.py` |
| Skeletons on the footage | `overlay.py` produces `take/overlay.mp4` |

Run commands from the job directory with `S` set to the skill root. Use fresh output paths. Choose valid frame numbers for the actual take. Use `--reference source` for normalized footage or `--reference overlay` for the previously generated skeleton overlay. The MP4 takes audio once from the reference.

| MP4 layout | Placement |
| --- | --- |
| `--layout solo` | 3D stage only |
| `--layout below` | Source above the 3D stage |
| `--layout right` | Source to the left of the 3D stage |

## Render the built-in robots directly

This path requires ModernGL and an EGL context with OpenGL 3.3. Install the Python module with `python -m pip install moderngl` if needed. Try software rendering through Mesa EGL on a CPU host. If EGL is unavailable, build the GLBs and use the browser path.

```bash
python "$S/scripts/native.py" take --width 720 --ss 1 --samples 0 12 24 --out look
python "$S/scripts/native.py" take --width 1600 --ss 2 --layout below --reference source --out dance.mp4
```

- Select one to four tracks. `--only A C` sets the selection and rendering order. Give `--width` an even pixel count. Stage height in pixels is approximately `width * height / (pitch * actor_count)`. The defaults `--height 2.05` and `--pitch 1.72` use scene units. Increase height for clipped heads or feet and increase pitch when arms overlap.
- Use `--ss 1` for a preview. Raise it to 2 or 3 if edge quality warrants the extra rendering time. `--blink` adds an optional expression. Enable it only if requested.
- Stacking preserves the source aspect ratio and adds the scaled source height or width to the stage dimensions. Reframe the camera first if excessive space makes the characters too small. For an exact delivery resolution, scale and pad the finished composite.

## Build an offline HTML viewer

Building the viewer requires Node.js, npm, Three.js and esbuild. If the packages are already available, pass the parent directory of `node_modules` to `--web`. Otherwise install them in the job directory.

```bash
npm install --prefix web --ignore-scripts --no-audit --no-fund three@0.173.0 esbuild@0.25.0
python "$S/scripts/viewer.py" take take/A.glb take/B.glb --web web --compare source --out dance.html
```

Pass the actual GLB files in display order, one per performer. Each must contain one baked animation clip and embedded resources. Decode unsupported compressed assets such as Draco or KTX2 before re-export. Verify the track identity and duration against the current take. Equal clip lengths alone cannot identify the correct performance.

| HTML option | Embedded media |
| --- | --- |
| `--compare source` | Normalized video with its audio |
| `--compare overlay` | Skeleton overlay with its audio |
| No comparison option | Source audio if present |
| `--mute` alone | 3D only, with no source video or audio |

A recipient can extract embedded media from the HTML. Respect the requested scope for source inclusion. For large files, reduce texture resolution and media bitrate first. If external resources become necessary, bundle them with a local viewer, document how to open it and disclose the change from single-file delivery.

Test in a WebGL2 browser with networking disabled. Open the file directly. Check actor count, initial pose, play, pause, 0.5x and 1x speeds, last-to-middle-to-first seeking, orbit, zoom, reset and resizing. During comparison playback, compare `video.currentTime * mov2rig.rate` with the frame shown by `#position`. A slow browser may lag during playback. Verify exact poses by seeking while paused.

For a blank stage, inspect the browser console and `window.m2rError`. Separate media codec issues from WebGL initialization failures. For trusted local renders in headless Chromium, software rendering can use `--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader`.

## Render an MP4 from the viewer

Install Playwright with `python -m pip install playwright`. Point `--chromium` at a local Chromium executable or run `python -m playwright install chromium`. Only use a locally built, verified viewer. `movie.py` sets the viewer time to `i/F` for each frame and sends canvas images to FFmpeg. This avoids capturing real-time playback delays. Preview images show the 3D stage alone.

```bash
python "$S/scripts/movie.py" take dance.html --size 640 360 --preview --at 12 25 --out frames
python "$S/scripts/movie.py" take dance.html --size 1280 720 --layout below --reference source --out dance.mp4
```

The `--size` dimensions apply to the 3D stage. Choose the MP4 composition and reference independently of the HTML comparison setting. Even when the HTML uses `--mute`, the MP4 inherits the reference audio by default. For silent delivery, remove the audio with FFmpeg's `-an` option.

The native and browser renderers have different lighting and camera setups. Use the viewer path for both formats when matching appearance matters. For long jobs, validate small samples first. If a browser is too slow, render the same poses as an image sequence in Blender, then encode using the exact rational source rate as FFmpeg's `-framerate`.

To deliver a 1920 by 1080 frame while preserving the aspect ratio, scale and pad once.

```bash
ffmpeg -n -i dance.mp4 \
  -vf "scale=1920:1080:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1" \
  -c:v libx264 -pix_fmt yuv420p -crf 16 -c:a copy -movflags +faststart delivery.mp4
```

## Check the delivery

```bash
ffprobe -v error -count_frames -show_entries stream=index,codec_type,codec_name,width,height,pix_fmt,start_time,duration,avg_frame_rate,nb_read_frames -of json dance.mp4
ffmpeg -v error -xerror -i dance.mp4 -f null -
```

1. Compare the decoded frame count, frame rate, duration and audio presence against `take.json`. Aim for audio and video boundaries within one frame or one AAC packet, whichever is longer. An AAC packet at 48 kHz typically spans about 21 ms. Check start offsets for a constant error and rates for increasing drift.
2. Compare the first, middle and last frames as well as crossings, tracking gaps, the fastest hand motion, foot strikes and the highest head position. Use both paused and slow playback. For different proportions, compare wrist and ankle direction and timing relative to the pelvis. If separate dancers move identically, check IDs and GLB input order.
3. Reopen the final files after all corrections. Keep incomplete renders and review samples separate. If an export fails after recovery attempts, identify the failed stage and distinguish it from any verified deliverables.
