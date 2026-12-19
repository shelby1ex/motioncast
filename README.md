# MotionCast

MotionCast is a native Rust port of the MOV2RIG video-to-rig pipeline: it turns a
recorded full-body video into a solved motion capture and a 3D robot rig, with
MediaPipe pose models running in-process through [`tract`](https://github.com/sonos/tract)
instead of Python LiteRT.

The original Python reference implementation is kept in `scripts/` for parity
checks and reference workflows.

## Status

This is an early, work-in-progress port.

### Implemented in Rust (`rust/motioncast-core`)

- `pose`: TFLite model rewriter plus MediaPipe `pose_detection.tflite` and
  `pose_landmark_full.tflite` runtime. The original models use TFLite ops that
  `tract` cannot load (`DEQUANTIZE`, `DENSIFY`, `RESIZE_BILINEAR`,
  `DEPTH_TO_SPACE`); `pose::rewrite_tflite` emits an equivalent new FlatBuffer
  that `tract` loads and runs. Model outputs match Python LiteRT reference
  dumps on zero and random inputs (see `rust/motioncast-core/tests/models.rs`).
- `filter`, `math`: 1D filters matching the SciPy defaults used by the pipeline
  and fixed-size math helpers.
- `solve`, `stage`, `robot`, `glb`: ports of the pose solver, shared-stage
  reconstruction, procedural robot mesh builder and GLB baker. These compile
  but have not yet been validated numerically against the Python reference.

### Not yet wired

- `media` (ffmpeg/ffprobe probing, normalization and frame streaming),
  `detect_stage` (people detection and tracking) and `capture_stage`
  (per-frame landmark capture and gap filling) are not yet ported.
- `motioncast-cli` currently exposes model rewriting only; pipeline subcommands
  are next.
- The NSH desktop app and viewer, final Windows packaging, and dependency notice
  updates for the Rust crates are still in progress.
- Deferred: motion QA/edits/formation, Blender custom-actor retargeting and MP4
  rendering.

## Layout

| Path | Contents |
| --- | --- |
| `rust/motioncast-core` | Core library: pose inference, filters, solver, robot mesh, GLB writer |
| `rust/motioncast-cli` | `motioncast` command-line interface |
| `scripts/` | Original Python MOV2RIG reference scripts |
| `assets/`, `docs/`, `references/` | Viewer template assets and project documentation |
| `tests/` | Python reference and licensing tests |

## Build and run

Requires a Rust toolchain (`cargo`).

```powershell
cd rust
cargo build --release -p motioncast-cli
.\target\release\motioncast.exe --version
.\target\release\motioncast.exe --help
```

Rewrite one of the MediaPipe pose models so it can be loaded by `tract`:

```powershell
.\target\release\motioncast.exe rewrite-model pose_detection.tflite pose_detection.rewritten.tflite
```

## Tests

```powershell
cd rust
cargo test -p motioncast-core
```

The model parity test needs local model weights and reference dumps, which are
not committed. Set `MOTIONCAST_MODELS_DIR` (containing `pose_detection.tflite`
and `pose_landmark_full.tflite`) and `MOTIONCAST_REF_DIR` (converted LiteRT
reference outputs) to enable it:

```powershell
$env:MOTIONCAST_MODELS_DIR = "path\to\models"
$env:MOTIONCAST_REF_DIR = "path\to\ref"
cargo test -p motioncast-core --test models -- --nocapture
```

From the repository root, the reference licensing checks run with:

```powershell
python -m unittest discover -s tests -p "test_licensing.py" -v
```

## Models and licensing

Model weights are not included in this repository. The Python setup downloads
the MediaPipe wheel separately; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for the component inventory and open model-distribution questions, and
[docs/licensing.md](docs/licensing.md) for the project licensing guide. The
project's own code is MIT-licensed ([LICENSE](LICENSE)); the Python Blender
adapter has separate GPL terms.
