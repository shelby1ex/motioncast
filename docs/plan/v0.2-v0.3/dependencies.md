# Technology and license review

[Combined plan](index.md) · [Project terms](../../licensing.md) · [Third-party inventory](../../../THIRD_PARTY_NOTICES.md)

Reviewed on 14 December 2026 for a source release with user-installed tools. The versions below identify evidence from one Linux x86-64 environment. They do not change installation requirements or approve other platforms. No dependency, model or executable is added by this plan.

## Release decisions

| Path | Development decision | Commercial use and distribution boundary |
| --- | --- | --- |
| Q1–Q4, E1–E4 original core code | Proceed with synthetic clips, observations, rigs and authorized data. Use local CPU processing. | [MIT](../../../LICENSE) for original code. Preserve notices on software copies. Ship no third-party binaries. |
| Q5, E4 Blender inspection, E5 | Proceed inside the existing [GPL adapter](../../../scripts/retarget.py). Test through files and a separate Blender process. | Commercial use permitted under [GPL-3.0-or-later](../../../LICENSES/GPL-3.0-or-later.txt). Keep license, notices, change dates and corresponding source obligations. Review any tighter integration separately. |
| Automatic inference | Reuse the current interface only. Tests can inject observations without loading weights. | The exact commercial model decision remains open. No weights in Git, installers, examples or viewer files. A user-supplied file needs its own review. |
| Browser delivery | Use the existing local build. Extend the viewer with original JavaScript and CSS. | Distribute only cleared payloads and retain applicable notices in the final HTML. A private review viewer may contain extractable inputs. |
| Public fixtures and marketing | Generate original test skeletons, simple meshes, timestamps and joint trajectories. | Review fixture provenance. Exclude private recordings, sample robot artwork, screenshots, the icon and vendor characters until separately cleared. |
| Binary distribution | Out of scope for both versions. | Reassess all wheels, transitive libraries, browsers, codecs, drivers, containers and source obligations before packaging. |

## Evidence by component

| Component inspected or referenced | Planned use | Evidence and required handling |
| --- | --- | --- |
| [Python 3.12](https://docs.python.org/3.12/license.html), observed 3.12.16 | Archive manifests, hashes, rational timing, command dispatch and BVH serialization | Use the installed interpreter and standard library. Review PSF and bundled notices if shipping an interpreter. |
| [NumPy 2.3.5](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt) and [SciPy 1.15.3](https://github.com/scipy/scipy/blob/v1.15.3/LICENSE.txt) | Assignment, vector math, filtering, rotation interpolation and forward kinematics | BSD-3-Clause project terms. Retain notices and disclaimers when applicable. Installed distributions also list OpenBLAS, LAPACK and runtime components. Recheck actual binary contents before packaging. |
| [opencv-python-headless 4.11.0.86](https://pypi.org/project/opencv-python-headless/4.11.0.86/) | Crop sampling, color histograms, masks and comparison frames | The installed [wrapper](https://github.com/opencv/opencv-python/blob/86/LICENSE.txt) has MIT terms. The [third-party notice](https://github.com/opencv/opencv-python/blob/86/LICENSE-3RD-PARTY.txt) includes Apache-2.0 OpenCV and FFmpeg. Keep local. The wrapper license cannot clear the wheel by itself. |
| [MediaPipe 0.10.21](https://pypi.org/project/mediapipe/0.10.21/) and [LiteRT 2.4.1](https://pypi.org/project/ai-edge-litert/2.4.1/) | Existing pose detector and landmark interface | Both inspected wheels include Apache-2.0 texts. The MediaPipe text also contains a Lucent notice for specific UTF utilities. Preserve applicable terms under [Apache section 4](https://www.apache.org/licenses/LICENSE-2.0) on redistribution. LiteRT was inspected as an archive only. No compatibility upgrade is proposed. |
| [Three.js r173](https://github.com/mrdoob/three.js/blob/r173/LICENSE), OrbitControls, GLTFLoader and [esbuild 0.25.0](https://github.com/evanw/esbuild/blob/v0.25.0/LICENSE.md) | Offline QA timeline and existing bundling | MIT project licenses. The viewer ships bundled JavaScript. Verify actual modules and inline notices after minification, including Three.js and MOV2RIG. esbuild is a local build tool. |
| [Blender 4.3.2](https://www.blender.org/about/license/) | Evaluated mesh checks, rig inspection, FBX writer and independent BVH reader | The installed build registered FBX export, FBX import and BVH import operators. Availability alone does not establish fidelity. Keep all Blender API calls in the GPL adapter under the [project policy](../../licensing.md). Do not copy Blender export code into MIT modules or add an Autodesk SDK. |
| [FFmpeg](https://ffmpeg.org/legal.html) and ffprobe | Existing playback and comparison renders | Local FFmpeg 7.1.6 build reports both `--enable-gpl` and `--enable-libx264`. Exclude binaries from release. Check codec, build and source obligations if distribution changes. |
| Existing ModernGL, glcontext, EGL, Playwright and Chromium paths | Optional existing robot or browser rendering | No new integration. Keep user-installed and outside packages. Browser recording is unnecessary for motion-only exports. Review exact builds before expanding distribution. |

## Model identity and remaining evidence

The audit downloaded two wheels without installing or executing them. Both extracted TFLite digests matched the MediaPipe v0.10.21 build manifest. The linked records establish which files were inspected. They cannot by themselves resolve terms for all model uses.

| Artifact | SHA-256 |
| --- | --- |
| `mediapipe-0.10.21-cp312-cp312-manylinux_2_28_x86_64.whl` | `956eb1ebc275c629e61b085b2cab89c3a5b9e93bad1bb107348d98dafb5a4bb5` |
| [pose_detection.tflite](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/third_party/external_files.bzl#L1171-L1175) | `9ba9dd3d42efaaba86b4ff0122b06f29c4122e756b329d89dca1e297fd8f866c` |
| [pose_landmark_full.tflite](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/third_party/external_files.bzl#L1201-L1205) | `e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f` |
| `ai_edge_litert-2.4.1-cp312-cp312-manylinux_2_27_x86_64.whl` | `45c2ca46719a26dd4ead7910362053567c29ad86ec4152efcb97eb066477a1bc` |

Before clearing a commercial inference configuration, the maintainer should record the exact terms covering each digest, intended use, output restrictions, redistribution decision, reviewer and date. The [BlazePose GHUM card](https://developers.google.com/ml-kit/images/vision/pose-detection/pose_model_card.pdf) lists Apache-2.0. Confirm its scope for the landmark binary and obtain detector-specific coverage separately. Reopen review for changed hashes or privately supplied models. Keep new commercial claims and packaged weights on hold while evidence is unresolved.

## Alternatives intentionally excluded

- Use short-lived color and geometry descriptors instead of a new re-identification network, face embeddings or an external recognition service. Do not retain identity profiles across videos.
- Keep review local. No hosted vision API, third-party telemetry or transfer of private clips is required.
- No new SMPL-X, GVHMR, proprietary FBX SDK, vendor rig packs or copied competitor modules. Their inclusion would require a separate source, model, data and use review.
- Keep numerical motion, asset rights and code notices distinct. Check cleared skeletons as well as meshes. A motion-only export can contain a proprietary rest hierarchy or identifiable motion.

Recheck the [inventory](../../../THIRD_PARTY_NOTICES.md) on any dependency, model, distribution or output change. Record approvals per target. Unresolved items block that target while independent work continues.
