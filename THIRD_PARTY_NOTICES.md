# Third-party components and notices

This is the dependency inventory for the source workflow. The exact binaries, transitive libraries and weights vary by installation. Prepare the notices and license texts for the actual release before redistributing any of them. The [project licensing guide](docs/licensing.md) covers MOV2RIG's own files.

## Content included in exports

- **[Three.js](https://github.com/mrdoob/three.js), including GLTFLoader and OrbitControls.** The documented build uses `three@0.173.0` under MIT. [viewer.py](scripts/viewer.py) reads the installed `three/LICENSE` and embeds its full notice in the HTML. Keep that notice, the MOV2RIG viewer notice and applicable notices from bundled modules after minification. Review the resolved bundle when upgrading.
- **Media and characters.** A viewer can embed GLB files, textures, audio and the reference clip. An MP4 can include both the recording and its soundtrack. Check permission for each delivery format. The software licenses do not cover third-party content.

## Model files

The documented setup downloads the [MediaPipe 0.10.21 wheel](https://pypi.org/project/mediapipe/0.10.21/) separately. The [MediaPipe project](https://github.com/google-ai-edge/mediapipe) uses Apache-2.0. Record the wheel platform, digest and extracted file digests before clearing a specific package.

| File inside the wheel | Used by | Evidence still needed for a release |
| --- | --- | --- |
| `mediapipe/modules/pose_detection/pose_detection.tflite` | [detect.py](scripts/detect.py) | Verify the detector's exact distribution, terms and notices independently. |
| `mediapipe/modules/pose_landmark/pose_landmark_full.tflite` | [capture.py](scripts/capture.py) | Match the artifact to the [BlazePose GHUM 3D model card](https://developers.google.com/ml-kit/images/vision/pose-detection/pose_model_card.pdf) and confirm the applicable terms. |

The [v0.2 and v0.3 review](docs/plan/v0.2-v0.3/dependencies.md) records the inspected Linux wheel hashes and matches both extracted files to the upstream build manifest. Exact model permissions remain under review. No new dependencies are introduced by the plan.

The model card identifies Apache-2.0. A model family name alone cannot establish which binary a user selected. Review replacement files supplied through `--model`, `--detector` or `MOV2RIG_MODEL` separately. Do not bundle unverified weights. When redistributing Apache-2.0 material, follow [section 4](https://www.apache.org/licenses/LICENSE-2.0), including license delivery, change notices, retained attributions and relevant NOTICE content where applicable.

## Installed tools and libraries

| Stage | Components | What to check |
| --- | --- | --- |
| Numerical processing | [Python](https://docs.python.org/3/license.html), [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://scipy.org/) | Resolve actual versions and bundled numerical libraries. Retain wheel license files for binary distributions. |
| Capture | [opencv-python-headless](https://pypi.org/project/opencv-python-headless/), [ai-edge-litert](https://pypi.org/project/ai-edge-litert/) | Inspect wheel contents, runtime and codec notices in addition to package metadata. |
| Robot rendering | [ModernGL](https://github.com/moderngl/moderngl), glcontext, OpenGL and EGL providers | Check the installed native libraries and drivers before including them in a container. |
| Media processing | [FFmpeg and ffprobe](https://ffmpeg.org/legal.html) | Record build configuration and enabled codecs. [native.py](scripts/native.py) uses libx264. Check GPL obligations if distributing that build. |
| Custom characters | [Blender](https://www.blender.org/about/license/) 4.3, bpy and mathutils | Installed separately. The [adapter](scripts/retarget.py) has its own [GPL terms](LICENSES/GPL-3.0-or-later.txt). Check add-ons and bundled components independently. |
| Viewer build | [Node.js](https://nodejs.org/), [npm](https://www.npmjs.com/), [esbuild](https://github.com/evanw/esbuild) 0.25.0 | Distinguish build dependencies from code copied to HTML. Inspect the final bundle and any installer. |
| Browser recording | [Playwright](https://github.com/microsoft/playwright-python), [Chromium](https://www.chromium.org/) | Record the browser revision, executable source and third-party notices if packaging a browser. |

## Update this inventory

For every addition or upgrade, identify the feature, version or commit, source, terms, integration method and affected artifacts. Record separate decisions for commercial use, redistribution and outputs. Use the [release plan](docs/plan/licensing.md) for evidence requirements. Preserve all applicable upstream notices alongside this summary.

## Motion review and interchange

The implementation uses the [reviewed local stack](docs/plan/v0.2-v0.3/dependencies.md). There are no new required packages, model downloads or vendor SDKs. The original BVH writer, archive code, neutral mapping logic and synthetic fixture generators are MIT project code. Blender inspection, evaluated geometry and FBX operations stay in the GPL adapter. The optional integration test invokes an installed Blender executable.

The verification environment used a locally installed Chromium test binary via [@sparticuz/chromium 133.0.0](https://www.npmjs.com/package/@sparticuz/chromium/v/133.0.0) with Playwright. That test executable and its components are excluded from distribution. No new weights or browser binaries enter the checkout, archives or HTML. Review the actual skeleton, animation, character and embedded content before sharing any output.

## Rust port (MotionCast) - added 2026-12-19

The native Rust workspace in `rust/` introduces the crates below. Versions are the
resolved versions in `rust/Cargo.lock`. License identifiers are as declared in each
crate's package metadata; the full upstream license texts and notices must be
preserved when redistributing binaries. No crate source is vendored in this
repository: cargo downloads the crates at build time. The listed transitive set
includes target-specific crates (for example wasm-bindgen, js-sys and r-efi) that
are not compiled for Windows builds.

### Direct dependencies

| Crate | Version | Declared license | Intended use |
| --- | --- | --- | --- |
| anyhow | 1.0.105 | MIT OR Apache-2.0 | Error handling in the core library and CLI (direct, both crates) |
| clap | 4.6.10 | MIT OR Apache-2.0 | CLI argument parsing (direct, motioncast-cli) |
| flatbuffers | 23.5.26 | Apache-2.0 | Building rewritten TFLite FlatBuffer models (direct, core) |
| image | 0.25.10 | MIT OR Apache-2.0 | JPEG/PNG decoding for image and viewer assets (direct, core) |
| rayon | 1.12.0 | MIT OR Apache-2.0 | Data-parallel frame and mesh processing (direct, core) |
| serde | 1.0.230 | MIT OR Apache-2.0 | Serialization framework (direct, core) |
| serde_json | 1.0.157 | MIT OR Apache-2.0 | JSON parsing and emission (direct, core and CLI) |
| sha2 | 0.10.9 | MIT OR Apache-2.0 | SHA-256 digests (direct, core) |
| tract-tflite | 0.22.7 | MIT OR Apache-2.0 | In-process TFLite model loading and inference (direct, core) |
| zip | 2.6.1 | MIT | Reading model entries from MediaPipe wheel archives (direct, core) |
| clap_builder | 4.6.10 | MIT OR Apache-2.0 | CLI argument parsing (direct via clap) |
| clap_derive | 4.6.9 | MIT OR Apache-2.0 | CLI derive macros (direct via clap) |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 | Derive macros for serde (direct via serde) |
| tract-core | 0.22.7 | MIT OR Apache-2.0 | Inference graph runtime used by tract-tflite (direct dependency of tract-tflite) |
| tract-data | 0.22.7 | MIT OR Apache-2.0 | Tensor data types used by tract (transitive) |
| tract-linalg | 0.22.7 | MIT OR Apache-2.0 | Matrix kernels used by tract (transitive) |

### Resolved transitive dependencies

<details>
<summary>172 crates resolved for the workspace (including the direct ones above)</summary>

| Crate | Version | Declared license |
| --- | --- | --- |
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 |
| ahash | 0.8.17 | MIT OR Apache-2.0 |
| aho-corasick | 1.1.5 | Unlicense OR MIT |
| anstream | 1.0.1 | MIT OR Apache-2.0 |
| anstyle | 1.0.15 | MIT OR Apache-2.0 |
| anstyle-parse | 1.0.1 | MIT OR Apache-2.0 |
| anstyle-query | 1.1.6 | MIT OR Apache-2.0 |
| anstyle-wincon | 3.0.12 | MIT OR Apache-2.0 |
| anyhow | 1.0.105 | MIT OR Apache-2.0 |
| anymap2 | 0.13.0 | MIT/Apache-2.0 |
| anymap3 | 1.1.0 | BlueOak-1.0.0 OR MIT OR Apache-2.0 |
| ar_archive_writer | 0.5.5 | Apache-2.0 WITH LLVM-exception |
| arbitrary | 1.5.0 | MIT OR Apache-2.0 |
| autocfg | 1.5.2 | Apache-2.0 OR MIT |
| bit-set | 0.5.3 | MIT/Apache-2.0 |
| bit-vec | 0.6.3 | MIT/Apache-2.0 |
| bitflags | 1.3.2 | MIT/Apache-2.0 |
| bitflags | 2.13.2 | MIT OR Apache-2.0 |
| block-buffer | 0.10.4 | MIT OR Apache-2.0 |
| bumpalo | 3.20.4 | MIT OR Apache-2.0 |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| byteorder | 1.5.1 | Unlicense OR MIT |
| byteorder-lite | 0.1.0 | Unlicense OR MIT |
| cc | 1.15.0 | MIT OR Apache-2.0 |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| clap | 4.6.10 | MIT OR Apache-2.0 |
| clap_builder | 4.6.10 | MIT OR Apache-2.0 |
| clap_derive | 4.6.9 | MIT OR Apache-2.0 |
| clap_lex | 1.1.2 | MIT OR Apache-2.0 |
| colorchoice | 1.0.6 | MIT OR Apache-2.0 |
| cpufeatures | 0.2.17 | MIT OR Apache-2.0 |
| crc32fast | 1.5.6 | MIT OR Apache-2.0 |
| crossbeam-deque | 0.8.8 | MIT OR Apache-2.0 |
| crossbeam-epoch | 0.9.21 | MIT OR Apache-2.0 |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 |
| crunchy | 0.2.4 | MIT |
| crypto-common | 0.1.7 | MIT OR Apache-2.0 |
| deranged | 0.5.9 | MIT OR Apache-2.0 |
| derive-new | 0.5.9 | MIT |
| derive_arbitrary | 1.5.0 | MIT OR Apache-2.0 |
| digest | 0.10.7 | MIT OR Apache-2.0 |
| downcast-rs | 1.2.1 | MIT/Apache-2.0 |
| dyn-clone | 1.0.20 | MIT OR Apache-2.0 |
| dyn-hash | 0.2.2 | MIT OR Apache-2.0 |
| either | 1.19.0 | MIT OR Apache-2.0 |
| equivalent | 1.0.3 | Apache-2.0 OR MIT |
| fdeflate | 0.3.7 | MIT OR Apache-2.0 |
| find-msvc-tools | 0.1.18 | MIT OR Apache-2.0 |
| flatbuffers | 23.5.26 | Apache-2.0 |
| flate2 | 1.1.11 | MIT OR Apache-2.0 |
| generic-array | 0.14.7 | MIT |
| getrandom | 0.4.4 | MIT OR Apache-2.0 |
| half | 2.7.1 | MIT OR Apache-2.0 |
| hashbrown | 0.14.5 | MIT OR Apache-2.0 |
| hashbrown | 0.17.2 | MIT OR Apache-2.0 |
| heck | 0.5.0 | MIT OR Apache-2.0 |
| image | 0.25.10 | MIT OR Apache-2.0 |
| indexmap | 2.15.0 | Apache-2.0 OR MIT |
| is_terminal_polyfill | 1.70.2 | MIT OR Apache-2.0 |
| itertools | 0.12.1 | MIT OR Apache-2.0 |
| itertools | 0.14.0 | MIT OR Apache-2.0 |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| js-sys | 0.3.107 | MIT OR Apache-2.0 |
| kstring | 2.0.5 | MIT OR Apache-2.0 |
| lazy_static | 1.5.1 | MIT OR Apache-2.0 |
| libc | 0.2.191 | MIT OR Apache-2.0 |
| libm | 0.2.16 | MIT |
| liquid | 0.26.11 | MIT OR Apache-2.0 |
| liquid-core | 0.26.11 | MIT OR Apache-2.0 |
| liquid-derive | 0.26.10 | MIT OR Apache-2.0 |
| liquid-lib | 0.26.11 | MIT OR Apache-2.0 |
| lock_api | 0.4.14 | MIT OR Apache-2.0 |
| log | 0.4.35 | MIT OR Apache-2.0 |
| maplit | 1.0.2 | MIT/Apache-2.0 |
| matrixmultiply | 0.3.11 | MIT/Apache-2.0 |
| memchr | 2.8.4 | Unlicense OR MIT |
| miniz_oxide | 0.8.9 | MIT OR Zlib OR Apache-2.0 |
| miniz_oxide | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| moxcms | 0.8.2 | BSD-3-Clause OR Apache-2.0 |
| ndarray | 0.16.1 | MIT OR Apache-2.0 |
| nom | 8.0.0 | MIT |
| nom-language | 0.1.0 | MIT |
| num-complex | 0.4.6 | MIT OR Apache-2.0 |
| num-conv | 0.2.2 | MIT OR Apache-2.0 |
| num-integer | 0.1.47 | MIT OR Apache-2.0 |
| num-traits | 0.2.19 | MIT OR Apache-2.0 |
| object | 0.39.1 | Apache-2.0 OR MIT |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| once_cell_polyfill | 1.70.2 | MIT OR Apache-2.0 |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 |
| pastey | 0.1.1 | MIT OR Apache-2.0 |
| percent-encoding | 2.3.2 | MIT OR Apache-2.0 |
| pest | 2.9.7 | MIT OR Apache-2.0 |
| pest_derive | 2.9.7 | MIT OR Apache-2.0 |
| pest_generator | 2.9.7 | MIT OR Apache-2.0 |
| pest_meta | 2.9.7 | MIT OR Apache-2.0 |
| pest_stack_guard | 1.0.1 | MIT OR Apache-2.0 |
| png | 0.18.1 | MIT OR Apache-2.0 |
| portable-atomic | 1.15.0 | Apache-2.0 OR MIT |
| portable-atomic-util | 0.2.8 | Apache-2.0 OR MIT |
| powerfmt | 0.2.1 | MIT OR Apache-2.0 |
| primal-check | 0.3.4 | MIT OR Apache-2.0 |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| psm | 0.1.32 | MIT OR Apache-2.0 |
| pxfm | 0.2.2 | BSD-3-Clause OR Apache-2.0 |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| r-efi | 7.2.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later |
| rawpointer | 0.2.1 | MIT/Apache-2.0 |
| rayon | 1.12.0 | MIT OR Apache-2.0 |
| rayon-core | 1.13.0 | MIT OR Apache-2.0 |
| redox_syscall | 0.5.18 | MIT |
| regex | 1.13.2 | MIT OR Apache-2.0 |
| regex-automata | 0.4.19 | MIT OR Apache-2.0 |
| regex-syntax | 0.8.12 | MIT OR Apache-2.0 |
| rustc_version | 0.4.1 | MIT OR Apache-2.0 |
| rustfft | 6.4.1 | MIT OR Apache-2.0 |
| rustversion | 1.0.23 | MIT OR Apache-2.0 |
| same-file | 1.0.6 | Unlicense/MIT |
| scan_fmt | 0.2.6 | MIT |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 |
| semver | 1.0.28 | MIT OR Apache-2.0 |
| serde | 1.0.230 | MIT OR Apache-2.0 |
| serde_core | 1.0.230 | MIT OR Apache-2.0 |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 |
| serde_json | 1.0.157 | MIT OR Apache-2.0 |
| sha2 | 0.10.9 | MIT OR Apache-2.0 |
| shlex | 2.0.1 | MIT OR Apache-2.0 |
| simd-adler32 | 0.3.10 | MIT |
| smallvec | 1.16.6 | MIT OR Apache-2.0 |
| stacker | 0.1.25 | MIT OR Apache-2.0 |
| static_assertions | 1.1.0 | MIT OR Apache-2.0 |
| strength_reduce | 0.2.4 | MIT OR Apache-2.0 |
| string-interner | 0.15.0 | MIT/Apache-2.0 |
| strsim | 0.11.1 | MIT |
| syn | 1.0.109 | MIT OR Apache-2.0 |
| syn | 2.0.119 | MIT OR Apache-2.0 |
| syn | 3.0.10 | MIT OR Apache-2.0 |
| time | 0.3.55 | MIT OR Apache-2.0 |
| time-core | 0.1.9 | MIT OR Apache-2.0 |
| time-macros | 0.2.32 | MIT OR Apache-2.0 |
| tinyvec | 1.13.3 | Zlib OR Apache-2.0 OR MIT |
| tract-core | 0.22.7 | MIT OR Apache-2.0 |
| tract-data | 0.22.7 | MIT OR Apache-2.0 |
| tract-linalg | 0.22.7 | MIT OR Apache-2.0 |
| tract-tflite | 0.22.7 | MIT OR Apache-2.0 |
| transpose | 0.2.3 | MIT OR Apache-2.0 |
| typenum | 1.20.1 | MIT OR Apache-2.0 |
| ucd-trie | 0.1.8 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-normalization | 0.1.26 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-segmentation | 1.14.0 | MIT OR Apache-2.0 |
| utf8parse | 0.2.2 | Apache-2.0 OR MIT |
| version_check | 0.9.5 | MIT/Apache-2.0 |
| walkdir | 2.5.1 | Unlicense/MIT |
| wasm-bindgen | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-macro | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-macro-support | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-shared | 0.2.130 | MIT OR Apache-2.0 |
| winapi-util | 0.1.11 | Unlicense OR MIT |
| windows-link | 0.101.0 | MIT OR Apache-2.0 |
| windows-link | 0.2.1 | MIT OR Apache-2.0 |
| windows-sys | 0.101.0 | MIT OR Apache-2.0 |
| windows-sys | 0.61.2 | MIT OR Apache-2.0 |
| zerocopy | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zerocopy-derive | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zip | 2.6.1 | MIT |
| zlib-rs | 0.6.10 | Zlib |
| zmij | 1.0.23 | MIT |
| zopfli | 0.8.4 | Apache-2.0 |
| zune-core | 0.5.5 | MIT OR Apache-2.0 OR Zlib |
| zune-jpeg | 0.5.17 | MIT OR Apache-2.0 OR Zlib |

</details>

Model weights: the rewritten `.tflite` models are derived from the MediaPipe files
listed above under "Model files". They are not committed; the rewrite operates on
copies supplied by the user and adds no new model weights. Verify the applicable
model terms before distributing rewritten weights.
