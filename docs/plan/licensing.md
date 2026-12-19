# Licensing implementation plan

The goal is to let a maintainer answer two questions for every release. What may a user run commercially? What may that user redistribute, including inside an exported file?

The [public guide](../licensing.md), [inventory](../../THIRD_PARTY_NOTICES.md), [agent instructions](../../AGENTS.md) and [pull request checklist](../../.github/pull_request_template.md) provide the manual review process. The repository includes basic scope and notice tests. Registry, packaging and CI enforcement are planned. No current CLI flag, CI job or motion score certifies permissions.

## 1. Establish the release boundary

The repository maintainer reviews these items before publishing a release package.

The MIT text, GPL adapter notice and terms, viewer notice and manual scope map are in place. The remaining checks apply to the exact files selected for a release.

- Record provenance for the core, guides, Blender adapter, shaders, viewer, robot geometry, icon and screenshots. Check contributor permissions and copied code. Resolve exceptions file by file.
- Verify rights for contributions, include the applicable license texts and mark scope with SPDX identifiers or a path manifest. Test the contents of both a Git checkout and the downloadable package.
- Keep the Blender adapter separately identifiable. Document its motion file interface, invocation and source location. Review the combined distribution before bundling it. Exercise a robot-only export without Blender.
- Align the README, public guide and release notes. Respond to [issue #1](https://github.com/dextune/mov2rig/issues/1) only when the maintainer can identify a release and answer the exact commercial use case.

**Acceptance criteria**

Every shipped file resolves to a grant with evidence or is excluded. A reviewer can distinguish running the pipeline privately from redistributing a viewer or a model.

### Handling new motion features

For crossing detection, floor contact, cut splitting, selection, motion editing and larger groups, document the origin of the implementation and use synthetic regression clips. Review external tracking code or training data before adding it. For rig presets, document the skeleton convention and use a redistributable test rig. Keep third-party characters and private recordings out of public fixtures. For multi-camera jobs, review every input stream and soundtrack.

## 2. Record exact dependencies and model files

Capture and packaging maintainers will review this before adding new inference engines, model downloads or installers.

Add a versioned component registry and schema. Use one record per version and artifact, including each model inside a wheel. Generate the human-readable inventory from reviewed records once the schema is stable.

| Fields | Required information |
| --- | --- |
| Identity | Component ID, version or commit, artifact name, source URL and SHA-256 for fetched files |
| Evidence | License expression or custom terms, exact terms URL, evidence revision, reviewer and review date |
| Scope | Integration method, release targets, intended purpose and input or output restrictions |
| Decision | Separate commercial use, redistribution and output decisions with rationale and conditions |
| Obligations | Notice and license files, modification record, source delivery method and any additional permissions |

Use `allowed`, `conditional`, `blocked` or `unknown` for each decision. A conditional result needs recorded evidence that the conditions are satisfied. A changed hash, license or distribution method requires a fresh review. Keep private agreements outside Git and reference them by a non-sensitive identifier.

**Acceptance criteria**

A permissive library with unknown weights fails commercial clearance for that model. A local tool approved for use but excluded from shipment cannot enter an installer. A separate cleared engine remains usable.

## 3. Check actual artifacts

Export maintainers will review this before publishing new formats or distributable demos.

| Workstream | Required test |
| --- | --- |
| HTML and browser editor | Build a minified offline viewer. Verify the exact installed Three.js notice, applicable MOV2RIG terms and notices for bundled modules. Inspect embedded video, audio, GLBs and textures. |
| MP4 and comparison views | Use a synthetic clip with a distinctive audio track. Check all layouts, including stage-only video with audio. Verify which source material remains. |
| GLB, FBX, BVH and motion reuse | Reopen exports and enumerate geometry, textures, skeletons, animation, metadata and scripts. Verify a motion-only export excludes unintended mesh and reference data. |
| Blender tools and automatic rigging | Check adapter isolation, applicable notices and matching source availability for every distributed build. Exercise the file interface independently. |
| Hands, face, tracking, camera and AI review | Test each inference artifact and remote service separately. Confirm any transfer of user media is authorized. Test a denied model with a permitted local alternative. |
| Installers and platform support | Inspect each platform package for transitive binaries, codecs, browser downloads and weights. Match notices and source obligations to the build actually shipped. |

**Acceptance criteria**

A missing notice, unauthorized embedded sample or unreviewed binary fails the affected packaging test. Report the file, component, reason and remedy separately from `qa.json`.

## 4. Enforce review in CI and releases

The release maintainer will review this after the registry and artifact tests are reproducible locally.

1. Add an offline validator for paths, hashes, evidence, scope and unresolved decisions. Run it on changed components in pull requests and on the complete package for tags.
2. Compare resolved Python and npm dependencies, downloaded artifacts and actual package contents against the registry. Route unmatched entries to review. Never auto-approve by license name alone.
3. Produce a software bill of materials, notices, applicable license texts, release checksums and a decision report per target. Provide corresponding source where required. Keep private inputs and access keys out of logs.
4. Start in reporting mode. Require checks for affected releases after negative tests pass. Allow unaffected targets to ship independently. Recheck on every dependency update and before a new release.

**Acceptance criteria**

CI detects a changed wheel, missing notice and unexpected bundled executable in separate fixtures. A clean build passes twice with the same component list. If an issue appears after release, pause affected downloads under project control, publish a correction and rebuild from reviewed inputs.
