# MOV2RIG licensing guide

Commercial use is permitted under both project software licenses. There is no project fee or mandatory on-screen credit. The terms for distributing software, images, characters and model weights depend on what you include. This guide describes the scope of the grants in this revision. The license texts govern.

## Which files are covered?

| Scope | License or status |
| --- | --- |
| Original Python code in `scripts/` except `retarget.py`, tests, project configuration and original documentation including `SKILL.md`, reference guides and the example joint guide | [MIT](../LICENSE) |
| Viewer source in `assets/viewer.html` and `assets/viewer.js`, shader source in `assets/*.vert` and `assets/*.frag` | [MIT](../LICENSE) for the original code. Preserve separate bundled notices. |
| [scripts/retarget.py](../scripts/retarget.py), including its Blender API calls | [GPL-3.0-or-later](../LICENSES/GPL-3.0-or-later.txt) |
| `docs/screenshots/`, `assets/icon.svg` and the visual design of the demonstration robots | Separate review pending. No permission to reuse this artwork is granted by the software licenses. |
| Third-party code, data, license texts, models, fonts, video, music and supplied characters | The respective rightsholders' terms apply. See the [inventory](../THIRD_PARTY_NOTICES.md). |

The MIT grant includes the procedural generation code in `scripts/robot.py`. It does not grant a separate right to reuse the robot artwork. Use a cleared character for a public demo while the artwork is under review. The path of a file alone cannot change third-party terms.

## Common uses

**Paid dance app using an original avatar.** You may run the software offline for a paid service. For example, process cleared footage, transfer motion to your own character and show the resulting animation. This workflow does not require a visible MOV2RIG credit or publication of independent app code merely because the tools ran privately. Check the rights to the footage, music, performer material, avatar and exact model files for this use. If you ship the viewer, adapter or other software, follow the distribution rules below.

**Sharing an MP4 or motion file.** Review what the file actually contains. Check original music even in a stage-only movie. Inspect GLBs for meshes and textures. Using the Blender adapter does not by itself place ordinary artwork under the GPL. See [Blender's artwork guidance](https://www.blender.org/about/license/). Scripts embedded in a project need their own review.

**Sharing an offline HTML viewer.** The HTML includes executable code, character files and potentially the original video or audio. Recipients can extract embedded content. Verify permission to distribute those copies. Keep the MOV2RIG and Three.js notices, plus any other required notices, in the final file. If you only have permission to show a rendered animation, choose a cleared render without the underlying assets or reference media.

**Optional public credit.** Motion capture powered by [MOV2RIG](https://github.com/dextune/mov2rig). Public credit is independent of required notices in software copies.

## Redistributing software

1. **MIT core.** Include the [copyright and permission notice](../LICENSE) with copies or substantial portions. This includes modified code. Keep any applicable third-party notices.
2. **Blender adapter.** Preserve the GPL notices, supply the [GPL text](../LICENSES/GPL-3.0-or-later.txt) and keep covered modifications under the applicable GPL terms. Mark changes and dates. Provide the preferred source for modification and follow section 6 for non-source distributions. See [Blender's Python guidance](https://www.blender.org/support/faq/).
3. **Combined products.** The runner calls Blender as a separate process and passes motion files. Assess the actual coupling, distribution and licenses if you combine modules, embed Blender or ship a plugin. A process boundary alone does not settle the scope of copyleft.
4. **External software and models.** Review the exact build, bundled libraries, weights and data. Follow applicable notices, source delivery and redistribution requirements. A local installation or download link does not waive use restrictions.
5. **Release packages.** Exclude unapproved artwork, private examples, source clips and unreviewed downloads. Keep the license files and relevant notices with the covered components. An automatic repository archive can include files outside the MIT grant.

For a permission request, describe the component, version, intended use and what recipients receive in a [GitHub issue](https://github.com/dextune/mov2rig/issues). Do not post private footage or confidential contracts. For new development, follow the [review checklist](../AGENTS.md) and [implementation plan](plan/licensing.md).
