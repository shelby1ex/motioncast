# Rigging and retargeting

In the [agent-first workflow](decisions.md), the agent checks the target rig and decides which corrections preserve the performance. Inspect the rendered character before accepting a foot lock, especially during a deliberate slide or jump.

For coordinated travel, run `solve.py take --formation`. It places each performer in a shared coordinate system, estimates front and back turns from signed body axes and lifts both feet for brief airborne intervals. Use [the complete workflow](automation.md) to add measured physical corrections and rollback. Check frame order at crossings from the front and side.

## Solve the motion

Run `python "$S/scripts/solve.py" take`. The solver favors full-body footage with the performer facing the camera. Each track gets a file such as `take/A.npz`. Each part contains one row per frame with absolute position `xyz` in meters and a unit quaternion `xyzw`. Positive X points right, positive Y points up and positive Z points toward the camera. `source`, `pose_hash` and `rate` are metadata. Convert positions to Blender as `(x, -z, y)` and pass quaternions to Blender in `(w, x, y, z)` order after converting the rotation basis.

| Motion keys | Body parts |
| --- | --- |
| `pelvis core chest neck head` | Pelvis, abdomen, rib cage, neck and head |
| `arm1 fore1 hand1` | Performer's left upper arm, forearm and hand |
| `thigh1 shin1 boot1` | Performer's left thigh, shin and foot |
| `arm-1 fore-1 hand-1 thigh-1 shin-1 boot-1` | Corresponding parts on the right |
| `ear1 ear-1`, `f1.0` through `f1.4` and `f-1.0` through `f-1.4` | Robot ears and estimated finger motion |

### Correct unstable poses

**Root and camera motion.** Keep the limb lengths fixed for each character. The solver measures points relative to the midpoint of the hips, builds orthogonal axes from the shoulders, hips and spine, and removes slow lateral drift. Use `--travel` to preserve horizontal displacement from the first frame. Depth travel and group formation require additional work. Track fixed background points to compensate for camera movement. Project the feet onto a common floor plane, solve root trajectories in one scene and disable individual recentering in the viewer.

**Turns.** The default solver limits shoulder and hip rotations. For a full turn, mark front, side and back views, unwrap the angles and interpolate a continuous torso orientation. Resolve limb depth using occlusion order and motion on either side of a turn. Shoulder width alone cannot determine which way a person faces.

**Two-bone inverse kinematics.** For a chain starting at `P` with target `Q` and lengths `a` and `b`, use the following construction. Choose a small positive `eps` to avoid a singularity.

```text
u = normalize(Q - P)
d = clamp(length(Q - P), abs(a - b) + eps, a + b - eps)
h = (a*a - b*b + d*d) / (2*d)
v = normalize((observed_joint - P) - dot(observed_joint - P, u) * u)
middle_joint = P + u*h + v*sqrt(max(0, a*a - h*h))
```

When the chain is nearly straight, preserve the previous bend plane to prevent the elbow or knee from flipping. If a wrist overlaps the head in projection, check depth and intended contact, adjust the target for the character's head volume, then solve again.

**Foot contact.** The default solver estimates support from ankle height and horizontal velocity, then dampens lateral drift. Check heel and toe separately for long strides, jumps, high heels and pivots. Lock the stationary contact point and blend the constraint over two to four frames. Move the pelvis first, then solve the knees. Preserve intentional slides and toe pivots. Release both constraints for a jump and match takeoff, apex and landing against the source.

**Rotation and detail.** Quaternions `q` and `-q` represent the same orientation. Flip the current sign if the dot product with the previous key is negative. Use shortest-arc SLERP. Smooth only the unstable depth or rotation channels so fast changes retain their timing. The robot estimates finger curl from the index-to-wrist distance. Use dedicated hand or face estimation and separate keys when gestures or expressions matter.

## Build a new character

### Procedural robots

Run `python "$S/scripts/build.py" take` to generate one animated GLB per track. Add `--only A C` to select a subset. Match the overlay and chest letters to mint A, amber B, pink C and violet D. The builder creates rigid mesh nodes in joint-local coordinates and keys each node's translation and rotation under a common root. For editable skin deformation, use a skeletal rig.

For color or shape changes, work on a local copy of `robot.py` and any related scripts or shaders. If you resize the head, hands or feet, revisit shoulder offsets, face clearance, sole thickness and contact shadows in the solver and renderer.

### Custom designs

1. Match the head-to-body ratio, shoulder and pelvis widths, and front and side silhouettes. Model the volumes in 3D. Place the soles at Blender Z = 0, face the character toward negative Y and put anatomical left on positive X. Start in an A or T pose with the limbs easy to distinguish in orthographic views.
2. For rigid armor or machinery, pivot each part at its joint and assign full weight to one bone. Cover gaps at knees and elbows with articulated joint housings. For skin and cloth, add edge loops on both sides of bends and blend weights across the joint. Attach eyes and head ornaments to the appropriate bone.
3. Check scale, normals, duplicate vertices and intersections before binding. Test a raised arm and a bent knee. Inspect folds and silhouette before refining base color, metalness, roughness and emission. Pack textures into the GLB.
4. For a non-humanoid, define an explicit correspondence. A gripper may follow a wrist, the chassis may follow pelvis and chest tilt, and wheel rotation can follow distance divided by radius. Apply axis and angular limits. Convert world matrices to local keys using the inverse parent transform. Explain unmapped joints and clarify the desired behavior when the anatomy is ambiguous. The bundled humanoid adapter assumes human limb chains.

## Inspect and animate a supplied asset

The following commands use Blender 4.3. Set `MODEL` to the absolute model path. Preserve the original and any texture files. Disable automatic script execution. The importer accepts GLB, glTF, FBX, BLEND and OBJ. Inspect each asset for bones and skin weights regardless of its extension.

```bash
blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 \
  -P "$S/scripts/retarget.py" -- "$MODEL" --inspect
```

Check the number of armatures, world transforms, parent hierarchy, deform flags, constraint counts, vertex groups and mesh connections. In Blender, verify the facing direction and rest pose. Exclude proxy objects, unused clothing, extra levels of detail and duplicate avatars. Reconnect any missing textures.

Use `--rig` to select one armature if there are several. A `--map` file maps standard motion roles to exact imported bone names. The adapter resolves roles omitted from a partial map. Compare the printed `MAP` with the left and right chains and their parent order. Omit both options when automatic selection is correct.

A partial `humanoid.json` might contain these entries.

```json
{
  "pelvis": "mixamorig:Hips",
  "core": "mixamorig:Spine",
  "chest": "mixamorig:Spine2",
  "arm1": "mixamorig:LeftArm",
  "arm-1": "mixamorig:RightArm"
}
```

```bash
blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 \
  -P "$S/scripts/retarget.py" -- "$MODEL" --rig Armature --map humanoid.json \
  --motion take/A.npz --out take/actorA.glb
```

- **Required bones** include pelvis, chest, head, both upper arms, forearms, thighs and shins. An absent core, neck, hand or foot can map to `null`. Explain the resulting motion limits. Each mapped role needs a distinct bone.
- **Rest-pose correction** applies the change in source world rotation, `R(t) inverse(R(rest))`, to the target bind orientation and then converts it into rig and parent space. The adapter aligns downward limb axes with the A or T pose, preserves bind roll and evaluates parents first. Only the pelvis receives translation keys. Its displacement from frame zero scales with target leg length. For a crouched starting pose, check the first-frame sole height and adjust the pelvis. Rerun hand and foot IK using target limb lengths for substantial proportion changes.
- **Complex rigs** need preparation when there are unweighted vertices, missing skin connections, negative or nonuniform scale, or constraints on mapped bones. Preserve the original rig. Drive controls on a working copy, then bake the evaluated deform bones onto a clean export rig using visual transforms. Distribute twist across twist bones. The adapter clears animation in the working scene. Save and merge any required actions, NLA strips, drivers or facial keys separately.

## Bind an unrigged mesh

Copy [guide.example.json](../assets/guide.example.json) to `guide.json` in the job directory. The template assumes a 1.73 m character in a T pose. Measure the actual head, shoulder, elbow, wrist, hip, knee and ankle pivots from front and side orthographic views. Each entry is `"bone": [parent or null, head xyz, tail xyz]` in Blender world space. List parents first. Mirror positions across the center plane only for a symmetric model. Check torso depth and knee bend direction.

```bash
blender -b --factory-startup --disable-autoexec -t 2 --python-exit-code 1 \
  -P "$S/scripts/retarget.py" -- "$MODEL" --bind guide.json \
  --motion take/A.npz --out take/actorA.glb
```

Automatic weighting includes every mesh in the scene. Isolate the character first. Keep any existing armature. Check for weight leakage around separate ornaments, layered clothing, fingers and inner thighs. Repair unweighted vertices, assign rigid parts to one bone, blend skin across adjacent deform bones and normalize the weights to sum to one.

Test an arm raised to 90 degrees, a deep knee bend and a hand near the face. Reopen the exported GLB and verify the skin, exactly one animation clip, materials and motion at the first and last frames.
