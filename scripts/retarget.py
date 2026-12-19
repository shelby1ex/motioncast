# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (c) 2026 DEXTUNE
# Modified 2026-12-14 for rig mapping, mesh checks and FBX interchange.
#
# This Blender adapter is free software. You may redistribute it and/or
# modify it under the GNU General Public License as published by the Free
# Software Foundation, either version 3 or (at your option) any later version.
# It comes without any warranty, including merchantability or fitness for a
# particular purpose. See ../LICENSES/GPL-3.0-or-later.txt for the full terms.

"""Blender background adapter for a simple, weighted humanoid. Inspect before baking."""

import argparse
import json
import sys
from fractions import Fraction
from pathlib import Path
import bpy
import numpy as np
from mathutils import Quaternion, Vector, Matrix
from math import pi


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--auto-map", action="store_true")
    p.add_argument("--mesh-qa", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument(
        "--skeleton", type=Path, help="Write neutral rest skeleton on inspection"
    )
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--rig")
    p.add_argument("--map", type=Path)
    p.add_argument("--motion", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--bind", type=Path)
    return p.parse_args(sys.argv[sys.argv.index("--") + 1 :])


def fail(msg):
    raise ValueError(msg)


def open_model(path):
    src = str(path.resolve(strict=True))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=src)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=src, use_anim=False)
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=src)
    else:
        fail("Convert to an uncompressed GLB, FBX, OBJ or Blend first")
    return bpy.context.scene


def inspect(scene):
    for o in scene.objects:
        if o.type == "ARMATURE":
            print("ARMATURE", o.name, "world transform", o.matrix_world)
            for b in o.data.bones:
                print(
                    "BONE",
                    b.name,
                    b.parent.name if b.parent else "-",
                    b.use_deform,
                    len(o.pose.bones[b.name].constraints),
                )
        if o.type == "MESH":
            bb = [o.matrix_world @ Vector(v) for v in o.bound_box]
            print(
                "MESH",
                o.name,
                "vertex groups",
                len(o.vertex_groups),
                "armature",
                getattr(o.find_armature(), "name", None),
                "bounds",
                [
                    tuple(round(v, 4) for v in bounds)
                    for bounds in (map(min, zip(*bb)), map(max, zip(*bb)))
                ],
            )


def bind(scene, guide):
    if any(o.type == "ARMATURE" for o in scene.objects):
        fail("Existing skeleton detected. Keep it.")
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        fail("No geometry to bind")
    data = bpy.data.armatures.new("Skeleton")
    rig = bpy.data.objects.new("Rig", data)
    scene.collection.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, head, tail) in guide.items():
        b = data.edit_bones.new(name)
        b.head = head
        b.tail = tail
        if parent:
            b.parent = data.edit_bones[parent]
        if b.length < 1e-5:
            fail("Degenerate guide bone " + name)
    bpy.ops.object.mode_set(mode="OBJECT")
    for m in meshes:
        m.select_set(True)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    return rig


def key(source):
    return "".join(
        c for c in source.lower().split(":")[-1].replace("mixamorig", "") if c.isalnum()
    )


aliases = {
    "pelvis": ["hips", "pelvis"],
    "core": ["spine", "spine01"],
    "chest": ["chest", "spine2", "upperchest", "spine02", "spine1"],
    "neck": ["neck"],
    "head": ["head"],
}
for side, idx in [("left", "1"), ("right", "-1")]:
    for role, base in [
        ("arm", "arm"),
        ("fore", "forearm"),
        ("hand", "hand"),
        ("thigh", "upleg"),
        ("shin", "leg"),
        ("boot", "foot"),
    ]:
        alt = dict(
            arm="upperarm",
            fore="lowerarm",
            hand="hand",
            thigh="thigh",
            shin="shin",
            boot="foot",
        )[role]
        human = dict(thigh="upperleg", shin="lowerleg").get(role, alt)
        aliases[role + idx] = [side + base, side + alt, alt + side[0], side + human]


def mapping(rig, specified):
    lookup = {}
    for b in rig.pose.bones:
        lookup.setdefault(key(b.name), []).append(b.name)
    names = {}
    for role, choices in aliases.items():
        if role in specified:
            chosen = specified[role]
        else:
            matches = [lookup[a][0] for a in choices if len(lookup.get(a, [])) == 1]
            chosen = matches[0] if matches else None
            if role in rig.pose.bones:
                chosen = role
        if chosen:
            if chosen not in rig.pose.bones:
                fail("No such bone " + chosen)
            names[role] = chosen
    missing = (
        set(aliases)
        - set(names)
        - {"core", "neck", "hand1", "hand-1", "boot1", "boot-1"}
    )
    if missing or len(names) != len(set(names.values())):
        fail(f"Check --map. Missing {missing}, resolved {names}")
    return names


def bake(scene, rig, names, motion):
    # Coordinates are Blender world. Character faces -Y with anatomical left at +X.
    if any(len(rig.pose.bones[b].constraints) for b in names.values()):
        fail("Use an unconstrained export rig or solve the control rig")
    if (
        rig.matrix_world.determinant() <= 0
        or np.ptp(rig.matrix_world.to_scale()) > 1.0e-4
    ):
        fail("Resolve negative or nonuniform scale on a working copy first")
    linked = [m for m in scene.objects if m.type == "MESH" and m.find_armature() == rig]
    if not linked:
        fail("No skinned meshes connected to this armature")
    for m in linked:
        cols = {
            g.index
            for g in m.vertex_groups
            if g.name in rig.data.bones and rig.data.bones[g.name].use_deform
        }
        bad = sum(
            not any(g.group in cols and g.weight > 1.0e-6 for g in v.groups)
            for v in m.data.vertices
        )
        if bad:
            fail(
                f"{m.name} contains {bad} unweighted vertices. Correct weights or rigid parenting before export."
            )
    for o in scene.objects:
        o.animation_data_clear()
        if o.type == "MESH" and o.data.shape_keys:
            o.data.shape_keys.animation_data_clear()
    for b in rig.pose.bones:
        b.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    hz = Fraction(str(motion["rate"]))
    n = len(motion["pelvis"])
    scene.render.fps = round(hz)
    scene.render.fps_base = round(hz) / float(hz)
    scene.frame_start = 0
    scene.frame_end = n - 1
    axes = Quaternion((1, 0, 0), pi / 2)
    world = rig.matrix_world.copy()
    iq = world.to_quaternion().inverted()
    order = sorted(names, key=lambda k: len(rig.pose.bones[names[k]].parent_recursive))
    bindrot = {}
    base = {}
    for label in order:
        bone = rig.pose.bones[names[label]]
        bone.rotation_mode = "QUATERNION"
        mat = world @ bone.bone.matrix_local
        bindrot[label] = mat.to_quaternion()
        if label.startswith(("arm", "fore", "thigh", "shin", "hand")):
            # Remove the rest A/T-pose swing, keeping the binding roll.
            down = mat.to_quaternion() @ Vector((0, 1, 0))
            base[label] = Vector((0, 0, -1)).rotation_difference(down)
        else:
            base[label] = Quaternion()
    origin = Vector(motion["pelvis"][0, :3])
    root = rig.pose.bones[names["pelvis"]]
    leg = sum(rig.data.bones[names[role]].length for role in ("thigh1", "shin1"))
    scale = leg / 0.703
    if "formation" in motion and bool(motion["formation"]):
        # Bake the shared horizontal origin into the GLB. The viewer converts
        # the armature's authored units back to stage metres.
        local_ground = axes.inverted() @ (world @ root.bone.head_local)
        units = scale * world.to_scale().x
        if units <= 0:
            fail("The mapped legs must have positive length")
        origin.x = local_ground.x / units
        origin.z = local_ground.z / units
        rig["mov2rigMeters"] = 1.0 / units
    last = {}
    for i in range(n):
        scene.frame_set(i)
        for label in order:
            bone = rig.pose.bones[names[label]]
            data = motion[label][i]
            target = axes @ Quaternion((data[6], *data[3:6])) @ axes.inverted()
            q = iq @ target @ base[label].inverted() @ bindrot[label]
            head = bone.head.copy()
            if label == "pelvis":
                head = (
                    root.bone.head_local
                    + iq @ (axes @ (Vector(data[:3]) - origin)) * scale
                )
            bone.matrix = Matrix.LocRotScale(head, q, Vector((1, 1, 1)))
            if label != "pelvis":
                bone.location = (0, 0, 0)
            bone.scale = (1, 1, 1)
            if label in last and bone.rotation_quaternion.dot(last[label]) < 0:
                bone.rotation_quaternion.negate()
            last[label] = bone.rotation_quaternion.copy()
            bone.keyframe_insert(data_path="rotation_quaternion", frame=i)
            if label == "pelvis":
                bone.keyframe_insert(data_path="location", frame=i)
            bpy.context.view_layer.update()
    scene.frame_set(0)


def skeleton(rig):
    return [
        dict(
            name=b.name,
            parent=b.parent.name if b.parent else None,
            head=list(rig.matrix_world @ b.head_local),
            tail=list(rig.matrix_world @ b.tail_local),
            deform=b.use_deform,
            constrained=bool(rig.pose.bones[b.name].constraints),
        )
        for b in rig.data.bones
    ]


def describe_mesh(scene, rig, frames, units):
    """Inspect evaluated surfaces in world space, never changing the supplied rig."""
    from mathutils.bvhtree import BVHTree

    meshes = [o for o in scene.objects if o.type == "MESH" and o.find_armature() == rig]
    if not meshes:
        return dict(status="untested", reason="No skinned geometry", frames=[])
    stats = {}
    previous = {}
    rest_area = {}
    topology = {}
    for frame in frames:
        surfaces = []
        scene.frame_set(frame)
        deps = bpy.context.evaluated_depsgraph_get()
        for o in meshes:
            ev = o.evaluated_get(deps)
            tmp = ev.to_mesh()
            try:
                if not tmp.vertices or not tmp.polygons:
                    fail("Empty evaluated mesh " + o.name)
                v = np.empty(len(tmp.vertices) * 3, dtype=np.float32)
                tmp.vertices.foreach_get("co", v)
                mat = np.asarray(ev.matrix_world)
                xyz = (v.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3]) / units
                if not np.isfinite(xyz).all():
                    fail("Nonfinite evaluated geometry")
                bounds = np.ptp(xyz, axis=0)
                low = float(xyz[:, 2].min())
                item = stats.setdefault(
                    o.name,
                    dict(
                        vertices=len(xyz),
                        bounds=[],
                        alerts=[],
                        floor_mm=0.0,
                        low_point_motion_mm=0.0,
                    ),
                )
                item["bounds"].append([frame, xyz.min(0).tolist(), xyz.max(0).tolist()])
                item["floor_mm"] = max(item["floor_mm"], -low * 1000)
                if low < -0.008:
                    item["alerts"].append([frame, "floor"])
                if (
                    len(xyz) != item["vertices"]
                    or max(bounds) > 8
                    or max(bounds) < 1e-6
                ):
                    item["alerts"].append([frame, "bounds"])
                if o.name in previous:
                    pf, p = previous[o.name]
                    if len(p) == len(xyz) and frame == pf + 1:
                        support = (np.abs(xyz[:, 2]) < 0.012) & (
                            np.abs(p[:, 2]) < 0.012
                        )
                        if support.any():
                            slip = np.median(
                                np.linalg.norm(
                                    xyz[support, :2] - p[support, :2], axis=1
                                )
                            )
                            item["low_point_motion_mm"] = max(
                                item["low_point_motion_mm"], float(slip) * 1000
                            )
                            if slip > 0.025:
                                item["alerts"].append([frame, "possible slip"])
                previous[o.name] = (frame, xyz)
                # BVH bounds prune distant pairs before triangle overlap tests.
                tmp.calc_loop_triangles()
                faces = [tuple(t.vertices) for t in tmp.loop_triangles]
                idx = np.asarray(faces)
                a, b, c = (xyz[idx[:, i]] for i in range(3))
                area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
                if np.any(area < 1e-12):
                    item["alerts"].append([frame, "collapsed triangle"])
                base = rest_area.setdefault(o.name, area)
                if len(area) == len(base) and np.any(
                    (base > 1e-9) & ((area < base * 0.03) | (area > base * 20))
                ):
                    item["alerts"].append([frame, "extreme area change"])
                tree = BVHTree.FromPolygons(xyz.tolist(), faces, all_triangles=True)
                lo, hi = xyz.min(0), xyz.max(0)
                for other, tree2, low2, high2 in surfaces:
                    if np.all(lo <= high2) and np.all(low2 <= hi):
                        hits = len(tree.overlap(tree2))
                        if hits:
                            item["alerts"].append(
                                [frame, "possible contact", other, hits]
                            )
                surfaces.append((o.name, tree, lo, hi))
                # Splits at normal or UV seams can duplicate adjacent vertices.
                # Use rest topology so contacts caused by motion remain visible.
                if len(o.data.vertices) == len(xyz):
                    if o.name not in topology:
                        topology[o.name] = [
                            tuple(round(x, 6) for x in v.co) for v in o.data.vertices
                        ]
                    ids = topology[o.name]
                else:
                    ids = range(len(xyz))
                count = sum(
                    1
                    for i, j in tree.overlap(tree)
                    if i < j
                    and {ids[x] for x in faces[i]}.isdisjoint(ids[x] for x in faces[j])
                )
                if count:
                    item["alerts"].append([frame, "nonadjacent overlap", count])
            finally:
                ev.to_mesh_clear()
    scene.frame_set(0)
    return dict(
        frames=frames,
        meshes=stats,
        status="review" if any(x["alerts"] for x in stats.values()) else "checked",
    )


def trace(scene, rig, n, step=1.0):
    frames = []
    for i in range(n):
        frame = i * step
        scene.frame_set(int(frame), subframe=frame - int(frame))
        frames.append({b.name: rig.matrix_world @ b.matrix for b in rig.pose.bones})
    scene.frame_set(0)
    return frames


def export_fbx(dst, scene, rig, n, units):
    from math import degrees

    expected = trace(scene, rig, n)
    hz = scene.render.fps / scene.render.fps_base
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    ok = bpy.ops.export_scene.fbx(
        filepath=str(dst.resolve()),
        use_selection=True,
        object_types={"ARMATURE"},
        add_leaf_bones=False,
        bake_anim=True,
        bake_anim_use_all_actions=False,
        bake_anim_use_nla_strips=False,
        bake_anim_simplify_factor=0.0,
        bake_anim_step=1.0,
        embed_textures=False,
        use_custom_props=False,
        path_mode="STRIP",
        axis_forward="-Z",
        axis_up="Y",
    )
    if "FINISHED" not in ok:
        fail("FBX export failed")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(
        filepath=str(dst.resolve()), anim_offset=0.0, use_anim=True
    )
    scene = bpy.context.scene
    objects = list(scene.objects)
    if len(objects) != 1 or objects[0].type != "ARMATURE" or len(bpy.data.actions) != 1:
        fail("Expected one armature and animation in FBX")
    duration_error = abs(hz / (scene.render.fps / scene.render.fps_base) - 1) * n
    first, last = bpy.data.actions[0].frame_range
    # Blender 4.3 imports FBX key times in seconds times integer fps.
    # Use that clock explicitly. Never estimate an offset from the pose data.
    step = scene.render.fps / hz if bpy.app.version[:2] == (4, 3) else 1.0
    duration_error = max(duration_error, abs(last / step - (n - 1)))
    if abs(first) > 0.01 or duration_error >= 0.1:
        fail(f"FBX clock mismatch {first}..{last} drift {duration_error}")
    mm = angle = 0.0
    for src, dest in zip(expected, trace(scene, objects[0], n, step)):
        if src.keys() != dest.keys():
            fail("FBX skeleton changed")
        for name, a in src.items():
            b = dest[name]
            mm = max(mm, (a.translation - b.translation).length * 1000 / units)
            deg = degrees(
                a.to_quaternion().rotation_difference(b.to_quaternion()).angle
            )
            angle = max(angle, min(deg, 360 - deg))
    if mm > 1 or angle > 0.5:
        fail(f"FBX mismatch {mm:.5f} mm, {angle:.5f} degrees")
    return dict(
        frames=n,
        max_position_mm=mm,
        max_angle_deg=angle,
        timing_frames=duration_error,
        imported_key_step=step,
        mesh="untested",
    )


def samples(motion, n):
    frames = {0, n - 1, *range(0, n, max(1, n // 20))}
    for key in ("boot1", "boot-1", "pelvis", "chest"):
        values = motion[key]
        for score in (
            np.linalg.norm(np.diff(values[:, :3], axis=0), axis=1),
            1 - np.abs((values[1:, 3:] * values[:-1, 3:]).sum(1)),
        ):
            for i in np.argsort(score)[-3:]:
                frames.update((int(i), int(i) + 1))
        if key.startswith("boot"):
            low = values[:, 1] < np.percentile(values[:, 1], 25) + 0.01
            for i in np.flatnonzero(low[1:] != low[:-1]):
                frames.update((int(i), int(i) + 1))
    return sorted(frames | {f + 1 for f in frames if f + 1 < n})


def main():
    args = parse()
    scene = open_model(args.model)
    if args.inspect:
        inspect(scene)
        if args.skeleton:
            rigs = [
                o
                for o in scene.objects
                if o.type == "ARMATURE" and (not args.rig or o.name == args.rig)
            ]
            if len(rigs) != 1:
                fail("Select one armature with --rig")
            with args.skeleton.open("x") as fp:
                json.dump(skeleton(rigs[0]), fp, indent=2, allow_nan=False)
        return
    if (
        not args.out
        or args.out.exists()
        or args.out.suffix.lower() not in (".glb", ".fbx")
    ):
        fail("Give a new .glb or .fbx output path.")
    if args.bind:
        rig = bind(scene, json.loads(args.bind.read_text()))
    else:
        rigs = [
            o
            for o in scene.objects
            if o.type == "ARMATURE" and (not args.rig or args.rig == o.name)
        ]
        if len(rigs) != 1:
            fail(
                "Select one armature, or supply an anatomical bind guide for an unskinned character"
            )
        rig = rigs[0]
    config = json.loads(args.map.read_text()) if args.map else {}
    if args.auto_map or "fingerprint" in config:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rigmap import resolve

        result = resolve(skeleton(rig), config)
        names = result["mapping"]
        args.out.with_suffix(".map.json").write_text(json.dumps(result, indent=2))
    else:
        names = mapping(rig, config)
    print("MAP", json.dumps(names))
    with np.load(args.motion, allow_pickle=False) as data:
        motion = dict(data)
    bake(scene, rig, names, motion)
    units = (
        rig.matrix_world.to_scale().x
        * sum(rig.data.bones[names[role]].length for role in ("thigh1", "shin1"))
        / 0.703
    )
    n = len(motion["pelvis"])
    report = {}
    qa = args.out.with_suffix(args.out.suffix + ".qa.json")
    if args.mesh_qa:
        frames = samples(motion, n)
        report["baked"] = describe_mesh(scene, rig, frames, units)
    if args.out.suffix.lower() == ".fbx":
        try:
            report["round_trip"] = export_fbx(args.out, scene, rig, n, units)
            report["status"] = report.get("baked", {}).get("status", "untested")
            qa.write_text(json.dumps(report, indent=2, allow_nan=False))
            if args.strict and args.mesh_qa and report["status"] != "checked":
                fail("Mesh review required")
        except Exception:
            args.out.unlink(missing_ok=True)
            raise
        return
    bpy.ops.object.select_all(action="DESELECT")
    for o in scene.objects:
        if o == rig or (
            o.type == "MESH"
            and (o.find_armature() == rig or o in rig.children_recursive)
        ):
            o.select_set(True)
    kw = dict(
        filepath=str(args.out.resolve()),
        export_format="GLB",
        use_selection=True,
        export_animations=True,
        export_frame_range=True,
        export_frame_step=1,
        export_force_sampling=True,
        export_yup=True,
        export_animation_mode="SCENE",
        export_skins=True,
        export_extras=True,
    )
    # The 4.3 glTF add-on uses fps * fps_base for both sampled animation
    # and import. Only change the transient export scene, never FBX baking.
    if bpy.app.version[:2] == (4, 3):
        scene.render.fps_base = float(Fraction(str(motion["rate"]))) / scene.render.fps
    ok = bpy.ops.export_scene.gltf(**kw)
    if "FINISHED" not in ok or not args.out.exists():
        fail("GLB export failed")
    if args.mesh_qa:
        try:
            fps = scene.render.fps, scene.render.fps_base
            bpy.ops.wm.read_factory_settings(use_empty=True)
            scene = bpy.context.scene
            scene.render.fps, scene.render.fps_base = fps
            bpy.ops.import_scene.gltf(filepath=str(args.out.resolve()))
            (rig,) = [o for o in scene.objects if o.type == "ARMATURE"]
            report["reopened"] = describe_mesh(scene, rig, frames, units)
            report["status"] = (
                "checked"
                if all(v["status"] == "checked" for v in report.values())
                else "review"
            )
            qa.write_text(json.dumps(report, indent=2, allow_nan=False))
            if args.strict and report["status"] != "checked":
                fail("Mesh review required")
        except Exception:
            args.out.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    main()
