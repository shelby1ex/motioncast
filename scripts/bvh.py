"""Anatomical pivots and BVH interchange. Right-handed Y up, metres to cm."""

from fractions import Fraction
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from source import digest

# Preorder, matching BVH's implicit channel layout. Side 1 is anatomical left.
HIERARCHY = [
    ("pelvis", None),
    ("core", "pelvis"),
    ("chest", "core"),
    ("neck", "chest"),
    ("head", "neck"),
]
for upper, mid, end, base in (
    ("arm", "fore", "hand", "chest"),
    ("thigh", "shin", "boot", "pelvis"),
):
    for side in ("1", "-1"):
        HIERARCHY.extend(
            [(upper + side, base), (mid + side, upper + side), (end + side, mid + side)]
        )
ORDER = "YZX"
CHANNELS = "Yrotation Zrotation Xrotation"


def label(key):
    return key.replace("-1", "R").replace("1", "L")


def pivots(keys):
    rotations = {label(k): Rotation.from_quat(keys[k][:, 3:]) for k, _ in HIERARCHY}
    points = {label(k): keys[k][:, :3].astype(float) for k, _ in HIERARCHY}
    # The torso and neck links are drawn near their midpoints. Their segment
    # rotations originate at the pelvis and shoulder line, respectively.
    points["core"] = points["pelvis"]
    points["neck"] = points["chest"]
    points["head"] = points["head"] - rotations["head"].apply([0, 0.118, 0])
    # solve.py offsets the helmet in stage Z and draws the neck toward
    # its centre. Recover the joint under the helmet before computing the
    # anatomical swing. Do not apply the offset to a rotated/custom take
    # whose neck does not match that construction.
    pivot = points["head"] - [0, 0, 0.014]
    link = pivot - points["neck"]
    length = np.linalg.norm(link, axis=1)
    if np.max(np.abs(length - 0.154)) < 0.0001:
        points["head"] = pivot
        y = link / length[:, None]
        x = rotations["neck"].apply([1.0, 0.0, 0.0])
        z = np.cross(x, y)
        size = np.linalg.norm(z, axis=1)
        if np.min(size) < 1e-6:
            raise ValueError("Degenerate anatomical neck axes")
        z /= size[:, None]
        rotations["neck"] = Rotation.from_matrix(
            np.stack((np.cross(y, z), y, z), axis=2)
        )
    return points, rotations


def skeleton(keys):
    """Fit independent, fixed parent-local rest offsets for each actor."""
    points, rotations = pivots(keys)
    joints = []
    for key, parent in HIERARCHY:
        name = label(key)
        parent = label(parent) if parent else None
        offset = np.zeros(3)
        if parent:
            local = rotations[parent].inv().apply(points[name] - points[parent])
            offset = np.median(local, axis=0)
        tip = None
        if name == "head":
            tip = [0, 0.23, 0]
        elif name.startswith("boot"):
            tip = [0, -0.104, 0.17]
        elif name.startswith("hand"):
            tip = [0, -0.12, 0]
        joints.append(dict(name=name, parent=parent, offset=offset.tolist(), end=tip))
    return joints


def canonical(keys, skeleton, in_place=False):
    """World pivots of the representable rigid skeleton, plus world orientations."""
    points, rotations = pivots(keys)
    root = points["pelvis"]
    if in_place:
        root[:, [0, 2]] = root[0, [0, 2]]
    for joint in skeleton[1:]:
        parent = joint["parent"]
        points[joint["name"]] = points[parent] + rotations[parent].apply(
            joint["offset"]
        )
    return points, rotations


def hierarchy(joints):
    lines = ["HIERARCHY"]

    def emit(joint, indent):
        name = joint["name"]
        root = joint["parent"] is None
        lines.append(indent + ("ROOT " if root else "JOINT ") + name)
        lines.append(indent + "{")
        pad = indent + "  "

        def offset(value):
            return "OFFSET " + " ".join(f"{x * 100:.10f}" for x in value)

        lines.append(pad + offset(joint["offset"]))
        channels = "6 Xposition Yposition Zposition " if root else "3 "
        lines.append(pad + "CHANNELS " + channels + CHANNELS)
        for child in joints:
            if child["parent"] == name:
                emit(child, pad)
        if joint["end"] is not None:
            lines.extend(
                [
                    pad + "End Site",
                    pad + "{",
                    pad + "  " + offset(joint["end"]),
                    pad + "}",
                ]
            )
        lines.append(indent + "}")

    emit(joints[0], "")
    return lines


def verify(path, joints, points, rotations, rate):
    """Reconstruct FK from the serialized offsets and channels at every frame."""
    header, data = path.read_text().split("\nMOTION\n")
    if header.splitlines() != hierarchy(joints):
        raise ValueError("Unexpected BVH hierarchy or channels")
    offsets = iter(
        [
            np.array(line.split()[1:], float) / 100
            for line in header.splitlines()
            if line.strip().startswith("OFFSET ")
        ]
    )
    count, period, *rows = data.splitlines()
    n = len(points["pelvis"])
    if count != f"Frames: {n}" or len(rows) != n:
        raise ValueError("BVH sample count mismatch")
    drift = abs(float(period.split(":")[1]) * float(rate) - 1) * n
    samples = np.loadtxt(rows, ndmin=2)
    if samples.shape != (n, 3 + len(joints) * 3) or not np.isfinite(samples).all():
        raise ValueError("Invalid BVH channel data")
    xyz, rot = {}, {}
    mm = deg = 0.0
    for i, joint in enumerate(joints, 1):
        name, parent = joint["name"], joint["parent"]
        offset = next(offsets)
        if joint["end"] is not None:
            next(offsets)
        local = Rotation.from_euler(ORDER, samples[:, 3 * i : 3 * i + 3], degrees=True)
        rot[name] = rot[parent] * local if parent else local
        xyz[name] = (
            xyz[parent] + rot[parent].apply(offset)
            if parent
            else samples[:, :3] / 100 + offset
        )
        mm = max(
            mm, float(np.linalg.norm(xyz[name] - points[name], axis=1).max()) * 1000
        )
        error = (rot[name].inv() * rotations[name]).magnitude()
        deg = max(deg, float(np.degrees(error.max())))
    if mm > 1 or deg > 0.5 or not drift < 0.1:
        raise ValueError("BVH round trip outside tolerances")
    return dict(max_position_mm=mm, max_angle_deg=deg, timing_frames=drift)


def pivot_loss(keys, joints):
    points, _ = canonical(keys, joints)
    original, _ = pivots(keys)
    # Isolate fit loss from deliberate removal of root travel.
    fit = {}
    for joint in joints:
        name, parent = joint["name"], joint["parent"]
        error = (points[name] - points["pelvis"]) - (
            original[name] - original["pelvis"]
        )
        fit[name] = float(np.max(np.linalg.norm(error, axis=1))) * 1000
    return fit


def write(path, keys, joints, rate, in_place=False):
    points, rotations = canonical(keys, joints, in_place)
    columns = [points["pelvis"] * 100]
    for joint in joints:
        name, parent = joint["name"], joint["parent"]
        local = rotations[name]
        if parent:
            local = rotations[parent].inv() * local
        columns.append(np.degrees(np.unwrap(local.as_euler(ORDER), axis=0)))
    lines = hierarchy(joints)
    lines.extend(
        ["MOTION", f"Frames: {len(columns[0])}", f"Frame Time: {float(1 / rate):.15f}"]
    )
    with path.open("x", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
        np.savetxt(f, np.column_stack(columns), fmt="%.10f")
    return dict(
        sha256=digest(path),
        pivot_fit_max_mm=pivot_loss(keys, joints),
        round_trip=verify(path, joints, points, rotations, rate),
    )


def export(path, out, in_place=False, strict=False, only=None):
    from motion import read

    manifest, tracks = read(path, strict)
    ids = manifest["ids"] if only is None else only
    if not ids or not set(ids) <= tracks.keys() or len(set(ids)) != len(ids):
        raise ValueError("Choose unique archive tracks")
    for name in ids:
        loss = pivot_loss(tracks[name], manifest["tracks"][name]["skeleton"])
        if max(loss.values()) > 1:
            manifest["warnings"].append(name + " BVH rigid pivot fit exceeds 1 mm")
            manifest["status"] = "review"
    if strict and manifest["warnings"]:
        raise ValueError("Strict mode blocks BVH with pivot fit loss")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        revision=manifest["revision"],
        rate=manifest["rate"],
        frames=manifest["frames"],
        in_place=in_place,
        units="cm",
        up="+Y",
        forward="-Z",
        order=ORDER,
        status=manifest["status"],
        warnings=manifest["warnings"],
        tracks={},
    )
    for name in ids:
        joints = manifest["tracks"][name]["skeleton"]
        report["tracks"][name] = write(
            out / (name + ".bvh"),
            tracks[name],
            joints,
            Fraction(manifest["rate"]),
            in_place,
        )
    (out / "bvh.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    import delivery

    delivery.record(
        out,
        path,
        report,
        dict(format="bvh", only=ids, in_place=in_place, strict=strict),
        {},
    )
    return report
