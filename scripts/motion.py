"""Validated source-free motion revisions. Run with --help for commands."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import bvh
from constraints import BONES, SIDES, CHAINS, angles, clearance, consistent, validate
from capture import spans
from source import digest, load
from zipfile import BadZipFile

SCHEMA = "mov2rig.motion/1"
SPACE = dict(
    axes=["right", "up", "toward_camera"],
    units="m",
    handedness="right",
    orientation="world XYZW",
    position="world",
    support=["boot1", "boot-1"],
    velocity="pelvis m/s",
    local_rotation="inverse(parent_world) * world",
)
META = {"id", "source", "pose_hash", "formation", "rate", "velocity", "support"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def check_ids(ids):
    require(
        isinstance(ids, list)
        and 1 <= len(ids) <= 4
        and all(
            isinstance(k, str) and re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,30}", k)
            for k in ids
        )
        and len({k.lower() for k in ids}) == len(ids),
        "Invalid actor IDs",
    )


def gate(report, strict):
    warnings = report["warnings"]
    require(
        isinstance(warnings, list) and all(isinstance(w, str) for w in warnings),
        "Invalid warnings",
    )
    require(
        not report.get("regressions")
        and report["status"] == ("review" if warnings else "checked"),
        "Rejected or inconsistent motion QA",
    )
    require(not (strict and warnings), "Strict mode blocks motion requiring review")


def signals(keys, fps):
    """Floor support inferred from the animated sole, independent of source pixels."""
    root = keys["pelvis"][:, :3].astype(float)
    velocity = np.zeros_like(root)
    if len(root) > 1:
        velocity = np.gradient(root, axis=0) * fps
    support = np.zeros((len(root), 2), bool)
    floor = 0.0
    for j, side in enumerate(SIDES):
        boot = keys["boot" + side]
        sole = boot[:, :3] + Rotation.from_quat(boot[:, 3:]).apply([0, -0.104, 0.054])
        floor = max(floor, float(-sole[:, 1].min()))
        step = np.linalg.norm(np.diff(sole, axis=0), axis=1) * fps
        stable = np.maximum(np.r_[step, 0], np.r_[0, step]) < 0.18
        for a, b in spans((abs(sole[:, 1]) <= 0.035) & stable):
            if b - a + 1 >= max(2, 0.08 * fps):
                support[a : b + 1, j] = True
    lengths = []
    collision = np.zeros(len(root), bool)
    for side in SIDES:
        for first, mid, last, _ in CHAINS:
            for a, b in ((first, mid), (mid, last)):
                delta = keys[a + side][:, :3] - keys[b + side][:, :3]
                lengths.append(np.ptp(np.linalg.norm(delta, axis=1)))
        for name in ("fore", "hand"):
            collision |= clearance(keys, keys[name + side][:, :3])[0] > 0.035
    qa = dict(
        floor_mm=floor * 1000,
        length_range_mm=float(max(lengths)) * 1000,
        angular_alerts=spans(np.r_[False, angles(keys) > 85]),
        body_intervals=spans(collision),
        support_frames=support.sum(axis=0).tolist(),
    )
    return velocity, support, qa


def validate_keys(keys, frames):
    require(
        all(
            keys[k].dtype.kind == "f" and keys[k].dtype.itemsize in (4, 8)
            for k in BONES
        ),
        "Expected floating point transforms",
    )
    validate(keys, frames)


def validate_edits(ops, n):
    require(isinstance(ops, list), "Expected an ordered edit list")
    for op in ops:
        require(isinstance(op, dict), "Invalid edit")
        kind = op.get("op")
        if kind == "trim" and set(op) == {"op", "start", "end"}:
            a, b = op["start"], op["end"]
            require(
                type(a) is type(b) is int and 0 <= a < b <= n, "Invalid half-open trim"
            )
            n = b - a
        elif kind == "loop" and set(op) == {"op", "count"}:
            count = op["count"]
            require(
                type(count) is int and count > 0 and (n > 1 or count == 1),
                "Invalid loop count",
            )
            n = 1 + (n - 1) * count
        elif kind == "speed" and set(op) == {"op", "factor"}:
            factor = op["factor"]
            require(
                type(factor) in (int, float) and math.isfinite(factor) and factor > 0,
                "Speed must be positive and finite",
            )
            # Round the number of intervals half up. Always preserve both endpoints.
            n = 1 + max(
                int(n > 1),
                math.floor(Fraction(n - 1) / Fraction(str(factor)) + Fraction(1, 2)),
            )
        else:
            require(
                kind in ("mirror", "in_place") and set(op) == {"op"},
                "Unknown motion edit",
            )
        require(n <= 1_000_000, "Edit would exceed one million samples")
    return n


def validate_manifest(m, strict):
    require(
        m["schema"] == SCHEMA
        and m["space"] == SPACE
        and type(m["zero"]) is int
        and m["zero"] == 0,
        "Unknown archive schema or space",
    )
    require(
        m["revision"] == fingerprint({k: v for k, v in m.items() if k != "revision"}),
        "Invalid manifest digest",
    )
    check_ids(m["ids"])
    require(set(m["tracks"]) == set(m["ids"]), "Mismatched track IDs")
    require(
        type(m["frames"]) is int
        and m["frames"] > 0
        and type(m["formation"]) is bool
        and isinstance(m["rate"], str)
        and 1 <= Fraction(m["rate"]) <= 240,
        "Invalid motion clock",
    )
    for key in ("sha256", "pose_hash", "qa_hash", "settings_hash"):
        require(is_hash(m[key]), "Invalid " + key)
    require(m["model_hash"] is None or is_hash(m["model_hash"]), "Invalid model digest")
    require(
        m["settings_hash"]
        == fingerprint(
            {
                k: m[k]
                for k in ("ids", "formation", "rate", "refine", "capture_fingerprint")
            }
        ),
        "Inconsistent settings",
    )
    parents = m["ancestors"]
    require(
        isinstance(parents, list)
        and all(is_hash(k) for k in parents)
        and len(set(parents + [m["revision"]])) == len(parents) + 1
        and m["parent"] == (parents[-1] if parents else None),
        "Invalid revision ancestry",
    )
    require(
        type(m["source_frames"]) is int
        and m["source_frames"] > 0
        and validate_edits(m["edits"], m["source_frames"]) == m["frames"]
        and (bool(parents) or not m["edits"]),
        "Inconsistent edit history",
    )
    gate(m, strict)


def check_review(issues, n):
    require(isinstance(issues, dict), "Invalid review")
    for joint, intervals in issues.items():
        require(
            joint in ("identity", "missed", "conflict")
            or (joint.isdecimal() and 0 <= int(joint) < 33),
            "Invalid review joint",
        )
        for a, b in intervals:
            require(
                type(a) is type(b) is int and 0 <= a <= b < n,
                "Invalid warning interval",
            )


def read(path, strict=False):
    """Read every track and validate the whole formation before exposing any arrays."""
    path = Path(path)
    try:
        m = json.loads((path / "manifest.json").read_text())
        validate_manifest(m, strict)
        tracks = {}
        for name in m["ids"]:
            entry = m["tracks"][name]
            check_review(entry["review"], m["frames"])
            file = path / (name + ".npz")
            require(
                not file.is_symlink() and digest(file) == entry["sha256"],
                "Changed track " + name,
            )
            require(
                is_hash(entry["rig_hash"])
                and all(
                    entry["provenance"][k] in ("approved", "automatic", "supplied")
                    for k in ("pose", "rig")
                ),
                "Invalid provenance",
            )
            with np.load(file, allow_pickle=False) as data:
                require(
                    set(data.files) == set(BONES) | META
                    and len(data.files) == len(BONES) + len(META),
                    "Unexpected array set",
                )
                keys = dict(data)
            for k, expected in dict(
                id=name,
                source=m["sha256"],
                rate=m["rate"],
                formation=m["formation"],
                pose_hash=m["pose_hash"],
            ).items():
                require(
                    keys[k].shape == ()
                    and type(keys[k].item()) is type(expected)
                    and keys[k].item() == expected,
                    "Mixed track " + k,
                )
            validate_keys(keys, m["frames"])
            velocity, support, qa = signals(keys, float(Fraction(m["rate"])))
            require(
                keys["velocity"].shape == velocity.shape
                and keys["velocity"].dtype.kind == "f"
                and np.allclose(keys["velocity"], velocity)
                and keys["support"].dtype == bool
                and np.array_equal(keys["support"], support),
                "Stale motion signals",
            )
            # Last-bit variation is expected across numerical libraries.
            joints = entry["skeleton"]
            expected = bvh.skeleton(keys)
            require(len(joints) == len(expected), "Wrong skeleton size")
            for joint, reference in zip(joints, expected):
                offset = joint["offset"]
                require(
                    dict(joint, offset=reference["offset"]) == reference
                    and np.shape(offset) == (3,)
                    and np.allclose(offset, reference["offset"], atol=1e-9, rtol=1e-9),
                    "Incompatible skeleton",
                )
            for metric in ("floor_mm", "length_range_mm"):
                require(
                    math.isclose(entry["qa"][metric], qa[metric], abs_tol=1e-7),
                    "Stale metric",
                )
                qa[metric] = entry["qa"][metric]
            require(entry["qa"] == qa, "Stale motion QA")
            tracks[name] = keys
        return m, tracks
    except (
        KeyError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        IndexError,
        BadZipFile,
        EOFError,
    ) as exc:
        raise ValueError("Malformed motion archive") from exc


def _save(out, m, tracks, strict):
    fps = float(Fraction(m["rate"]))
    for name, keys in tracks.items():
        validate_keys(keys, m["frames"])
        velocity, support, qa = signals(keys, fps)
        keys.update(
            id=name,
            source=m["sha256"],
            pose_hash=m["pose_hash"],
            formation=m["formation"],
            rate=m["rate"],
            velocity=velocity,
            support=support,
        )
        m["tracks"][name].update(qa=qa, skeleton=bvh.skeleton(keys))
        if m["edits"] and (
            qa["floor_mm"] > 8
            or qa["length_range_mm"] > 1
            or qa["angular_alerts"]
            or qa["body_intervals"]
        ):
            m["warnings"].append(name + " needs a physical check")
    if m["edits"] and m["formation"] and len(m["ids"]) > 1:
        roots = [tracks[name]["pelvis"][:, [0, 2]] for name in m["ids"]]
        m["closest_roots_m"] = min(
            float(np.linalg.norm(x - y, axis=1).min())
            for i, x in enumerate(roots)
            for y in roots[:i]
        )
        if m["closest_roots_m"] < 0.48:
            m["warnings"].append("Inspect overlapping performers")
    m["warnings"] = list(dict.fromkeys(m["warnings"]))
    m["status"] = "review" if m["warnings"] else "checked"
    gate(m, strict)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    for name, keys in tracks.items():
        file = out / (name + ".npz")
        np.savez_compressed(file, **keys)
        m["tracks"][name]["sha256"] = digest(file)
    m["revision"] = fingerprint(m)
    validate_manifest(m, strict)
    (out / "manifest.json").write_text(json.dumps(m, indent=2, allow_nan=False))
    return m


def pack(job, out, strict=False, model=None):
    """The only archive operation which opens an original job."""
    from quality import approved_rig, read_pose

    job = Path(job)
    take = load(job)
    report = json.loads((job / "qa.json").read_text())
    gate(report, strict)
    require(
        report["source"] == take["sha256"]
        and report["rate"] == take["rate"]
        and report["frames"] == take["frames"]
        and (
            "pose_hash" not in report or report["pose_hash"] == digest(job / "pose.npz")
        ),
        "Stale QA",
    )
    ids = list(report["tracks"])
    check_ids(ids)
    read_pose(job, take, ids)
    capture_settings = report.get("capture", {})
    recorded = capture_settings.get("model_hash")
    if recorded and model and digest(model) != recorded:
        raise ValueError("Supplied model differs from the capture model")
    settings = dict(
        capture_fingerprint=fingerprint(capture_settings),
        rate=take["rate"],
        formation=report["formation"],
        ids=ids,
        refine=bool(report.get("refine", False)),
    )
    m = dict(
        schema=SCHEMA,
        sha256=take["sha256"],
        frames=take["frames"],
        zero=0,
        source_frames=take["frames"],
        pose_hash=digest(job / "pose.npz"),
        qa_hash=digest(job / "qa.json"),
        settings_hash=fingerprint(settings),
        model_hash=recorded or (digest(model) if model else None),
        space=SPACE,
        **settings,
        status=report["status"],
        warnings=[],
        tracks={},
        edits=[],
        parent=None,
        ancestors=[],
    )
    for warning in report["warnings"]:
        # Only portable QA messages. Never copy arbitrary paths or free-form notes.
        pair = any(
            warning == a + "/" + b + " may share the same detected body"
            for a in ids
            for b in ids
        )
        portable = pair or re.fullmatch(r"[A-Za-z0-9 _.,()-]+", warning)
        m["warnings"].append(warning if portable else "Inspect source QA warning")
    tracks = {}
    for name, detail in report["tracks"].items():
        keys, stage = approved_rig(job, name, take)
        rig_hash = digest(job / (name + ".npz"))
        require(
            stage == m["formation"]
            and detail.get("rig_hash", rig_hash) == rig_hash
            and ("pose_hash" not in report or "rig_hash" in detail),
            "Mixed rig",
        )
        lineage = detail["provenance"]
        require(
            lineage["pose"] == detail["selected"]
            and lineage["rig"] == detail["solve"]
            and all(
                k in ("approved", "automatic", "supplied")
                for k in (lineage["pose"], lineage["rig"])
            )
            and all(re.fullmatch("[A-Za-z0-9_-]+", k) for k in lineage["accepted"]),
            "Inconsistent selection",
        )
        issues = dict(detail.get("review", {}))
        if detail.get("conflicts") or detail.get("choice_conflicts"):
            issues["conflict"] = [
                [c["frame"], c["frame"]] for c in detail.get("conflicts", [])
            ]
            issues["conflict"].extend(
                [a, b] for a, b, _ in detail.get("choice_conflicts", [])
            )
            require(report["status"] == "review", "Unresolved edit conflicts")
        if detail.get("identity"):
            issues["identity"] = detail["identity"]
        missed = (
            report.get("detection", {})
            .get("tracks", {})
            .get(name, {})
            .get("missed_intervals")
        )
        if missed:
            issues["missed"] = missed
        check_review(issues, take["frames"])
        m["tracks"][name] = dict(
            rig_hash=rig_hash,
            review=issues,
            provenance={k: lineage[k] for k in ("pose", "rig", "accepted")},
        )
        tracks[name] = keys
    return _save(out, m, tracks, strict)


def opposite(name):
    bone, sep, finger = name.partition(".")
    if bone.endswith("-1"):
        bone = bone[:-2] + "1"
    elif bone.endswith("1"):
        bone = bone[:-1] + "-1"
    return bone + sep + finger


def resample(keys, time):
    """SLERP world orientations and interpolate offsets in parent coordinates.

    Straight lines between world-space endpoints shorten rotating limbs. Use
    the actual animated offsets so constant links stay rigid and variable
    offsets are not silently replaced by a rest skeleton.
    """
    parents = dict(bvh.HIERARCHY)
    parents.update(core="pelvis", chest="pelvis", neck="chest", head="chest")
    for side in SIDES:
        parents["ear" + side] = "head"
        parents.update({f"f{side}.{i}": "hand" + side for i in range(5)})
    base = np.arange(len(keys["pelvis"]))
    original = {k: Rotation.from_quat(v[:, 3:]) for k, v in keys.items()}
    new = {k: Slerp(base, r)(time) for k, r in original.items()}
    result = {}
    for k, parent in parents.items():
        v = keys[k]
        xyz = v[:, :3].astype(float)
        if parent:
            xyz = original[parent].inv().apply(xyz - keys[parent][:, :3])
        p = np.column_stack([np.interp(time, base, axis) for axis in xyz.T])
        if parent:
            p = result[parent][:, :3] + new[parent].apply(p)
        result[k] = np.column_stack((p, consistent(new[k].as_quat()))).astype(v.dtype)
    return result


# MediaPipe facial triplets and consecutive left/right landmark pairs.
MIRROR = [0, 4, 5, 6, 1, 2, 3, *(i + (1 if i % 2 else -1) for i in range(7, 33))]


def transform(keys, review, op, warnings, name):
    n = len(keys["pelvis"])
    count = validate_edits([op], n)
    kind = op["op"]
    if kind == "mirror":
        # S R S for S=diag(-1,1,1): quaternion vector transforms as det(S) S.
        signs = np.array([-1, 1, 1, 1, -1, -1, 1])
        keys = {
            k: keys[opposite(k)] * signs.astype(keys[opposite(k)].dtype) for k in BONES
        }
        return keys, {
            str(MIRROR[int(k)]) if k.isdecimal() else k: v for k, v in review.items()
        }
    if kind == "in_place":
        root = keys["pelvis"]
        drift = root[:, [0, 2]] - root[0, [0, 2]]
        for v in keys.values():
            v[:, [0, 2]] -= drift
        return keys, review
    if count == n:
        return keys, review
    if kind == "trim":
        time = np.arange(op["start"], op["end"])
        keys = {k: v[time] for k, v in keys.items()}
    elif kind == "speed":
        time = np.linspace(0, n - 1, count)
        keys = resample(keys, time)
    else:
        # Shared endpoint belongs to the previous cycle. Accumulate horizontal
        # displacement once per cycle, retaining relative formation offsets.
        cycle, time = np.divmod(np.arange(count) - 1, n - 1)
        cycle[0], time[0] = 0, -1
        time += 1
        travel = keys["pelvis"][-1, :3] - keys["pelvis"][0, :3]
        travel[1] = 0
        mismatch = False
        for k, v in keys.items():
            mismatch |= np.linalg.norm(v[-1, :3] - travel - v[0, :3]) > 0.02 or abs(
                v[0, 3:] @ v[-1, 3:]
            ) < np.cos(np.deg2rad(5))
            values = v[time]
            values[:, :3] += cycle[:, None] * travel
            values[:, 3:] = consistent(values[:, 3:])
            keys[k] = values
        if mismatch:
            warnings.append(name + " has a loop seam mismatch")
    mapped = {}
    for joint, intervals in review.items():
        mask = np.zeros(count, bool)
        for a, b in intervals:
            mask |= (time >= a) & (time < b + 1)
        if mask.any():
            mapped[joint] = spans(mask)
    return keys, mapped


def edit(path, out, edits, strict=False):
    m, tracks = read(path, strict)
    m["frames"] = validate_edits(edits, m["frames"])
    m["parent"] = m.pop("revision")
    m["ancestors"].append(m["parent"])
    m["edits"].extend(edits)
    for name, data in tracks.items():
        keys = {k: data[k] for k in BONES}
        entry = m["tracks"][name]
        for op in edits:
            keys, entry["review"] = transform(
                keys, entry["review"], op, m["warnings"], name
            )
        tracks[name] = keys
    return _save(out, m, tracks, strict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("pack", "check", "edit", "bvh"):
        cmd = commands.add_parser(name)
        cmd.add_argument(
            "path",
            type=Path,
            help="selected job" if name == "pack" else "motion archive",
        )
        cmd.add_argument("--strict", action="store_true")
        if name != "check":
            cmd.add_argument("out", type=Path, help="new output directory")
        if name == "pack":
            cmd.add_argument("--model", type=Path, help="record a model digest only")
        elif name == "edit":
            cmd.add_argument("edits", type=Path, help="ordered JSON list of edits")
        elif name == "bvh":
            cmd.add_argument("--in-place", action="store_true")
            cmd.add_argument("--only", nargs="+")
    a = parser.parse_args()
    if a.command == "pack":
        m = pack(a.path, a.out, a.strict, a.model)
    elif a.command == "check":
        m, _ = read(a.path, a.strict)
    elif a.command == "edit":
        m = edit(a.path, a.out, json.loads(a.edits.read_text()), a.strict)
    else:
        m = bvh.export(a.path, a.out, a.in_place, a.strict, a.only)
    print(m["revision"], m["status"], m["frames"], "frames", m["warnings"])


if __name__ == "__main__":
    main()
