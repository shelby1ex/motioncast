"""Prepare paired raw/overlay frames for occlusions. Store the exact back-projection for edits."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import cv2
import numpy as np
from source import load


def groups(log, minimum):
    spans = sorted(
        (a, b, key)
        for key, entries in log.items()
        for a, b in entries
        if b - a + 1 >= minimum
    )
    merged = []
    for a, b, key in spans:
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(b, merged[-1][1])
            merged[-1][2].append(key)
        else:
            merged.append([a, b, [key]])
    return merged


def packet(args):
    """Create local synchronized sheets from solved candidates, never validation labels."""
    from quality import read_pose, EDGES
    from solve import solve
    from source import digest
    from viewer import timeline

    job = args.job
    m = load(job)
    rate = float(Fraction(m["rate"]))
    selected, _, ids = read_pose(job, m)
    with np.load(job / "candidate.npz", allow_pickle=False) as archive:
        if str(archive["source"]) != m["sha256"] or list(archive["ids"]) != ids:
            raise ValueError("Stale candidate")
        proposal = archive["proposal"] if "proposal" in archive else archive["pose"]
        boxes = archive["boxes"]
    review = timeline(job, m, ids)
    report = json.loads((job / "qa.json").read_text())
    if "candidate_hash" in report and report["candidate_hash"] != digest(
        job / "candidate.npz"
    ):
        raise ValueError("Changed candidate archive")
    baseline = read_pose(args.baseline, m, ids)[0] if args.baseline else None
    tasks = []
    conflicts = set()
    for j, name in enumerate(ids):
        conflicts.update(
            (j, c["frame"], c["frame"])
            for c in report["tracks"][name].get("conflicts", [])
        )
        events = {
            (a, b)
            for a, b, state, _ in review[name]["events"]
            if state
            not in (
                "edited",
                "fallback",
                "unresolved",
                "joint divergence",
                "reference check",
            )
        }
        events.update(
            tuple(entry["frames"]) for entry in report["tracks"][name]["retries"]
        )
        for a, b in sorted(events or {(0, m["frames"] - 1)}):
            tasks.append((j, a, b))
    if args.limit < 1:
        raise ValueError("Choose a positive limit")
    args.out.mkdir(parents=True, exist_ok=False)
    size = 240
    labels = [
        "Source",
        "Selected projection",
        "Baseline",
        "Candidate",
        "Candidate front",
        "Candidate side",
    ]
    if report.get("agent_mode"):
        labels[-2:] = ["Rig proposal front", "Rig proposal side"]
    result = {}
    raw = cv2.VideoCapture(str(job / "source.mp4"))
    rigs = {}
    try:
        for j, a, b in sorted(
            set(tasks) | conflicts, key=lambda x: (x not in conflicts, x[1], x)
        )[: args.limit]:
            name = ids[j]
            if j not in rigs and report.get("agent_mode"):
                file = job / (name + ".proposal.npz")
                if digest(file) != report["tracks"][name]["rig_proposal_hash"]:
                    raise ValueError("Changed rig proposal")
                with np.load(file, allow_pickle=False) as archive:
                    rigs[j] = dict(archive)
            if j not in rigs:
                rigs[j] = solve(
                    proposal[:, j],
                    boxes[:, j],
                    rate,
                    False,
                    spatial=report["formation"],
                )
            rig = rigs[j]
            frames = sorted(
                {max(0, a - 1), a, (a + b) // 2, b, min(m["frames"] - 1, b + 1)}
            )
            sheet = np.full((len(frames) * size, 6 * size, 3), 24, dtype=np.uint8)
            for r, f in enumerate(frames):
                raw.set(cv2.CAP_PROP_POS_FRAMES, f)
                ok, image = raw.read()
                if not ok:
                    raise ValueError("Missing source frame")
                x, y, h = boxes[f, j]
                sc = size / (1.3 * h)
                matrix = np.float32(
                    [[sc, 0, size / 2 - sc * x], [0, sc, size / 2 - sc * y]]
                )
                crop = cv2.warpAffine(image, matrix, (size, size))
                for c, label in enumerate(labels):
                    tile = sheet[r * size : (r + 1) * size, c * size : (c + 1) * size]
                    if c < 4:
                        pose = (None, selected, baseline, proposal)[c]
                        if c == 0 or pose is not None:
                            tile[:] = crop
                        if pose is not None:
                            points = cv2.transform(pose[f, j, None, :, :2], matrix)[
                                0
                            ].astype(int)
                            for u, v, _ in EDGES:
                                cv2.line(
                                    tile,
                                    tuple(points[u]),
                                    tuple(points[v]),
                                    (64, 233, 249),
                                    2,
                                )
                        elif c:
                            label = "No baseline"
                    else:

                        def point(link):
                            coord = rig[link][f, :3]
                            axis = 0 if c == 4 else 2
                            return (
                                int(120 + 94 * (coord[axis] - rig["pelvis"][f, axis])),
                                int(218 - 94 * coord[1]),
                            )

                        cv2.line(tile, (0, 218), (239, 218), (130, 130, 130))
                        for side, color in (
                            ("1", (64, 233, 249)),
                            ("-1", (240, 153, 89)),
                        ):
                            for chain in (
                                [
                                    "head",
                                    "chest",
                                    "arm" + side,
                                    "fore" + side,
                                    "hand" + side,
                                ],
                                [
                                    "chest",
                                    "pelvis",
                                    "thigh" + side,
                                    "shin" + side,
                                    "boot" + side,
                                ],
                            ):
                                cv2.polylines(
                                    tile,
                                    [np.int32([point(k) for k in chain])],
                                    False,
                                    color,
                                    2,
                                )
                    cv2.rectangle(tile, (0, 0), (size, 22), (24, 24, 24), -1)
                    cv2.putText(
                        tile,
                        f"#{f} {label}",
                        (4, 16),
                        0,
                        0.45,
                        (235, 235, 235),
                        1,
                        cv2.LINE_AA,
                    )
            filename = f"{name}_{a}-{b}.jpg"
            if not cv2.imwrite(str(args.out / filename), sheet):
                raise IOError(filename)
            result[filename] = dict(
                id=name,
                frames=frames,
                columns=labels,
                baseline=baseline is not None,
                sha256=digest(args.out / filename),
            )
    finally:
        raw.release()
    (args.out / "index.json").write_text(json.dumps(result, indent=2))


def run(args):
    if getattr(args, "packet", False):
        return packet(args)
    j = args.job
    m = load(j)
    gaps = json.loads((j / "gaps.json").read_text())
    with np.load(j / "pose.npz") as keys:
        if str(keys["source"]) != m["sha256"]:
            raise ValueError("Stale capture")
        ids = list(keys["ids"])
        boxes = keys["boxes"]
    if args.min_seconds < 0 or args.limit < 1:
        raise ValueError("Choose a positive limit and nonnegative time")
    fps = float(Fraction(m["rate"]))
    tasks = [
        (who, a, b, ks)
        for who, log in gaps.items()
        for a, b, ks in groups(log, max(1, args.min_seconds * fps))
    ]
    tasks.sort(key=lambda t: t[1] - t[2])
    raw = cv2.VideoCapture(str(j / "source.mp4"))
    overlay = cv2.VideoCapture(str(j / "overlay.mp4"))
    if not raw.isOpened() or not overlay.isOpened():
        raise ValueError("Run overlay.py first")
    result = {}
    args.out.mkdir(parents=True, exist_ok=False)
    size = 300
    for who, a, b, ks in tasks[: args.limit]:
        frames = sorted(
            set([max(0, a - 2), a, (a + b) // 2, b, min(m["frames"] - 1, b + 2)])
        )
        sheet = np.zeros((2 * size + 34, len(frames) * size, 3), "uint8")
        fname = f"{who}_{a}-{b}.jpg"
        record = {"id": who, "missing": sorted(set(map(int, ks))), "columns": []}
        for c, i in enumerate(frames):
            x, y, h = boxes[i, ids.index(who)]
            side = 1.28 * h
            x0 = x - side / 2
            y0 = y - side / 2
            sc = size / side
            M = np.float32([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
            for cap, offset in [(raw, 34), (overlay, 34 + size)]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f"Cannot read frame {i}")
                sheet[offset : offset + size, c * size : (c + 1) * size] = (
                    cv2.warpAffine(im, M, (size, size))
                )
            caption = f"{who}  #{i}  {i / fps:.2f}s"
            cv2.putText(
                sheet,
                caption,
                (c * size + 8, 24),
                0,
                0.6,
                (60, 190, 245) if a <= i <= b else (212, 225, 234),
                1,
                cv2.LINE_AA,
            )
            record["columns"].append(
                dict(
                    frame=i,
                    source_origin=[float(x0), float(y0)],
                    px_per_tile_pixel=float(1 / sc),
                )
            )
        if not cv2.imwrite(
            str(args.out / fname), sheet, [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise IOError(fname)
        result[fname] = record
    raw.release()
    overlay.release()
    (args.out / "index.json").write_text(json.dumps(result, indent=2))
    print(
        f"{len(result)} of {len(tasks)} flagged intervals in {args.out}. Check all tracks visually, including those without flags."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-seconds", type=float, default=0.15)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--packet", action="store_true")
    p.add_argument("--baseline", type=Path)
    run(p.parse_args())
