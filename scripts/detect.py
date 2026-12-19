"""Find persistent performers and assign IDs using MediaPipe pose detections."""

import argparse
import json
import zipfile
from pathlib import Path
from fractions import Fraction
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import linear_sum_assignment
from source import load


def detector(path):
    from ai_edge_litert.interpreter import Interpreter

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            data = z.read("mediapipe/modules/pose_detection/pose_detection.tflite")
    else:
        data = Path(path).read_bytes()
    net = Interpreter(model_content=data, num_threads=1)
    net.allocate_tensors()
    inp = net.get_input_details()[0]
    outs = {int(np.prod(d["shape"])): d["index"] for d in net.get_output_details()}
    if list(inp["shape"]) != [1, 224, 224, 3] or not {2254, 2254 * 12} <= outs.keys():
        raise ValueError(
            "Expected the float 224x224 MediaPipe pose detector or its wheel"
        )
    centers = np.array(
        [
            [(x + 0.5) * s, (y + 0.5) * s]
            for s, k in [(8, 2), (16, 2), (32, 6)]
            for y in range(224 // s)
            for x in range(224 // s)
            for _ in range(k)
        ]
    )

    def predict(im, center, side):
        sc = 224 / side
        mat = np.column_stack((np.eye(2) * sc, 112 - np.array(center) * sc))
        tile = cv2.warpAffine(im, mat, (224, 224))
        net.set_tensor(
            inp["index"],
            np.ascontiguousarray(tile[None, :, :, ::-1], dtype="f") / 127.5 - 1,
        )
        net.invoke()
        scores = net.get_tensor(outs[2254]).ravel()
        coords = net.get_tensor(outs[2254 * 12]).reshape(-1, 6, 2)
        keep = scores > -0.65
        pts = (coords[keep, 2:] + centers[keep, None, :] - 112) / sc + center
        return np.column_stack(
            (
                pts[:, 0],
                2 * np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1),
                1 / (1 + np.exp(-scores[keep])),
                pts[:, 2],
            )
        )

    return predict


def people(im, predict):
    h, w = im.shape[:2]
    tiles = [((w / 2, h / 2), max(w, h))]
    if w > h * 1.1:
        tiles += [
            ((x, h / 2), h * 1.04)
            for x in np.linspace(h * 0.49, w - h * 0.49, int(np.ceil(w / h * 2)) - 1)
        ]
    cand = np.vstack([predict(im, c, s) for c, s in tiles])
    cand = cand[
        (cand[:, 0] >= 0)
        & (cand[:, 0] < w)
        & (cand[:, 1] >= 0)
        & (cand[:, 1] < h)
        & (cand[:, 2] > max(h * 0.14, 32))
        & (cand[:, 2] < h * 1.7)
    ]
    out = []
    while len(cand):
        best = cand[cand[:, 3].argmax()]
        d = np.linalg.norm(cand[:, :2] - best[:2], axis=1)
        close = (d < 0.12 * np.minimum(cand[:, 2], best[2])) & (
            np.linalg.norm(cand[:, 4:] - best[4:], axis=1) < 0.14 * best[2]
        )
        row = np.average(cand[close], weights=cand[close, 3] ** 3, axis=0)
        row[3] = best[3]
        out.append(row)
        cand = cand[~close]
    return np.asarray(out).reshape(-1, 6)


def select(candidates):
    keep = []
    for d in sorted(np.asarray(candidates), key=lambda a: -a[3]):
        if d[3] < 0.51:
            continue
        if any(np.linalg.norm(d[:2] - v[:2]) < max(d[2], v[2]) * 0.157 for v in keep):
            continue
        keep.append(d)
    return np.asarray(keep).reshape(-1, 6)


def descriptor(image, row, infer=None):
    """Short-lived torso hue/saturation and visible segment ratios."""
    x, y, height = row[:3]
    geometry = np.full(10, np.nan)
    if infer is not None:
        pose = infer(image, (x, y, height * 0.91), False)
        if np.min(pose[[11, 12, 23, 24], 3]) < 0.6:
            return None
        x, y = pose[[11, 12, 23, 24], :2].mean(0)
        for i, (a, b) in enumerate(
            (
                (11, 12),
                (23, 24),
                (11, 13),
                (12, 14),
                (13, 15),
                (14, 16),
                (23, 25),
                (24, 26),
                (25, 27),
                (26, 28),
            )
        ):
            if min(pose[a, 3], pose[b, 3]) > 0.65:
                geometry[i] = np.linalg.norm(pose[a, :2] - pose[b, :2]) / height
    else:
        y -= 0.115 * height
    w, h = 0.062 * height, 0.081 * height
    if x - w < 0 or y - h < 0 or x + w >= image.shape[1] or y + h >= image.shape[0]:
        return None
    patch = image[int(y - h) : int(y + h), int(x - w) : int(x + w)]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256])
    return hist / hist.sum(), hsv[:, :, 2].mean(), geometry


def appearance(profiles, observations):
    penalty = np.zeros((len(profiles), len(observations)))
    for i, ref in enumerate(profiles):
        if ref is None:
            continue
        separation = min(
            (
                cv2.compareHist(ref[0], other[0], cv2.HISTCMP_BHATTACHARYYA)
                for k, other in enumerate(profiles)
                if k != i and other is not None
            ),
            default=0.0,
        )
        for j, item in enumerate(observations):
            if item is None:
                continue
            distance = cv2.compareHist(ref[0], item[0], cv2.HISTCMP_BHATTACHARYYA)
            light = max(0.0, 1 - abs(item[1] - ref[1]) / 64)
            penalty[i, j] = 0.24 * separation * light * distance
            delta = np.abs(ref[2] - item[2])
            if np.isfinite(delta).sum() >= 4:
                penalty[i, j] += min(0.05, np.nanmedian(delta))
    return penalty


def assign(cost, n):
    """Forbid each winning edge in turn, ignoring dummy-column permutations."""
    rows, cols = linear_sum_assignment(cost)
    best = cost[rows, cols].sum()
    disputed = set()
    margin = np.inf
    for i, j in enumerate(cols):
        if j >= n:
            continue
        alt = cost.copy()
        alt[i, j] = np.inf
        _, other = linear_sum_assignment(alt)
        gap = alt[rows, other].sum() - best
        margin = min(margin, gap)
        if gap < 0.032:
            disputed.update(np.flatnonzero(np.minimum(cols, n) != np.minimum(other, n)))
    return cols, disputed, margin


def match_dense(obs, frames, first, rate, features, guide):
    count = len(first)
    state = obs[frames[0]][first, :3].copy()
    last = np.full(count, frames[0])
    velocity = np.zeros((count, 2))
    profiles = [None] * count
    matches, conflicts, margins = {}, {}, {}
    for f in frames:
        det = obs[f]
        dt = (f - last) / rate
        pred = state[:, :2] + velocity * np.clip(dt[:, None], -0.36, 0.36)
        if guide is not None:
            # Longer temporal spacing damps frame-to-frame velocity noise.
            # Trust it more as a missed observation ages. A missed actor must
            # be able to rejoin even after moving beyond its velocity gate.
            weight = np.clip(0.25 + abs(dt), 0.25, 0.92)
            pred += weight[:, None] * (guide[f, :, :2] - pred)
        size = state[:, None, 2]
        cost = (
            np.linalg.norm((det[None, :, :2] - pred[:, None]) * [1, 1.18], axis=2)
            / size
        )
        cost += 0.24 * abs(np.log(det[None, :, 2] / size)) + 0.14 * (
            1 - det[None, :, 3]
        )
        # A single merged detection can conceal the second torso.
        # Freeze profiles even if only the prediction indicates overlap.
        desc = list(features.get(f, [None] * len(det)))
        for j, row in enumerate(det):
            if np.sum(np.linalg.norm(pred - row[:2], axis=1) < 0.32 * row[2]) > 1:
                desc[j] = None
        cost += np.minimum(0.075, appearance(profiles, desc))
        gate = 0.156 + np.minimum(abs(dt), 0.7) * 0.27
        cols, uncertain, margin = assign(
            np.column_stack([cost] + [gate] * count), len(det)
        )
        if f == frames[0]:
            cols, uncertain = first, set()
        matches[f] = np.where(cols < len(det), cols, -1)
        conflicts[f] = uncertain
        if np.isfinite(margin):
            margins[f] = round(float(margin), 5)
        for i, j in enumerate(cols):
            if j >= len(det) or i in uncertain:
                conflicts[f].add(i)
                continue
            row = det[j]
            if dt[i]:
                velocity[i] = 0.5 * velocity[i] + 0.5 * (row[:2] - state[i, :2]) / dt[i]
            state[i, :2] = row[:2]
            state[i, 2] += 0.23 * (row[2] - state[i, 2])
            last[i] = f
            if desc[j] is not None and i not in uncertain:
                profiles[i] = desc[j]
    return matches, conflicts, margins


def dense_tracks(obs, frames, seed, count, rate, features, guide):
    from capture import spans

    tracks = [{} for _ in range(count)]
    flags = np.zeros((frames[-1] + 1, count), bool)
    margins = {}
    first = np.argsort(obs[frames[seed]][:count, 0])
    for seq in (frames[seed:], frames[: seed + 1][::-1]):
        forward, uncertain, gaps = match_dense(obs, seq, first, rate, features, guide)
        margins.update(gaps)
        end = max(i for i, f in enumerate(seq) if not uncertain[f])
        reverse_seed = forward[seq[end]]
        if guide is not None:
            for i in range(len(seq) - 1, end, -1):
                f = seq[i]
                if len(obs[f]) < count:
                    continue
                delta = guide[f, :, None, :2] - obs[f][None, :, :2]
                cost = np.linalg.norm(delta, axis=2) / guide[f, :, None, 2]
                row, col = linear_sum_assignment(cost)
                if cost[row, col].max() < 0.12:
                    end, reverse_seed = i, col
                    break
        reverse, back, _ = match_dense(
            obs, seq[: end + 1][::-1], reverse_seed, rate, features, guide
        )
        for f in seq:
            for i, j in enumerate(forward[f]):
                if (
                    j < 0
                    or i in uncertain[f]
                    or f not in reverse
                    or i in back[f]
                    or reverse[f][i] != j
                ):
                    flags[f, i] = True
                else:
                    tracks[i][f] = obs[f][j]
    # Preserve the lower-frequency motion in long unresolved spans rather
    # than extrapolating a constant crop over the remainder of a shot.
    fallback = {}
    if guide is not None:
        for i, t in enumerate(tracks):
            for a, b in spans(flags[:, i]):
                if b - a + 1 > 0.4 * rate:
                    fallback.setdefault(chr(65 + i), []).append([a, b])
                    for f in range(a, b + 1):
                        t[f] = guide[f, i] * [1.0, 1.0, 1 / 0.91]
    if any(not t for t in tracks):
        raise ValueError("Identity unresolved throughout clip. Provide anchors.")
    return tracks, dict(
        disputed={chr(65 + i): spans(flags[:, i]) for i in range(count)},
        coarse_fallback=fallback,
        minimum_margin=min(margins.values(), default=None),
        dense=True,
    )


def track(rows, rate, count=None, features=None):
    # Only complete, confident detections vote for cast size. Reject transient duplicates.
    if len(rows) < 2 or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Use two or more sampled frames and a positive rate")
    obs = {f: select(np.array(r)) for f, r in rows.items()}
    frames = sorted(obs)
    votes = np.array([sum(r[:, 3] >= 0.81) for r in obs.values()])
    if count is None:
        count = int(np.percentile(votes, 65, method="nearest"))
    if not 1 <= count <= 4:
        raise ValueError(
            "Cannot establish a persistent cast of 1 to 4 performers. Inspect the clip and provide anchors."
        )
    choices = [
        i
        for i, f in enumerate(frames)
        if len(obs[f]) >= count and obs[f][count - 1, 3] > 0.68
    ]
    if not choices:
        raise ValueError("No clear frame for all performers. Provide manual anchors.")
    seed = choices[0]
    first = obs[frames[seed]][:count]
    first = first[np.argsort(first[:, 0])]
    diagnostics = {}
    if features is not None:
        stride = max(1, round(rate / 8))
        sparse = {f: rows[f] for f in frames if f % stride == 0 or f == frames[-1]}
        guide = None
        if len(sparse) >= 2:
            try:
                anchors, summary = track(sparse, rate, count)
            except ValueError:
                pass
            else:
                if summary["seed"] == frames[seed]:
                    guide = np.empty((frames[-1] + 1, count, 3))
                    for j, t in enumerate(anchors.values()):
                        a = np.array(t)
                        for k in range(3):
                            guide[frames, j, k] = np.interp(
                                frames, a[:, 0], a[:, k + 1]
                            )
        tracks, diagnostics = dense_tracks(
            obs, frames, seed, count, rate, features, guide
        )
    else:
        tracks = [{frames[seed]: d} for d in first]
        for steps in (range(seed + 1, len(frames)), range(seed - 1, -1, -1)):
            last = np.repeat(frames[seed], count)
            state = first[:, :3].copy()
            v = np.zeros((count, 2))
            for i in steps:
                f = frames[i]
                det = obs[f]
                dt = (f - last) / rate
                predict = state[:, :2] + v * np.clip(dt[:, None], -0.36, 0.36)
                delta = det[None, :, :2] - predict[:, None]
                height = state[:, None, 2]
                distance = np.linalg.norm(delta * [1, 1.18], axis=2) / height
                size = np.abs(np.log(det[None, :, 2] / height))
                cost = distance + 0.24 * size + 0.14 * (1 - det[None, :, 3])
                gate = 0.156 + np.minimum(abs(dt), 0.7) * 0.27
                cost = np.column_stack(
                    (cost, np.broadcast_to(gate[:, None], (count, count)))
                )
                for j, k in zip(*linear_sum_assignment(cost)):
                    if k >= len(det):
                        continue
                    row = det[k]
                    tracks[j][f] = row
                    speed = (row[:2] - state[j, :2]) / dt[j]
                    v[j] = 0.5 * v[j] + 0.5 * speed
                    state[j, :2] = row[:2]
                    state[j, 2] += 0.23 * (row[2] - state[j, 2])
                    last[j] = f
    result = {}
    report = {"seed": frames[seed], "count": count, "tracks": {}, **diagnostics}
    step = max(1, np.median(np.diff(frames)))
    for j, t in enumerate(tracks):
        name = chr(65 + j)
        omitted = diagnostics.get("coarse_fallback", {}).get(name, [])
        keys = sorted(t)
        a = np.stack(
            [np.interp(frames, keys, [t[f][k] for f in keys]) for k in range(3)], 1
        )
        # The detector's circumscribed diameter includes a margin above and below the body.
        s = max(0.4, rate / step)
        a[:, :2] = gaussian_filter1d(
            a[:, :2], max(0.45, 0.082 * s), axis=0, mode="nearest"
        )
        a[:, 2] = 0.91 * gaussian_filter1d(
            median_filter(a[:, 2], size=2 * round(0.25 * s) + 1, mode="nearest"),
            max(0.8, 0.3 * s),
            mode="nearest",
        )
        a[:, 2] = np.maximum(32, a[:, 2])
        result[name] = [[int(f), *row.round(3).tolist()] for f, row in zip(frames, a)]
        keys = [f for f in keys if not any(a <= f <= b for a, b in omitted)]
        gaps = [
            [x + 1, y - 1]
            for x, y in zip([-1] + keys, keys + [frames[-1] + 1])
            if y - x > 1.5 * step
        ]
        report["tracks"][name] = {
            "hits": len(keys),
            "samples": len(frames),
            "missed_intervals": gaps,
        }
    return result, report


def detect(job, model, count=None, stride=None, refine=False, landmark=None):
    m = load(job)
    rate = float(Fraction(m["rate"]))
    step = stride if stride is not None else max(1, round(rate / 8))
    if step < 1:
        raise ValueError("Stride must be positive")
    sparse_step = step
    features = None
    if refine:
        from capture import model as predictor

        infer = predictor(landmark) if landmark else None
        features = {}
        step = 1
    predict = detector(model)
    cap = cv2.VideoCapture(str(job / "source.mp4"))
    rows = {}
    try:
        for f in range(m["frames"]):
            if not cap.grab():
                raise ValueError(f"Frame {f} could not be read")
            if f % step == 0 or f == m["frames"] - 1:
                image = cap.retrieve()[1]
                rows[f] = people(image, predict)
                if refine:
                    det = select(rows[f])
                    features[f] = []
                    for i, row in enumerate(det):
                        distance = np.linalg.norm(det[:, :2] - row[:2], axis=1)
                        overlap = np.any(
                            (np.arange(len(det)) != i)
                            & (distance < 0.32 * np.maximum(row[2], det[:, 2]))
                        )
                        features[f].append(
                            None if overlap else descriptor(image, row, infer)
                        )
    finally:
        cap.release()
    # Dense crossings have not passed the reviewed timing gate. Use them
    # for independent diagnostics only, never to replace selected crops.
    sparse = {
        i: r for i, r in rows.items() if i % sparse_step == 0 or i == m["frames"] - 1
    }
    anchors, report = track(sparse, rate, count)
    if refine:
        try:
            candidate, dense = track(rows, rate, report["count"], features)
        except ValueError as exc:
            report["identity_audit"] = {"error": str(exc), "selected": False}
            report["disputed"] = {k: [[0, m["frames"] - 1]] for k in anchors}
        else:
            report["identity_audit"] = dict(dense, selected=False)
            if dense["seed"] == report["seed"]:
                report["disputed"] = dense["disputed"]
                (job / "anchors.proposal.json").write_text(json.dumps(candidate))
            else:
                report["disputed"] = {k: [[0, m["frames"] - 1]] for k in anchors}
    (job / "anchors.auto.json").write_text(json.dumps(anchors))
    (job / "tracking.json").write_text(
        json.dumps(dict(report, source=m["sha256"]), indent=2)
    )
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--count", type=int)
    p.add_argument("--stride", type=int)
    p.add_argument("--refine", action="store_true")
    p.add_argument("--landmark", type=Path)
    detect(**vars(p.parse_args()))
