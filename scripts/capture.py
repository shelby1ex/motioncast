"""Extract MediaPipe Full landmarks at keyed crops. Coordinates are in the upright source pixels."""

from pathlib import Path
import json
import argparse
import re
import zipfile
from fractions import Fraction
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from source import load, digest
from edits import apply


def crops(path, m):
    anchors = json.loads(Path(path).read_text())
    n = m["frames"]
    if not anchors or not all(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,30}", k) for k in anchors
    ):
        raise ValueError("Use unique short ASCII track names starting with a letter.")
    keys = {k.lower() for k in anchors}
    if keys & {
        "source",
        "take",
        "pose",
        "overlay",
        "raw",
        "candidate",
        "retry",
        "observed",
        "input-pose",
    } or len(keys) != len(anchors):
        raise ValueError("Reserved or repeated track names. Use A, B, C, D.")
    boxes = []
    for k, rows in anchors.items():
        arr = np.asarray(rows, dtype=float)
        if (
            arr.ndim != 2
            or arr.shape[1] != 4
            or len(arr) == 0
            or np.any(arr[:, 0] % 1)
            or not np.isfinite(arr).all()
            or np.any(np.diff(arr[:, 0]) <= 0)
            or arr[:, 0].min() < 0
            or arr[:, 0].max() >= n
            or arr[:, 3].min() < 32
        ):
            raise ValueError("Invalid frame, cx, cy, height rows for " + k)
        boxes.append(
            np.stack(
                [np.interp(np.arange(n), arr[:, 0], col) for col in arr[:, 1:].T], 1
            )
        )
    return list(anchors), np.stack(boxes, 1)


def model(path):
    from ai_edge_litert.interpreter import Interpreter

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            data = z.read("mediapipe/modules/pose_landmark/pose_landmark_full.tflite")
    else:
        data = Path(path).read_bytes()
    it = Interpreter(model_content=data, num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    if list(inp["shape"]) != [1, 256, 256, 3] or inp["dtype"] != np.float32:
        raise ValueError("Expected full float 256x256 pose landmark model")
    outputs = {int(np.prod(d["shape"])): d["index"] for d in it.get_output_details()}
    if not {195, 117, 1}.issubset(outputs):
        raise ValueError("Unexpected landmark outputs")
    flip = np.array(
        [
            0,
            4,
            5,
            6,
            1,
            2,
            3,
            8,
            7,
            10,
            9,
            *np.arange(11, 33).reshape(11, 2)[:, ::-1].ravel(),
        ]
    )

    def predict(im, box, mirror):
        x, y, size = box
        k = 256 / (size * 1.24)
        crop = cv2.warpAffine(
            im, np.float32([[k, 0, 128 - k * x], [0, k, 128 - k * y]]), (256, 256)
        )
        if mirror:
            crop = crop[:, ::-1]
        it.set_tensor(
            inp["index"], np.ascontiguousarray(crop[None, :, :, ::-1], dtype="f") / 255
        )
        it.invoke()
        a = it.get_tensor(outputs[195]).reshape(-1, 5)[:33]
        b = it.get_tensor(outputs[117]).reshape(-1, 3)[:33]
        if mirror:
            a = a[flip]
            b = b[flip]
            a[:, 0] = 255 - a[:, 0]
        pt = (a[:, :2] - 128) / k + [x, y]
        conf = np.minimum(*((1 / (1 + np.exp(-np.clip(a[:, 3:], -35, 35)))).T))
        conf *= float(it.get_tensor(outputs[1]).flat[0])
        err = np.linalg.norm(pt[23:25].mean(0) - [x, y]) / size
        conf *= np.exp(-(max(0.0, err - 0.1) ** 2) / 0.0144)
        return np.column_stack((pt, -b[:, 2], conf))

    return predict


def spans(mask):
    e = np.diff(np.r_[0, mask.astype(int), 0])
    return [
        [int(a), int(b) - 1]
        for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))
    ]


def run(args):
    job = Path(args.job)
    m = load(job)
    n = m["frames"]
    f = float(Fraction(m["rate"]))
    ids, boxes = crops(args.anchors, m)
    fn = job / "raw.npz"
    if args.reuse:
        with np.load(fn) as old:
            if (
                list(old["ids"]) != ids
                or not np.array_equal(old["boxes"], boxes)
                or str(old["source"]) != m["sha256"]
            ):
                raise ValueError("Changed crops or clip. Run inference again.")
            raw = old["raw"]
    else:
        if not args.model:
            raise SystemExit("Pass --model with the full .tflite or its .whl")
        infer = model(args.model)
        cap = cv2.VideoCapture(str(job / "source.mp4"))
        raw = np.empty((n, len(ids), 33, 4), np.float32)
        for i in range(n):
            if i % 50 == 0:
                print(f"Landmarks {i} / {n}", flush=True)
            ok, im = cap.read()
            if not ok:
                raise RuntimeError(f"Decode failed at {i}")
            for j, box in enumerate(boxes[i]):
                r = infer(im, box, False)
                if args.mirror:
                    b = infer(im, box, True)
                    alpha = b[:, 3:] / (r[:, 3:] + b[:, 3:] + 1.0e-6)
                    inconsistent = (
                        np.linalg.norm(r[:, :2] - b[:, :2], axis=1) > 0.09 * box[2]
                    )
                    alpha[inconsistent] = alpha[inconsistent] > 0.5
                    r = r * (1 - alpha) + b * alpha
                    r[inconsistent, 3] *= 0.64
                raw[i, j] = r
        cap.release()
        np.savez_compressed(
            fn,
            raw=raw,
            ids=ids,
            boxes=boxes,
            source=m["sha256"],
            model_hash=digest(Path(args.model)),
            mirror=bool(args.mirror),
        )
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite landmark data")
    edits = json.loads(Path(args.edits).read_text()) if args.edits else {}
    clean, _ = apply(raw, ids, edits, m["width"], m["height"])
    if getattr(args, "agent", False):
        np.savez_compressed(
            job / "observed.npz", pose=clean, ids=ids, boxes=boxes, source=m["sha256"]
        )
    issues = {}
    for j, name in enumerate(ids):
        r = clean[:, j]
        q = boxes[:, j, 2]
        mandatory = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
        log = {}
        for k in range(33):
            data = r[:, k, :3].copy()
            v = r[:, k, 3] >= 0.32
            v &= (
                (data[:, 0] >= 0)
                & (data[:, 0] < m["width"])
                & (data[:, 1] >= 0)
                & (data[:, 1] < m["height"])
            )
            step = np.linalg.norm(np.diff(data[:, :2], axis=0), axis=1) / q[1:]
            if n >= 3 and not getattr(args, "agent", False):
                snap = np.linalg.norm(data[2:, :2] - data[:-2, :2], axis=1) / q[1:-1]
                v[1:-1] &= ~(
                    (step[1:] > 0.14 * 30 / f)
                    & (step[:-1] > 0.14 * 30 / f)
                    & (snap < 0.08)
                    & (r[1:-1, k, 3] < 0.9999)
                )
            if k in mandatory and np.sum(v) < min(n, max(2, 0.24 * n)):
                raise ValueError(
                    f"{name} joint {k} mostly unobserved. Review the crops, visibility or use another detector."
                )
            if k in mandatory and not v.all():
                log[str(k)] = spans(~v)
            r[~v, k, 3] = 0
            if v.any():
                for d in range(3):
                    data[:, d] = np.interp(np.arange(n), np.flatnonzero(v), data[v, d])
            for d in range(3):
                sigma = (
                    (0.025 if k in (13, 14, 15, 16, 19, 20, 27, 28) else 0.038)
                    if d < 2
                    else 0.053
                )
                r[:, k, d] = (
                    data[:, d]
                    if getattr(args, "agent", False)
                    else smooth(data[:, d], max(0.38, sigma * f), mode="nearest")
                )
        issues[name] = log
    clean, _ = apply(clean, ids, edits, m["width"], m["height"])
    np.savez_compressed(
        job / "pose.npz", pose=clean, ids=ids, boxes=boxes, source=m["sha256"]
    )
    (job / "gaps.json").write_text(json.dumps(issues, indent=2))
    print(
        "Longest inferred runs in frames",
        {
            k: max([e - b + 1 for spans_ in v.values() for b, e in spans_] + [0])
            for k, v in issues.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("anchors")
    p.add_argument("--model")
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--edits")
    run(p.parse_args())
