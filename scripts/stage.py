"""Reconstruct a shared stage from a steady, full-body shot. World Z points toward the lens."""

import itertools
import numpy as np
from scipy.ndimage import (
    gaussian_filter1d,
    maximum_filter1d,
    median_filter,
    percentile_filter,
)


def smooth(x, rate, seconds):
    return gaussian_filter1d(x, max(0.35, rate * seconds), axis=0, mode="nearest")


def heading(p, height, rate):
    # Use both signed horizontal width and the estimated depth order. A projected
    # shoulder width alone has the same magnitude for front and back views.
    def axis(k):
        v = p[:, k, :3] - p[:, k + 1, :3]
        vec = np.c_[v[:, 0] * 1.65 / height, -v[:, 2]]
        length = np.linalg.norm(vec, axis=1)
        return vec / np.maximum(length[:, None], 0.03), np.minimum(
            p[:, k, 3], p[:, k + 1, 3]
        ) * (length > 0.055)

    hip, h = axis(23)
    shoulder, s = axis(11)
    direction = smooth(hip * h[:, None] + shoulder * s[:, None] * 1.4, rate, 0.055)
    valid = np.linalg.norm(direction, axis=1) > 0.22
    if not valid.any():
        return np.zeros(len(p))
    a = np.unwrap(np.arctan2(direction[valid, 1], direction[valid, 0]))
    return smooth(np.interp(np.arange(len(p)), np.flatnonzero(valid), a), rate, 0.04)


def airborne(p, height, rate):
    # Require simultaneous toe clearance and upward body travel. This rejects
    # alternating steps and raised heels. Estimate only short ballistic intervals.
    feet = p[:, [27, 28, 31, 32], 1].max(1)
    hips = p[:, 23:25, 1].mean(1)
    width = max(3, 2 * round(0.46 * rate) + 1)

    def baseline(a):
        return percentile_filter(a, 84, size=width, mode="nearest")

    lift = (baseline(feet) - feet) * 1.65 / height
    rise = (baseline(hips) - hips) * 1.65 / height
    z = np.maximum(0, np.minimum(lift - 0.014, rise + 0.018))
    z *= np.clip((rise - 0.012) / 0.045, 0, 1)
    z *= np.clip((np.minimum(p[:, 27, 3], p[:, 28, 3]) - 0.18) / 0.34, 0, 1)
    z *= maximum_filter1d(z, size=max(1, round(0.24 * rate))) > 0.055
    return smooth(z.clip(0, 0.65), rate, 0.03)


def paths(pose, boxes, rate, separate=True):
    # Use common image scale for lateral blocking. Blend apparent standing size
    # with a lower-envelope floor estimate so a jump does not move the dancer away.
    pelvic = pose[:, :, 23:25, :2].mean(2)
    height = boxes[:, :, 2]
    ref = np.median(height)
    x = smooth(pelvic[..., 0], rate, 0.05)
    x = (x - 0.5 * (x.min() + x.max())) * (1.7 / ref)
    floor = pose[:, :, [27, 28, 31, 32], 1].max(2)
    floor = percentile_filter(
        floor, 80, size=(2 * round(0.32 * rate) + 1, 1), mode="nearest"
    )
    size = median_filter(height, size=(2 * round(0.22 * rate) + 1, 1), mode="nearest")
    depth = 2.95 * np.log(size / ref) + 3.0 * (floor - np.median(floor)) / ref
    depth = smooth(np.clip(depth, -2.5, 2.5), rate, 0.32)
    if not separate:
        depth -= 0.5 * (depth.max() + depth.min())
        return np.stack((x, depth), axis=-1)
    # Separate coincident bodies in depth. Determine front/back once for each
    # crossing, including intervals where detections collapse to one person.
    for i, j in itertools.combinations(range(x.shape[1]), 2):
        gap = np.abs(x[:, i] - x[:, j])
        edge = np.diff(np.r_[0, (gap < 0.68).astype(int), 0])
        for start, end in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
            sl = slice(start, end)
            dz = depth[sl, i] - depth[sl, j]
            sign = 1 if np.median(dz) >= 0 else -1
            diff = sign * np.maximum(
                0, 0.78 * np.sqrt(np.maximum(0, 1 - (gap[sl] / 0.68) ** 2)) - sign * dz
            )
            adjust = np.zeros(len(gap))
            adjust[sl] = diff * 0.5
            adjust = smooth(adjust, rate, 0.07)
            depth[:, i] += adjust
            depth[:, j] -= adjust
    depth -= 0.5 * (depth.max() + depth.min())
    return np.stack((x, depth), axis=-1)


def place(keys, path):
    shift = np.zeros_like(keys["pelvis"][:, :3])
    shift[:, [0, 2]] = path - keys["pelvis"][:, [0, 2]]
    for bone in keys.values():
        bone[:, :3] += shift
