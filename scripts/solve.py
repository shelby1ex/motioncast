"""Solve in metres, +X screen right, +Y up, +Z toward camera, left side first."""

from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.spatial.transform import Rotation
from source import load, digest
import stage

X, Y, Z = np.eye(3)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def col(x):
    return np.asarray(x)[..., None]


def unit(x):
    return x / col(np.maximum(norm(x), 1e-8))


def dot(x, y):
    return np.sum(x * y, axis=-1)


def around(axis, angles):
    return Rotation.from_rotvec(axis * col(angles)).as_matrix()


def axes(x, y):
    y = unit(y)
    z = unit(np.cross(x, y))
    if np.any(norm(z) < 0.1):
        raise ValueError("Degenerate joint axis. Check landmarks and depth.")
    return np.stack([np.cross(y, z), y, z], -1)


def parallel(direction, guide):
    # Transport a usable local X when a bone points toward its reference vector.
    rows = []
    for u, g in zip(unit(direction), guide):
        x = g - dot(g, u) * u
        if rows:
            v = rows[-1] - dot(rows[-1], u) * u
            if norm(v) > 0.001:
                if dot(v, x) < 0:
                    x = -x
                x = 0.87 * unit(v) + 0.13 * x
        if norm(x) < 0.001:
            x = np.cross(np.eye(3)[np.argmin(abs(u))], u)
        rows.append(unit(x))
    return axes(np.array(rows), direction)


def solve(p, box, rate, travel, spatial=False):
    n = len(p)

    def sm(x, s):
        return gaussian_filter1d(x, max(0.32, s * rate / 30), axis=0, mode="nearest")

    px = p[:, :, :2]
    h = sm(box[:, 2], 2.0)
    pelvis = px[:, 23:25].mean(1)
    data = np.empty(p.shape[:2] + (3,))
    data[:, :, :2] = (
        (px - pelvis[:, None, :]) * np.array([1.0, -1.0]) * col(col(1.65 / h))
    )
    data[:, :, 2] = p[:, :, 2] - p[:, 23:25, 2].mean(1)[:, None]
    heading = stage.heading(p, h, rate) if spatial else np.zeros(n)
    flight = stage.airborne(p, h, rate) if spatial else np.zeros(n)
    # Estimate support and planted spans in screen coordinates before re-centering.
    ankle = px[:, 27:29]
    floor = sm(
        percentile_filter(
            ankle[:, :, 1].max(1),
            percentile=78,
            size=max(3, round(rate * 0.72)),
            mode="nearest",
        ),
        2,
    )
    lift = sm(
        np.clip((floor[:, None] - ankle[:, :, 1]) * col(1.52 / h) - 0.016, 0, 0.39), 0.8
    )
    # Remove common lift before solving the legs, then raise the whole chain.
    lift = np.maximum(0, lift - flight[:, None])
    pitch = 0.85 * np.clip(lift / 0.27, 0, 1) ** 0.82
    ax = ankle[:, :, 0].copy()
    planted = (
        (flight[:, None] < 0.01)
        & (lift < 0.018)
        & (np.abs(np.gradient(ax, axis=0)) * rate / col(h) < 0.24)
    )
    for k in range(2):
        edges = np.diff(np.r_[0, planted[:, k].astype("i"), 0])
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if end - start >= max(3, 0.12 * rate):
                foot = ax[start:end, k]
                fade = np.minimum(
                    1.0,
                    np.minimum(np.arange(len(foot)), np.arange(len(foot))[::-1])
                    / (0.09 * rate),
                )
                foot += 0.89 * fade * (np.median(foot) - foot)
    pelvisx = pelvis[:, 0]
    center = pelvisx[0] if travel else sm(pelvisx, 17)
    rx = (pelvisx - center) * 1.49 / h
    fx = (ax - col(np.broadcast_to(center, n))) * col(1.49 / h)
    fz = np.clip(sm(data[:, 27:29, 2], 1.5), -0.33, 0.26)
    fz -= sm(np.median(fz, axis=1), 12)[:, None] * 0.72
    fz -= lift * 0.34
    gap = (
        np.clip(0.182 - (fx[:, 0] - fx[:, 1]), 0, 0.26)
        * np.clip((0.28 - abs(fz[:, 1] - fz[:, 0])) / 0.19, 0, 1)
        * np.clip((0.19 - np.max(lift, 1)) / 0.12, 0, 1)
    )
    if spatial:
        separation = np.stack((fx[:, 0] - fx[:, 1], fz[:, 0] - fz[:, 1]), axis=1)
        lateral = np.c_[np.cos(heading), -np.sin(heading)]
        delta = np.maximum(0, 0.171 - norm(separation))
        direction = unit(separation + 0.055 * lateral)
        push = sm(delta[:, None] * direction, 1.2)
        fx += push[:, 0, None] * [0.5, -0.5]
        fz += push[:, 1, None] * [0.5, -0.5]
    else:
        fx += sm(gap, 1.6)[:, None] * [0.5, -0.5]
    fy = 0.105 * np.cos(pitch) + 0.193 * np.sin(pitch) + lift * 0.65
    feet = np.stack((fx, fy, fz), -1)

    def torso(i):
        v = sm(data[:, i] - data[:, i + 1], 1.0)
        yaw = np.clip(np.arctan2(-v[:, 2], np.maximum(0.05, v[:, 0])), -1.35, 1.35)
        if spatial:
            difference = np.arctan2(-v[:, 2], v[:, 0]) - heading
            yaw = heading + sm(
                np.clip(
                    np.arctan2(np.sin(difference), np.cos(difference)), -0.52, 0.52
                ),
                1.4,
            )
        roll = np.clip(
            np.arctan2(v[:, 1], np.maximum(0.10, norm(v[:, [0, 2]]))), -0.4, 0.4
        )
        return yaw, roll

    yp, rp = torso(23)
    ys, rs = torso(11)
    hipR = around(Y, 0.72 * yp + 0.28 * ys) @ around(Z, rp * 0.78)
    off = hipR[:, None, :, 0] * np.array([0.089, -0.089])[None, :, None]
    ry = 0.105 + (floor - pelvis[:, 1]) * 1.47 / h
    ry -= flight
    ry = sm(ry + 0.775 - np.percentile(ry, 58), 1.0)
    lateral = (rx[:, None] + off[:, :, 0] - fx) ** 2 + (off[:, :, 2] - fz) ** 2
    cap = (fy + np.sqrt(np.maximum(0.701**2 - lateral, 0.01)) - off[:, :, 1]).min(1)
    ry = np.minimum(sm(np.minimum(ry, cap), 0.75), cap)
    root = np.c_[rx, ry, np.zeros(n)]
    hips = root[:, None] + off
    spine = unit(data[:, 11:13].mean(1))
    body = axes(
        (around(Y, ys) @ around(Z, rs))[:, :, 0],
        unit(0.55 * spine + 0.45 * (around(Y, ys) @ around(Z, rs))[:, :, 1]),
    )
    core = axes(hipR[:, :, 0], spine)
    chest = root + 0.387 * spine
    yaw = sm(np.clip((data[:, 0, 0] - data[:, 7:9, 0].mean(1)) * 7.9, -1.0, 1.0), 1.3)
    roll = np.clip(
        np.arctan2(
            data[:, 2, 1] - data[:, 5, 1],
            np.maximum(0.035, data[:, 2, 0] - data[:, 5, 0]),
        ),
        -0.53,
        0.53,
    )
    nod = np.clip((data[:, 7:9, 1].mean(1) - data[:, 0, 1]) * 3.7, -0.25, 0.3)
    if spatial:
        face = data[:, 0] - data[:, 7:9].mean(1)
        relative = face[:, 0] * np.cos(heading) - face[:, 2] * np.sin(heading)
        yaw = ys + sm(np.clip(relative * 6.5, -0.92, 0.92), 1.3)
    headR = around(Y, yaw) @ around(Z, sm(roll, 1.0)) @ around(X, nod)
    head = (
        chest
        + 0.154 * unit(0.55 * spine + 0.45 * unit(data[:, 0] - data[:, 11:13].mean(1)))
        + 0.118 * headR[:, :, 1]
        + Z * 0.014
    )
    out = {}

    def put(name, pos, r):
        out[name] = np.concatenate((pos, Rotation.from_matrix(r).as_quat()), 1).astype(
            "f"
        )

    put("pelvis", root, hipR)
    put("chest", chest, body)
    put("core", root * 0.61 + chest * 0.39, core)
    put("neck", chest * 0.54 + head * 0.46, axes(headR[:, :, 0], head - chest))
    put("head", head, headR)
    for k, s in enumerate((1, -1)):
        tag = str(s)
        put("ear" + tag, head + headR @ np.array([0.144 * s, 0.125, -0.033]), headR)
        # Two-link leg, bend pole from the tracked knee and toe.
        a = hips[:, k]
        b = feet[:, k]
        leg = unit(b - a)
        length = np.clip(norm(b - a), 0.035, 0.701)
        b = a + leg * col(length)
        along = (0.36**2 - 0.343**2 + length**2) / (2 * length)
        mid = a + leg * col(along)
        radius = np.sqrt(np.maximum(0.36**2 - along * along, 0))
        toe = data[:, 31 + k] - data[:, 27 + k]
        footyaw = np.clip(
            sm(
                0.5 * yp
                + 0.78 * np.arcsin(np.clip(toe[:, 0] / 0.146, -0.89, 0.89))
                + 0.11 * s,
                1.5,
            ),
            -1.25,
            1.25,
        )
        guess = np.arcsin(
            np.clip(
                (rx + data[:, 25 + k, 0] * 0.93 - mid[:, 0]) / (radius + 0.018),
                -0.975,
                0.975,
            )
        )
        pole = around(Y, sm(0.5 * guess + 0.35 * footyaw + 0.15 * yp + 0.07 * s, 1.1))[
            :, :, 2
        ]
        if spatial:
            # Express the knee and foot poles relative to the unwrapped body axis.
            lateral = around(Y, yp)[:, :, 0]
            bend = dot(data[:, 25 + k] + root - mid, lateral) / (radius + 0.027)
            toeAngle = np.arcsin(np.clip(dot(toe, lateral) / 0.145, -0.86, 0.86))
            footyaw = yp + sm(0.57 * toeAngle + 0.11 * s, 1.35)
            pole = around(
                Y,
                yp
                + sm(
                    0.49 * np.arcsin(np.clip(bend, -0.94, 0.94))
                    + 0.21 * toeAngle
                    + 0.06 * s,
                    1.1,
                ),
            )[:, :, 2]
        pole = unit(pole - leg * col(dot(pole, leg)))
        knee = mid + pole * col(radius)
        side = np.cross(-leg, pole)
        put("thigh" + tag, a, axes(side, a - knee))
        put("shin" + tag, knee, axes(side, knee - b))
        put("boot" + tag, b, around(Y, footyaw) @ around(X, pitch[:, k]))
        # Arm targets in image and depth. Deflect near-visor goals before IK.
        shoulder = chest + body[:, :, 0] * (s * 0.166)
        upper = sm(unit(data[:, 13 + k] - data[:, 11 + k]), 0.75)
        lower = sm(unit(data[:, 15 + k] - data[:, 13 + k]), 0.72)
        aim = shoulder + 0.25 * upper + 0.223 * lower
        near = np.clip((0.35 - norm((aim - head)[:, :2])) / 0.14, 0, 1)
        if spatial:
            forward = body[:, :, 2]
            near = np.clip((0.355 - norm(aim - head)) / 0.12, 0, 1)
            aim += forward * col(
                near * np.clip(0.245 - dot(aim - head, forward), 0, 0.37)
            )
        else:
            aim[:, 2] += near * np.clip(head[:, 2] + 0.25 - aim[:, 2], 0, 0.37)
        arm = unit(aim - shoulder)
        reach = np.clip(norm(aim - shoulder), 0.105, 0.471)
        w = shoulder + arm * col(reach)
        centerDist = (0.25**2 - 0.223**2 + reach**2) / (2 * reach)
        proj = upper - arm * col(dot(upper, arm))
        proj = sm(proj, 1.15) + 0.045 * (X * s - Y)
        pole = unit(proj - arm * col(dot(proj, arm)))
        el = (
            shoulder
            + arm * col(centerDist)
            + pole * col(np.sqrt(np.maximum(0.0, 0.25**2 - centerDist**2)))
        )
        el = shoulder + 0.25 * unit(sm(el - shoulder, 0.83))
        w = el + 0.223 * unit(sm(w - el, 0.8))
        put("arm" + tag, shoulder, parallel(shoulder - el, body[:, :, 0]))
        put("fore" + tag, el, parallel(el - w, body[:, :, 0] - 0.32 * Y))
        fingers = unit((data[:, 19 + k] + data[:, 17 + k]) * 0.5 - data[:, 15 + k])
        visible = np.minimum(p[:, 19 + k, 3], p[:, 17 + k, 3])
        hand = unit(
            sm(unit(w - el) + fingers * col(np.clip(visible * 1.5, 0, 0.95)), 1.3)
        )
        rot = parallel(-hand, np.broadcast_to(X, (n, 3)))
        put("hand" + tag, w, rot)
        curl = sm(
            np.clip(1.0 - norm(data[:, 19 + k] - data[:, 15 + k]) * 7.0, 0, 1), 1.35
        )
        for f in range(5):
            v = (
                [-s * 0.038, -0.036, -0.009]
                if f == 4
                else [(f - 1.5) * 0.022 * s, -0.084 + (f == 3) * 0.005, 0]
            )
            angle = (
                s * (-0.86 + 0.46 * curl)
                if f == 4
                else (f - 1.5) * s * (0.19 - 0.12 * curl)
            )
            put(
                f"f{tag}.{f}",
                w + rot @ np.array(v),
                rot
                @ around(Z, angle)
                @ around(X, (0.44 if f == 4 else 0.065) + 0.84 * curl),
            )
    if spatial:
        for bone in out.values():
            bone[:, 1] += flight
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("--travel", action="store_true")
    parser.add_argument(
        "--formation",
        action="store_true",
        help="Place all performers on one stage and solve turns and jumps.",
    )
    args = parser.parse_args()
    job = args.job
    m = load(job)
    with np.load(job / "pose.npz") as data:
        if str(data["source"]) != m["sha256"]:
            raise ValueError("Different source")
        if args.formation:
            paths = stage.paths(data["pose"], data["boxes"], float(Fraction(m["rate"])))
        for j, name in enumerate(data["ids"]):
            keys = solve(
                data["pose"][:, j],
                data["boxes"][:, j],
                float(Fraction(m["rate"])),
                args.travel,
                args.formation,
            )
            if args.formation:
                stage.place(keys, paths[:, j])
            if any(not np.isfinite(k).all() for k in keys.values()):
                raise ValueError("Invalid target pose")
            np.savez_compressed(
                job / f"{name}.npz",
                source=m["sha256"],
                rate=m["rate"],
                formation=args.formation,
                pose_hash=digest(job / "pose.npz"),
                **keys,
            )
            print(name, len(keys), "links", len(keys["pelvis"]), "frames")
