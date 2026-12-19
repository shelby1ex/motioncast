"""Screen-space fidelity and physical checks for the 29-link humanoid."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from solve import axes, unit, col, norm, dot, parallel
from capture import spans

SIDES = ("1", "-1")
CHAINS = (("arm", "fore", "hand", 11), ("thigh", "shin", "boot", 23))
BONES = (
    "pelvis",
    "head",
    "chest",
    "neck",
    "core",
    *(
        key + s
        for s in SIDES
        for key in ("arm", "fore", "hand", "ear", "thigh", "shin", "boot")
    ),
    *(f"f{s}.{i}" for s in SIDES for i in range(5)),
)


def consistent(q):
    q = q.copy()
    q[1:] *= np.cumprod(np.where(dot(q[1:], q[:-1]) < 0, -1.0, 1.0))[:, None]
    return q


def validate(keys, n):
    for k in BONES:
        t = keys[k]
        if (
            t.shape != (n, 7)
            or not np.isfinite(t).all()
            or np.max(abs(norm(t[:, 3:]) - 1)) > 1e-3
        ):
            raise ValueError("Invalid motion for " + k)


def angles(keys):
    def velocity(q):
        return 2 * np.rad2deg(np.arccos(np.clip(abs(dot(q[1:], q[:-1])), 0, 1)))

    return np.max(
        [
            velocity(keys[k][:, 3:].astype(float))
            for k in BONES
            if not k.startswith("f1.") and not k.startswith("f-1.")
        ],
        axis=0,
    )


def contacts(p, h, rate, k):
    # A planted foot needs stable image evidence and support near the floor.
    from scipy.ndimage import percentile_filter

    a = p[:, 27 + k]
    floor = percentile_filter(
        p[:, 27:29, 1].max(1), 80, size=max(3, round(rate * 0.7)), mode="nearest"
    )
    mask = (
        (floor - a[:, 1] < h * 0.021)
        & (a[:, 3] > 0.34)
        & (norm(np.gradient(a[:, :2], axis=0)) * rate / h < 0.18)
    )
    return [(a, b) for a, b in spans(mask) if b - a + 1 >= max(3, 0.115 * rate)]


def clearance(keys, point, margin=1.0):
    # Oriented ellipsoids include a wrist radius. Return the nearest surface
    # correction in world space, including the torso and helmet.
    delta = np.zeros_like(point)
    worst = np.zeros(len(point))
    for name, radius in (
        ("head", [0.284, 0.256, 0.246]),
        ("chest", [0.194, 0.184, 0.177]),
        ("core", [0.148, 0.149, 0.136]),
    ):
        radius = np.asarray(radius) * margin
        b = keys[name]
        rot = Rotation.from_quat(b[:, 3:])
        d = rot.inv().apply(point - b[:, :3]) / radius
        size = norm(d)
        bad = size < 1 - worst
        fallback = np.where(col(size < 1e-6), [0, 0, 1], unit(d))
        delta[bad] = rot.apply(fallback * col(1.03 - size) * radius)[bad]
        worst[bad] = 1 - size[bad]
    return worst, delta


def measure(keys, p, h, rate):
    validate(keys, len(p))
    err = []
    slide = []
    lengths = []
    collisions = np.zeros(len(p), bool)
    ground = 0.0
    for k, s in enumerate(SIDES):
        for upper, lower, end, q in CHAINS:
            a, b, c = [keys[x + s][:, :3] for x in (upper, lower, end)]
            for j, vec in enumerate([b - a, c - b]):
                lengths.append(np.ptp(norm(vec)))
                orig = p[:, q + k + 2 * j + 2, :2] - p[:, q + k + 2 * j, :2]
                proj = vec[:, :2] * [1, -1]
                ok = (norm(orig) > 0.045 * h) & (norm(proj) > 0.048)
                d = np.rad2deg(np.arccos(np.clip(dot(unit(orig), unit(proj)), -1, 1)))
                err.append(np.where(ok, d, np.nan))
        for name in ("fore", "hand"):
            collisions |= clearance(keys, keys[name + s][:, :3])[0] > 0.035
        foot = keys["boot" + s]
        rot = Rotation.from_quat(foot[:, 3:])
        sole = foot[:, :3] + rot.apply([0, -0.104, 0.054])
        ground = max(ground, float(-np.min(sole[:, 1])))
        for a, b in contacts(p, h, rate, k):
            slide.extend(norm(np.diff(sole[a : b + 1][:, [0, 2]], axis=0)))
    angular = angles(keys)
    valid = np.stack(err)
    valid = valid[np.isfinite(valid)]
    return dict(
        direction_deg=float(np.mean(valid)) if len(valid) else 180.0,
        contact_mm=float(np.mean(slide) * 1000) if slide else None,
        contact_steps=len(slide),
        body_frames=int(collisions.sum()),
        flip_frames=int(np.sum(angular > 85)),
        peak_deg=float(angular.max()),
        floor_mm=ground * 1000,
        length_range_mm=float(max(lengths)) * 1000,
    )


def no_regression(new, old):
    for key in (
        "direction_deg",
        "contact_mm",
        "body_frames",
        "flip_frames",
        "peak_deg",
        "floor_mm",
        "length_range_mm",
    ):
        if old[key] is None:
            continue
        if new[key] is None or new[key] > old[key] + 1e-3:
            return False
    return True


def settle(keys, p, h, rate):
    # Anchor the sole in both horizontal axes. Reconstruct the knee by projecting
    # its previous pole onto the new bend plane. Never stretch either segment.
    for k, s in enumerate(SIDES):
        up, lo, end = [keys[b + s] for b in ("thigh", "shin", "boot")]
        a, b, c = up[:, :3], lo[:, :3], end[:, :3]
        qa = Rotation.from_quat(up[:, 3:])
        qb = Rotation.from_quat(lo[:, 3:])
        offset = Rotation.from_quat(end[:, 3:]).apply([0, -0.104, 0.054])
        for start, last in contacts(p, h, rate, k):
            sl = slice(start, last + 1)
            target = c[sl].copy()
            sole = target + offset[sl]
            fade = np.minimum(
                1,
                np.minimum(1 + np.arange(len(sole)), np.arange(len(sole), 0, -1))
                / (0.085 * rate),
            )
            target[:, [0, 2]] += col(fade) * (
                np.median(sole[:, [0, 2]], axis=0) - sole[:, [0, 2]]
            )
            diff = target - a[sl]
            axis = unit(diff)
            l1 = norm(b[sl] - a[sl])
            l2 = norm(c[sl] - b[sl])
            r = norm(diff)
            if np.any(r > l1 + l2 - 1e-5) or np.any(r < abs(l1 - l2) + 0.002):
                continue
            d = (l1**2 - l2**2 + r**2) / (2 * r)
            prior = b[sl] - a[sl]
            pole = prior - axis * col(dot(prior, axis))
            if np.min(norm(pole)) < 1e-4:
                continue
            # Refine the bend plane against the projected knee while the sole is fixed.
            radius = col(np.sqrt(np.maximum(0, l1**2 - d**2)))
            mid = a[sl] + axis * col(d)
            knee = mid + unit(pole) * radius
            tangent = np.cross(axis, knee - mid)
            target_xy = p[sl, 25 + k, :2] * [1, -1]
            grad = np.zeros(len(knee))
            denom = np.full(len(knee), 0.0006)
            for end3, key in ((a[sl], 23 + k), (target, 27 + k)):
                dxy = (knee - end3)[:, :2]
                desired = unit(target_xy - p[sl, key, :2] * [1, -1]) * col(norm(dxy))
                grad += dot(tangent[:, :2], desired - dxy)
                denom += dot(tangent[:, :2], tangent[:, :2])
            angle = (
                gaussian_filter1d(
                    np.clip(grad / denom, -0.14, 0.14), max(0.5, 0.05 * rate)
                )
                * fade
            )
            angle *= np.clip(p[sl, 25 + k, 3], 0, 1)
            knee = mid + Rotation.from_rotvec(axis * col(angle)).apply(knee - mid)
            b[sl] = knee
            c[sl] = target
            up[sl, 3:] = Rotation.from_matrix(
                axes(qa[sl].as_matrix()[:, :, 0], a[sl] - knee)
            ).as_quat()
            lo[sl, 3:] = Rotation.from_matrix(
                axes(qb[sl].as_matrix()[:, :, 0], knee - target)
            ).as_quat()


def deflect(keys, p, h, rate, margin=1.0):
    for s in SIDES:
        up, lo, end = [keys[b + s] for b in ("arm", "fore", "hand")]
        a, b, c = up[:, :3], lo[:, :3], end[:, :3]
        old = c.copy()
        old_elbow = b.copy()
        for anchor, joint, link, start in ((a, b, up, 11), (b, c, lo, 13)):
            start += SIDES.index(s)
            v = joint - anchor if link is up else old - old_elbow
            length = norm(v)
            observed = (p[:, start + 2, :2] - p[:, start, :2]) * [1, -1]
            w = np.clip(p[:, start + 2, 3], 0, 1) * np.clip(
                norm(observed) / h / 0.08, 0, 1
            )
            # A small image-space refit preserves the observed gesture after clearance.
            residual = unit(observed) * col(norm(v[:, :2])) - v[:, :2]
            v[:, :2] += (0.16 if margin == 1 else 0.29) * gaussian_filter1d(
                col(w) * residual, max(0.5, 0.04 * rate), axis=0
            )
            joint[:] = anchor + col(length) * unit(v)
            for _ in range(7):
                depth, change = clearance(keys, joint, margin)
                if depth.max() <= 0:
                    break
                change = gaussian_filter1d(
                    change, max(0.75, 0.068 * rate), axis=0, mode="nearest"
                )
                joint[:] = anchor + col(length) * unit(joint + 1.20 * change - anchor)
            joint[:] = anchor + col(length) * unit(joint - anchor)
            joint[:] = anchor + col(length) * unit(
                gaussian_filter1d(
                    joint - anchor,
                    max(0.48, (0.026 if margin == 1 else 0.033) * rate),
                    axis=0,
                    mode="nearest",
                )
            )
            x = Rotation.from_quat(link[:, 3:]).as_matrix()[:, :, 0]
            link[:, 3:] = Rotation.from_matrix(axes(x, anchor - joint)).as_quat()
        for i in range(5):
            keys[f"f{s}.{i}"][:, :3] += c - old


def padded(keys, p, h, rate):
    # A larger exclusion volume gives room to spread impulsive direction changes
    # over adjacent samples. Reconstruct the chain from the limited orientations.
    limit = np.deg2rad(angles(keys).max() * 0.96)
    deflect(keys, p, h, rate, margin=1.14)
    for s in SIDES:
        old = keys["hand" + s][:, :3].copy()
        lengths = {
            a: np.median(norm(keys[a + s][:, :3] - keys[b + s][:, :3]))
            for a, b in (("arm", "fore"), ("fore", "hand"))
        }
        for src, dst in (("arm", "fore"), ("fore", "hand")):
            bone = keys[src + s]
            child = keys[dst + s]
            rot = Rotation.from_quat(bone[:, 3:])
            for direction in (1, -1):
                order = (
                    range(1, len(p)) if direction == 1 else range(len(p) - 2, -1, -1)
                )
                swing = (rot[1:] * rot[:-1].inv()).magnitude()
                for i in order:
                    j = i - direction
                    if swing[min(i, j)] < limit * 0.85:
                        continue
                    d = (rot[i] * rot[j].inv()).as_rotvec()
                    if norm(d) > limit:
                        rot[i] = Rotation.from_rotvec(unit(d) * limit) * rot[j]
            # Preserve the original rigid length including nonstandard approved rigs.
            length = lengths[src]
            child[:, :3] = bone[:, :3] + rot.apply([0, -length, 0])
            bone[:, 3:] = rot.as_quat()
        for i in range(5):
            keys[f"f{s}.{i}"][:, :3] += keys["hand" + s][:, :3] - old


def untwist(keys, p, h, rate):
    # Parallel transport only on links with a large axial snap. Keep endpoints fixed.
    for s in SIDES:
        for upper, lower, end, _ in CHAINS:
            for a, b in ((upper, lower), (lower, end)):
                link = keys[a + s]
                q = link[:, 3:]
                if np.min(np.abs(dot(q[1:], q[:-1]))) >= np.cos(np.deg2rad(85 / 2)):
                    continue
                guide = Rotation.from_quat(
                    keys["chest" if upper == "arm" else "pelvis"][:, 3:]
                ).as_matrix()[:, :, 0]
                q[:] = Rotation.from_matrix(
                    parallel(link[:, :3] - keys[b + s][:, :3], guide)
                ).as_quat()


def support_point(keys, name):
    link = keys[name]
    offset = (
        [0, -0.104, 0.054]
        if name.startswith("boot")
        else [0, -0.055, 0] if name.startswith("hand") else [0, -0.07, 0]
    )
    if name.startswith("boot"):
        offset = Rotation.from_quat(link[:, 3:]).apply(offset)
    return link[:, :3] + offset


def supports(keys, p, h, rate):
    """Freeze eligible samples before correction, including uncertain seats."""
    from stage import airborne

    flight = airborne(p, h, rate) > 0.02
    events = []
    for name, k in [("pelvis", 23)] + [
        (part + s, j + i)
        for i, s in enumerate(SIDES)
        for part, j in (("boot", 27), ("hand", 15), ("shin", 25))
    ]:
        xyz = support_point(keys, name)
        slow = norm(np.gradient(xyz, axis=0)) * rate < 0.32
        visible = p[:, k, 3] > 0.45
        stable = norm(np.gradient(p[:, k, :2], axis=0)) * rate / h < 0.16
        if name == "pelvis":
            visible &= p[:, 24, 3] > 0.45
        mask = visible & stable & slow & ~flight
        for surface, eligible in (
            ("floor", abs(xyz[:, 1]) < 0.075),
            (
                "seat or unknown",
                (name == "pelvis") & (xyz[:, 1] >= 0.075) & (xyz[:, 1] < 0.62),
            ),
        ):
            for a, b in spans(mask & eligible):
                if b - a + 1 >= max(3, 0.115 * rate):
                    events.append(dict(link=name, surface=surface, frames=[a, b]))
    return events


def support_metrics(keys, events):
    result = []
    for event in events:
        a, b = event["frames"]
        xyz = support_point(keys, event["link"])[a : b + 1]
        y = xyz[:, 1]
        if event["surface"] != "floor":
            y = y - np.median(y)
        result.append(
            dict(
                samples=len(y),
                penetration_mm=float(max(0, -y.min()) * 1000),
                slip_mm=float(norm(np.diff(xyz[:, [0, 2]], axis=0)).mean() * 1000),
                lost=int(np.sum(abs(y) > 0.075)),
            )
        )
    return result


def stabilize(keys, events, protected=None):
    # A shared translation keeps every bone length and hand gesture exact.
    # Never force an uncertain seat to ground or separate touching performers.
    protected = (
        np.zeros(len(keys["pelvis"]), bool) if protected is None else protected.copy()
    )
    for event in events:
        if event["surface"] != "floor":
            a, b = event["frames"]
            protected[a : b + 1] = True
    shifts = np.zeros_like(keys["pelvis"][:, :3])
    weights = np.zeros(len(shifts))
    for event in events:
        a, b = event["frames"]
        for start, end in spans(~protected[a : b + 1]):
            if end - start < 2:
                continue
            sl = slice(a + start, a + end + 1)
            point = support_point(keys, event["link"])[sl]
            delta = np.median(point, axis=0) - point
            delta[:, 1] = np.maximum(0, -point[:, 1])
            fade = np.minimum(
                1,
                np.minimum(np.arange(1, len(point) + 1), np.arange(len(point), 0, -1))
                / 3,
            )
            shifts[sl] += np.clip(delta, -0.04, 0.04) * col(fade)
            weights[sl] += 1
    for link in keys.values():
        link[:, :3] += shifts / col(np.maximum(weights, 1))


def correct(keys, p, h, rate, refine=False, protected=None):
    events = supports(keys, p, h, rate) if refine else []
    initial = current = support_metrics(keys, events)
    before = measure(keys, p, h, rate)
    score = before
    decisions = {}

    def ground(trial, p, h, rate):
        stabilize(trial, events, protected)

    methods = (untwist, deflect, padded, settle)
    if refine:
        methods += (ground,)
        hazard = np.zeros(len(p), bool) if protected is None else protected.copy()
        hazard |= norm(keys["hand1"][:, :3] - keys["hand-1"][:, :3]) < 0.14
        from stage import airborne

        hazard |= airborne(p, h, rate) > 0.02
        for event in events:
            if not event["link"].startswith("boot"):
                a, b = event["frames"]
                hazard[a : b + 1] = True
    for fn in methods:
        if fn is padded and (
            not score["body_frames"] or decisions["deflect"]["accepted"]
        ):
            continue
        trial = {k: v.copy() for k, v in keys.items()}
        fn(trial, p, h, rate)
        if refine and fn in (deflect, padded, settle):
            for k in trial:
                trial[k][hazard] = keys[k][hazard]
        new = measure(trial, p, h, rate)
        accept = no_regression(new, score) and any(
            new[k] < score[k] - 1e-4 for k in score if score[k] is not None
        )
        extra = support_metrics(trial, events)
        if refine:
            improves = any(
                x[k] < y[k] - 0.001
                for x, y in zip(extra, current)
                for k in ("slip_mm", "penetration_mm")
            )
            safe = all(
                x[k] <= y[k] + 0.001
                for x, y in zip(extra, current)
                for k in ("slip_mm", "penetration_mm", "lost")
            )
            accept = safe and no_regression(new, score) and (accept or improves)
        decisions[fn.__name__] = dict(accepted=accept, metrics=new, support=extra)
        if accept:
            keys, score, current = trial, new, extra
    for v in keys.values():
        v[:, 3:] = consistent(v[:, 3:])
    return keys, dict(
        before=before,
        after=score,
        trials=decisions,
        supports=events,
        support_before=initial,
        support_after=current,
    )
