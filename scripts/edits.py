"""Apply explicit 2D edits to an existing pose archive without inference or filtering."""

import argparse
import json
from pathlib import Path
import numpy as np


def apply(pose, ids, manual, width=None, height=None):
    """Return a copy and a mask of intentional edits. Explicit points win over hide."""
    if not isinstance(manual, dict) or set(manual) - {"hide", "set"}:
        raise ValueError("Expected hide and set arrays")
    out = pose.copy()
    n = len(out)
    locked = np.zeros(out.shape[:-1], bool)
    for who, a, b in manual.get("hide", []):
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < n:
            raise ValueError("Invalid occlusion")
        j = ids.index(who)
        out[a : b + 1, j, :, 3] = 0
        locked[a : b + 1, j] = True
    seen = set()
    for who, f, k, x, y, z in manual.get("set", []):
        j = ids.index(who)
        if (
            type(f) is not int
            or type(k) is not int
            or not 0 <= f < n
            or not 0 <= k < 33
            or (j, f, k) in seen
            or not np.isfinite([x, y, z]).all()
            or x < 0
            or y < 0
            or (width is not None and x >= width)
            or (height is not None and y >= height)
            or max(x, y, abs(z)) > np.finfo(out.dtype).max
        ):
            raise ValueError("Invalid or repeated correction")
        seen.add((j, f, k))
        out[f, j, k] = [x, y, z, 1]
        locked[f, j, k] = True
    return out, locked


def direct(src, changes, out):
    with np.load(src, allow_pickle=False) as archive:
        data = dict(archive)
    p = data["pose"]
    ids = data["ids"].tolist()
    if (
        p.dtype.kind != "f"
        or p.ndim != 4
        or not len(p)
        or p.shape[1:] != (len(ids), 33, 4)
        or len(set(ids)) != len(ids)
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid pose or track IDs")
    data["pose"], _ = apply(p, ids, json.loads(changes.read_text()))
    with out.open("xb") as dest:
        np.savez_compressed(dest, **data)
    with np.load(out, allow_pickle=False) as saved:
        if set(saved.files) != set(data) or any(
            not np.array_equal(saved[k], v) for k, v in data.items()
        ):
            raise ValueError("Reopened pose differs from the requested edit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "changes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    direct(args.input, args.changes, args.output)
