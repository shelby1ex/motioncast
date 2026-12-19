"""Local, revision-bound choices for agent review. No notes enter exported viewers."""

import hashlib
import json
from pathlib import Path
import numpy as np
from capture import spans


def signature(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(str((x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def read(path, m, ids):
    if path is None:
        return []
    doc = json.loads(Path(path).read_text())
    if doc.get("source") != m["sha256"] or not isinstance(doc.get("choices"), list):
        raise ValueError("Decisions require the current source and a choices array")
    rows = doc["choices"]
    for row in rows:
        if (
            row["id"] not in ids
            or row["stage"] not in ("pose", "rig")
            or row["decision"] not in ("accept", "decline", "protect")
            or not all(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("reason", "reviewer", "proposal")
            )
        ):
            raise ValueError("Invalid interval decision")
        a, b = row["frames"]
        if type(a) is not int or type(b) is not int or not 0 <= a <= b < m["frames"]:
            raise ValueError("Invalid decision interval")
    return rows


def choose(rows, name, stage, original, proposal):
    """Select full frames, never interpolate across a protected boundary."""
    if set(original) != set(proposal):
        raise ValueError("Inconsistent candidate channels")
    keys = sorted(original)
    before = signature(*(original[k] for k in keys))
    trial = signature(*(proposal[k] for k in keys))
    binding = hashlib.sha256((before + trial).encode()).hexdigest()
    mask = np.zeros(len(original[keys[0]]), bool)
    seen = mask.copy()
    events = []
    for row in rows:
        if (row["id"], row["stage"]) != (name, stage):
            continue
        a, b = row["frames"]
        if row["proposal"] != binding or seen[a : b + 1].any():
            raise ValueError("Stale or overlapping " + stage + " decisions for " + name)
        seen[a : b + 1] = True
        mask[a : b + 1] = row["decision"] == "accept"
        events.append([a, b, row["decision"]])
    changed = np.zeros_like(mask)
    out = {}
    for k in keys:
        x, y = original[k], proposal[k]
        changed |= (x != y).reshape(len(x), -1).any(axis=1)
        out[k] = x.copy()
        out[k][mask] = y[mask]
    return out, dict(
        input=before,
        proposal=binding,
        changed=spans(changed),
        events=events,
        selected=signature(*(out[k] for k in keys)),
    )
