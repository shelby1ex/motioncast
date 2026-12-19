"""Resolve neutral rest skeletons. Coordinates are Blender world, anatomical left +X."""

import argparse
import hashlib
import json
import math
from pathlib import Path

TRUNK = {
    "pelvis": ("hips", "pelvis"),
    "core": ("spine", "spine01"),
    "chest": ("chest", "spine2", "upperchest", "spine03", "spine02", "spine1"),
    "neck": ("neck", "neck01"),
    "head": ("head",),
}
LIMBS = {
    "arm": ("upperarm", "arm"),
    "fore": ("lowerarm", "forearm"),
    "hand": ("hand", "wrist"),
    "thigh": ("upperleg", "upleg", "thigh"),
    "shin": ("lowerleg", "leg", "shin", "calf"),
    "boot": ("foot", "ankle"),
}
OPTIONAL = {"core", "neck", "boot1", "boot-1", "hand1", "hand-1"}


def key(name):
    s = "".join(c for c in name.split(":")[-1].lower() if c.isalnum())
    for prefix in ("mixamorig", "jbip", "def"):
        s = s.removeprefix(prefix)
    return s


def resolve(rows, specified=None):
    bones = {b["name"]: b for b in rows}
    if not bones or len(bones) != len(rows):
        raise ValueError("Duplicate or empty skeleton")
    fingerprint = hashlib.sha256(
        json.dumps(
            sorted(rows, key=lambda b: b["name"]),
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    specified = specified or {}
    if "fingerprint" in specified:
        if specified["fingerprint"] != fingerprint:
            raise ValueError("Stale skeleton fingerprint")
        specified = specified["mapping"]
    parents = {}
    for name, b in bones.items():
        seen = []
        p = b.get("parent")
        while p is not None:
            if p not in bones or p in seen:
                raise ValueError("Invalid skeleton hierarchy")
            seen.append(p)
            p = bones[p].get("parent")
        parents[name] = seen
        if (
            any(len(b[k]) != 3 for k in ("head", "tail"))
            or math.dist(b["head"], b["tail"]) < 1e-7
        ):
            raise ValueError("Invalid rest geometry")
    chosen = {}
    reasons = {}

    def select(role, aliases, ancestor=None, side=0):
        ranked = []
        for name, b in bones.items():
            if role in specified:
                if name != specified[role]:
                    continue
                score = 200
                why = "explicit"
            elif name == role:
                score = 160
                why = "canonical"
            elif key(name) in aliases:
                score = 100 - aliases.index(key(name))
                why = "alias"
            else:
                continue
            if ancestor and chosen[ancestor] not in parents[name]:
                continue
            if b.get("constrained") or name in chosen.values():
                continue
            if side and role not in specified:
                dx = b["head"][0] - bones[chosen["pelvis"]]["head"][0]
                if dx * side < -1e-5:
                    continue
                if dx * side > 1e-5:
                    score += 2
                if role.startswith(("thigh", "shin")) and b["tail"][2] < b["head"][2]:
                    score += 1
            if b.get("deform", True):
                score += 2
            ranked.append((score, name, why))
        if not ranked:
            if role in OPTIONAL and role not in specified:
                return
            raise ValueError(f"Missing, inverted or constrained {role}. Check --map")
        ranked.sort(reverse=True)
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            raise ValueError(f"Ambiguous {role}. Supply --map")
        score, name, why = ranked[0]
        chosen[role] = name
        reasons[role] = {"match": why, "score": score, "ancestor": ancestor}

    last = None
    for role, aliases in TRUNK.items():
        select(role, aliases, last)
        if role in chosen:
            last = role
    for side, word in ((1, "left"), (-1, "right")):
        for chain, base in (
            (("arm", "fore", "hand"), "chest"),
            (("thigh", "shin", "boot"), "pelvis"),
        ):
            for part in chain:
                role = part + str(side)
                variants = []
                for alias in LIMBS[part]:
                    for prefix in (word, word[0]):
                        variants.extend((prefix + alias, alias + prefix))
                select(role, variants, base, side)
                base = role
    roles = {v: k for k, v in chosen.items()}
    for role, name in chosen.items():
        ancestor = next((roles[p] for p in parents[name] if p in roles), None)
        if ancestor != reasons[role]["ancestor"]:
            raise ValueError(f"Wrong anatomical chain for {role}")
    if set(specified) - set(chosen):
        raise ValueError("Unknown mapping role")
    return {"fingerprint": fingerprint, "mapping": chosen, "reasons": reasons}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("skeleton", type=Path)
    p.add_argument("--map", type=Path)
    args = p.parse_args()
    print(
        json.dumps(
            resolve(
                json.loads(args.skeleton.read_text()),
                json.loads(args.map.read_text()) if args.map else None,
            ),
            indent=2,
        )
    )
