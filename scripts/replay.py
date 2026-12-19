"""Render validated portable motion without loading a video or running inference."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import build
import delivery
import motion
import viewer
from run import adapt, assign


def timeline(entry):
    provenance = entry["provenance"]
    events = [
        [a, b, "review" if k.isdecimal() else k, int(k) if k.isdecimal() else -1]
        for k, spans in entry["review"].items()
        for a, b in spans
    ]
    for key, status in [("angular_alerts", "rotation"), ("body_intervals", "body")]:
        events.extend([a, b, status, -1] for a, b in entry["qa"][key])
    return dict(pose=provenance["pose"], rig=provenance["rig"], events=sorted(events))


def render(args):
    m, tracks = motion.read(args.archive, args.strict)
    ids = args.only or m["ids"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= tracks.keys():
        raise ValueError("Choose unique archived IDs")
    actors = assign(args.actor, ids)
    extras = {
        flag: assign(getattr(args, flag), actors) for flag in ("map", "bind", "rig")
    }
    if args.format == "fbx" and set(actors) != set(ids):
        raise ValueError("Provide a rigged --actor for each selected FBX track")
    if args.mesh_qa and not actors:
        raise ValueError("Mesh checks need a custom actor")
    out = args.out
    targets = delivery.assets(args)
    out.mkdir(parents=True, exist_ok=False)
    warnings = list(m["warnings"])
    assets = []
    for name in ids:
        dst = out / (name + (".fbx" if args.format == "fbx" else ".glb"))
        if name in actors:
            result = adapt(
                args, name, actors[name], extras, args.archive / (name + ".npz"), dst
            )
            if result and result["status"] != "checked":
                warnings.append(name + " needs a mesh check")
        else:
            index = "ABCD".index(name) if name in list("ABCD") else m["ids"].index(name)
            build.bake(dst, name, index, m, tracks[name])
        assets.append(dst)
    status = "review" if warnings else "checked"
    if args.format == "html":
        m["timeline"] = {k: timeline(m["tracks"][k]) for k in ids}
        viewer.main(
            SimpleNamespace(
                job=args.archive,
                actors=assets,
                web=args.web,
                formation=m["formation"],
                compare=None,
                mute=True,
                out=out / ("review.html" if warnings else "motion.html"),
            ),
            metadata=m,
        )
    report = dict(
        revision=m["revision"],
        ids=ids,
        format=args.format,
        status=status,
        warnings=warnings,
        frames=m["frames"],
        rate=m["rate"],
    )
    (out / "delivery.json").write_text(json.dumps(report, indent=2))
    if targets != delivery.assets(args):
        raise ValueError("Target changed during export")
    delivery.record(out, args.archive, report, delivery.settings(args), targets)
    print(status, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--format", choices=["glb", "fbx", "html"], default="glb")
    p.add_argument("--only", nargs="+")
    for key in ["actor", "map", "bind", "rig"]:
        p.add_argument("--" + key, action="append", default=[])
    for key in ["auto-map", "mesh-qa", "strict"]:
        p.add_argument("--" + key, action="store_true")
    p.add_argument("--web", type=Path, default=Path("web"))
    p.add_argument("--blender", default="blender")
    render(p.parse_args())
