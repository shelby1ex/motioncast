"""Bake robot links to a portable animated GLB. No external geometry or textures."""

from pathlib import Path
from fractions import Fraction
import struct, json, argparse
import numpy as np
import robot
from source import load, digest


def build(job, name, index, m):
    path = job / f"{name}.npz"
    poses = dict(np.load(path))
    if str(poses["source"]) != m["sha256"] or str(poses["pose_hash"]) != digest(
        job / "pose.npz"
    ):
        raise ValueError("Stale rig. Solve the current capture.")
    return bake(job / f"{name}.glb", name, index, m, poses)


def bake(dst, name, index, m, poses):
    """Bake validated arrays without requiring video or a pose sidecar."""
    verts, tris, bones, tint = robot.create(index)
    color = [int(tint[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    data = bytearray()
    anim = {"name": "Source", "samplers": [], "channels": []}
    rough = {"metallicFactor": 0.16, "roughnessFactor": 0.44}
    gltf = dict(
        asset={"version": "2.0", "generator": "MOV2RIG"},
        scene=0,
        scenes=[{"nodes": [0]}],
        nodes=[{"name": "Actor_" + name, "children": []}],
        materials=[
            {"pbrMetallicRoughness": rough, "doubleSided": True},
            {
                "pbrMetallicRoughness": rough,
                "emissiveFactor": color,
                "doubleSided": True,
            },
        ],
        animations=[anim],
        meshes=[],
        buffers=[],
        bufferViews=[],
        accessors=[],
    )

    def add(a, kind, indices=False, limits=False):
        a = np.ascontiguousarray(a, dtype="<u4" if indices else "<f4")
        idx = len(gltf["bufferViews"])
        gltf["bufferViews"].append(
            dict(buffer=0, byteOffset=len(data), byteLength=a.nbytes)
        )
        data.extend(a.tobytes())
        desc = dict(
            bufferView=idx,
            componentType=5125 if indices else 5126,
            type=kind,
            count=len(a),
        )
        if limits:
            desc["min"] = a.reshape(len(a), -1).min(0).tolist()
            desc["max"] = a.reshape(len(a), -1).max(0).tolist()
        gltf["accessors"].append(desc)
        return idx

    timeline = add(
        np.arange(m["frames"]) / float(Fraction(m["rate"])), "SCALAR", limits=True
    )
    for i, b in enumerate(bones):
        seq = poses[b].copy()
        q = seq[:, 3:]
        for k in range(1, len(q)):
            if np.dot(q[k], q[k - 1]) < 0:
                q[k] *= -1
        selected = np.flatnonzero(verts[:, 12] == i)
        v = verts[selected]
        tt = tris[verts[tris[:, 0], 12] == i]
        normals = v[:, 3:6].copy()
        normals[np.linalg.norm(normals, axis=1) < 1.0e-6] = [0, 1, 0]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        attrs = {
            "POSITION": add(v[:, :3], "VEC3", limits=True),
            "NORMAL": add(normals, "VEC3"),
            "COLOR_0": add(v[:, 6:9], "VEC3"),
        }
        lit = verts[tt[:, 0], 11] == 1
        prim = []
        for mat, sel in enumerate([~lit, lit]):
            if sel.any():
                ix = np.searchsorted(selected, tt[sel].ravel())
                prim.append(
                    dict(
                        attributes=attrs, indices=add(ix, "SCALAR", True), material=mat
                    )
                )
        gltf["meshes"].append(dict(primitives=prim))
        node = len(gltf["nodes"])
        gltf["nodes"][0]["children"].append(node)
        gltf["nodes"].append(
            dict(
                name=name + "_" + b,
                mesh=i,
                translation=seq[0, :3].tolist(),
                rotation=q[0].tolist(),
            )
        )
        for prop, values, kind in [
            ("translation", seq[:, :3], "VEC3"),
            ("rotation", q, "VEC4"),
        ]:
            anim["channels"].append(
                dict(sampler=len(anim["samplers"]), target=dict(node=node, path=prop))
            )
            anim["samplers"].append(
                dict(interpolation="LINEAR", input=timeline, output=add(values, kind))
            )
    gltf["buffers"].append(dict(byteLength=len(data)))
    text = json.dumps(gltf, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    with dst.open("wb") as f:
        f.write(
            struct.pack(
                "<4sIII4s", b"glTF", 2, 28 + len(text) + len(data), len(text), b"JSON"
            )
        )
        f.write(text)
        f.write(struct.pack("<I4s", len(data), b"BIN\0"))
        f.write(data)
    print(dst.name, len(tris), "triangles")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--only", nargs="+")
    args = p.parse_args()
    j = args.job
    m = load(j)
    ids = list(np.load(j / "pose.npz")["ids"])
    for name in args.only or ids:
        idx = ids.index(name)
        build(j, name, "ABCD".index(name) if name in list("ABCD") else (4 + idx % 2), m)
