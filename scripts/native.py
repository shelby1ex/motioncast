"""Render the supplied procedural robots directly from a solve on EGL, using the same local transforms as GLB."""

import os

os.environ.setdefault("LP_NUM_THREADS", "6")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import argparse
import subprocess as sp
from pathlib import Path
import cv2
import numpy as np
import moderngl as gl
from scipy.spatial.transform import Rotation
from fractions import Fraction
from source import load, digest, probe
import robot

cv2.setNumThreads(1)


def shader(p):
    return (Path(__file__).resolve().parents[1] / "assets" / p).read_text()


sh = shader


def proj(f, asp, near, far):
    return np.array(
        [
            [f / asp, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    )


def mat(m):
    return np.float32(m.T).tobytes()


def view(eye, target):
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 1.0, 0.0], z)
    x = x / np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(z, x), z])
    m[:3, 3] = -m[:3, :3] @ eye
    return m


eyeLight = [
    (0.021, 0.99, 0.89),
    (1.0, 0.57, 0.019),
    (1.0, 0.082, 0.244),
    (0.38, 0.218, 1.0),
    (0.25, 0.58, 1.0),
    (0.48, 0.98, 0.11),
]


def face(i, j):
    t = i / fps
    # Additional expressions are optional and are not inferred from the performer.
    blink = (
        np.exp(-((((t + 0.25 * j + 0.2) % 3.14 - 1.57) / 0.051) ** 2))
        if args.blink
        else 0.0
    )
    return (blink, 0.0, 0.0, t)


def arena(j):
    name = names[j]
    id = ids[j]
    d = dict(np.load(job / (name + ".npz")))
    if str(d["source"]) != m["sha256"] or str(d["pose_hash"]) != digest(
        job / "pose.npz"
    ):
        raise ValueError("Stale take")
    verts, faces, bones, tint = robot.create(id)
    g = {"V": verts.astype("f"), "F": faces.astype("i4")}
    K = np.tile(np.eye(4, dtype="f"), (T, len(bones), 1, 1))
    for k, b in enumerate(bones):
        K[:, k, :3, :3] = Rotation.from_quat(d[b][:, 3:]).as_matrix().transpose(0, 2, 1)
        K[:, k, 3, :3] = d[b][:, :3] + spots[j]

    def point(key):
        return d[key][:, :3]

    def pair(b):
        return np.stack([point(b + "1"), point(b + "-1")], 1)

    ft = pair("boot")
    fr = np.stack(
        [Rotation.from_quat(d["boot" + s][:, 3:]).as_matrix() for s in ("1", "-1")], 1
    )
    knees = pair("shin")
    hips = pair("thigh")
    root = point("pelvis")
    ch = point("chest")
    A = np.concatenate(
        [
            ft - 0.037 * fr[:, :, :, 1] - 0.018 * fr[:, :, :, 2],
            ft - 0.039 * fr[:, :, :, 1] + 0.121 * fr[:, :, :, 2],
        ],
        axis=1,
    )
    ss = np.concatenate(
        [
            A,
            knees,
            (knees + ft) * 0.5,
            (knees + hips) * 0.5,
            root[:, None],
            ch[:, None],
            point("head")[:, None],
            (root[:, None] + ch[:, None]) * 0.5,
        ],
        1,
    )
    soles = ft - 0.104 * fr[:, :, :, 1] + 0.054 * fr[:, :, :, 2]
    group = dict(
        anchor=root + spots[j],
        spheres=ss + spots[j],
        soles=soles + spots[j],
        forwards=fr[:, :, :, 2],
    )
    return g, K, group


def configure():
    global args, job, m, T, names, ids, W, H, spots, PITCH, posCam, V, P, fps
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--width", type=int, default=1440)
    p.add_argument("--layout", choices=["solo", "below", "right"], default="solo")
    p.add_argument("--reference", choices=["source", "overlay"], default="source")
    p.add_argument("--samples", type=int, nargs="+")
    p.add_argument("--ss", type=int, choices=[1, 2, 3], default=2)
    p.add_argument("--blink", action="store_true")
    p.add_argument("--pitch", type=float, default=1.72)
    p.add_argument("--height", type=float, default=2.05)
    args = p.parse_args()
    job = args.job
    m = load(job)
    T = m["frames"]
    fps = float(Fraction(m["rate"]))
    if args.out.exists():
        raise FileExistsError(args.out)
    tracks = list(np.load(job / "pose.npz")["ids"])
    names = args.only or tracks
    if not 1 <= len(names) <= 4 or len(set(names)) != len(names):
        raise ValueError("Select one to four unique tracks")
    if any(n not in tracks for n in names):
        raise ValueError("Unknown track")
    ids = [
        "ABCD".index(n) if n in list("ABCD") else 4 + tracks.index(n) % 2 for n in names
    ]
    PITCH = args.pitch
    W = args.width
    if W < 192 or W % 2 or PITCH <= 0 or args.height <= 0:
        raise ValueError("Use an even width and positive dimensions")
    H = round(W * args.height / (PITCH * len(names)) / 2) * 2
    centers = (np.arange(len(names)) - (len(names) - 1) / 2) * PITCH
    spots = np.stack([centers, np.zeros(len(names)), np.zeros(len(names))], 1)
    motions = [np.load(job / (name + ".npz")) for name in names]
    modes = {bool(d.get("formation", False)) for d in motions}
    if len(modes) > 1:
        raise ValueError("Cannot mix stage and lane coordinates")
    args.formation = modes.pop()
    target = np.array([0.0, 0.845, 0.0])
    if args.formation:
        spots[:] = 0
        points = np.vstack(
            [
                d[k][:, :3]
                for d in motions
                for k in ("hand1", "hand-1", "head", "boot1", "boot-1", "pelvis")
            ]
        )
        lo = points.min(0)
        hi = points.max(0)
        target = (lo + hi) * 0.5
        target[1] = (hi[1] + 0.25) * 0.5
        margin = 1.0 + np.ptp(points[:, 2]) * 0.048
        args.height = max(
            args.height, (hi[1] + 0.43 + np.ptp(points[:, 2]) * 0.11) * margin
        )
        width = max(1.62, (hi[0] - lo[0] + 0.69) * margin)
        H = round(W * args.height / width / 2) * 2
    for d in motions:
        d.close()
    distance = 14.0
    posCam = target + distance * np.array([0.0, np.sin(0.106), np.cos(0.106)])
    V = view(posCam, target)
    P = proj(2 * distance / args.height, W / H, 0.5, 28.0)


class Studio:
    def __init__(self, w, h):
        self.w = w
        self.h = h
        g = self.g = gl.create_standalone_context(backend="egl")
        g.enable(gl.DEPTH_TEST)
        ch = self.ch = g.program(
            vertex_shader=shader("character.vert"), fragment_shader=sh("char.frag")
        )
        shad = self.sh = g.program(
            vertex_shader=shader("character.vert"),
            fragment_shader="#version 330\nvoid main(){}\n",
        )
        stage = self.stage = g.program(
            vertex_shader=shader("screen.vert"), fragment_shader=sh("stage.frag")
        )
        self.model = []
        self.silhouette = []
        self.pose = []
        self.LS = []
        a = []
        for j in range(len(names)):
            geo, p, group = arena(j)
            a.append(group)
            b = np.tile(np.eye(4, dtype=np.float32), (T, 32, 1, 1))
            b[:, : p.shape[1]] = p
            self.pose.append(b)
            vbo = g.buffer(geo["V"].tobytes())
            ibo = g.buffer(geo["F"].tobytes())
            self.model.append(
                g.vertex_array(
                    ch,
                    [
                        (
                            vbo,
                            "3f 3f 3f 3f 1f",
                            "localPos",
                            "localNormal",
                            "albedo",
                            "material",
                            "joint",
                        )
                    ],
                    ibo,
                )
            )
            self.silhouette.append(
                g.vertex_array(shad, [(vbo, "3f 36x 1f", "localPos", "joint")], ibo)
            )
            tar = spots[j] + [0, 0.83, 0]
            LS = np.diag([0.95, 0.95, -0.42, 1.0]) @ view(
                tar + np.array([-0.545, 0.720, 0.430]) * 3, tar
            )
            LS[2, 3] -= 1.26
            self.LS.append(mat(LS))
        self.ss = {
            k: np.ascontiguousarray(
                np.stack([a[j][k] for j in range(len(names))], axis=1).reshape(
                    T, -1, 3
                ),
                dtype="f4",
            )
            for k in a[0].keys()
        }
        self.screen = g.vertex_array(stage, [])
        self.sdepth = g.depth_texture((768, 768))
        self.sdepth.repeat_x = self.sdepth.repeat_y = False
        self.sdepth.compare_func = "<="
        self.sdepth.filter = (gl.LINEAR, gl.LINEAR)
        self.shadow = g.framebuffer(depth_attachment=self.sdepth)
        self.hdr = g.texture((w, h), 4, dtype="f2")
        self.norm = g.texture((w, h), 4)
        self.dep = g.depth_texture((w, h))
        self.dep.compare_func = ""
        self.dep.filter = (gl.NEAREST, gl.NEAREST)
        self.scene = g.framebuffer([self.hdr, self.norm], self.dep)
        self.out = g.framebuffer([g.texture((w, h), 4)])
        ch["shade"] = 0
        stage["scene"] = 1
        stage["depthbuf"] = 2
        stage["normals"] = 3
        stage["resolution"] = (w, h)
        stage["pitch"] = -1.0 if args.formation else PITCH
        stage["count"] = len(names)
        stage["swatches"].write(
            np.array(ids + [0] * (4 - len(ids)), dtype="i4").tobytes()
        )
        stage["proj"].write(mat(P))
        ch["vp"].write(mat(P @ V))
        ch["cam"] = tuple(posCam)
        ch["view"].write(mat(V))
        stage["cam"] = tuple(posCam)
        stage["view"].write(mat(V))

    def render(self, i):
        g = self.g
        g.enable(gl.DEPTH_TEST)
        self.scene.use()
        self.scene.clear(0, 0, 0, 0, depth=1)
        ch = self.ch
        for j in range(len(names)):
            self.shadow.use()
            self.shadow.clear(depth=1)
            light = self.LS[j]
            if args.formation:
                # Keep the self-shadow projection centered on the moving actor.
                loc = self.ss["anchor"][i, j]
                transform = np.eye(4)
                transform[:3, 3] = [0, 0.83, 0] - loc
                light = mat(np.frombuffer(light, dtype="f").reshape(4, 4).T @ transform)
            self.sh["vp"].write(light)
            self.sh["bones"].write(self.pose[j][i])
            self.silhouette[j].render()
            self.scene.use()
            ch["bones"].write(self.pose[j][i])
            ch["face"] = face(i, j)
            ch["tint"] = eyeLight[ids[j]]
            ch["lightspace"].write(light)
            self.sdepth.use(0)
            self.model[j].render()
        self.out.use()
        g.disable(gl.DEPTH_TEST)
        self.hdr.use(1)
        self.dep.use(2)
        self.norm.use(3)
        for k, b in self.ss.items():
            vals = np.zeros((self.stage[k].array_length, 3), dtype="f")
            vals[: b.shape[1]] = b[i]
            self.stage[k].write(vals)
        self.screen.render(gl.TRIANGLES, vertices=3)
        return np.frombuffer(
            self.out.read(components=3, alignment=1), np.uint8
        ).reshape(self.h, self.w, 3)[::-1]


def main():
    configure()
    studio = Studio(W * args.ss, H * args.ss)

    def frame(i):
        return np.ascontiguousarray(
            cv2.resize(studio.render(i), (W, H), interpolation=cv2.INTER_AREA)
        )

    if args.samples:
        args.out.mkdir()
        for i in args.samples:
            if not 0 <= i < T:
                raise ValueError("Sample outside take")
            if not cv2.imwrite(str(args.out / f"{i}.png"), frame(i)[:, :, ::-1]):
                raise OSError()
        return
    src = job / (args.reference + ".mp4")
    v = probe(src)["streams"][0]
    if int(v["nb_frames"]) != T or Fraction(v["r_frame_rate"]) != Fraction(m["rate"]):
        raise ValueError("Timeline mismatch")
    vf = "[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1[r]"
    if args.layout == "solo":
        vf = vf.replace("[r]", "[v]")
    elif args.layout == "below":
        vf += (
            f";[1:v]scale={W}:-2,setsar=1,format=yuv420p[s];[s][r]vstack=shortest=1[v]"
        )
    else:
        vf += (
            f";[1:v]scale=-2:{H},setsar=1,format=yuv420p[s];[s][r]hstack=shortest=1[v]"
        )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{W}x{H}",
        "-framerate",
        m["rate"],
        "-i",
        "pipe:0",
        "-i",
        str(src),
        "-filter_complex_threads",
        "2",
        "-filter_complex",
        vf,
        "-map",
        "[v]",
        "-map",
        "1:a:0?",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-threads",
        "4",
        "-color_primaries",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(args.out),
    ]
    proc = sp.Popen(cmd, stdin=sp.PIPE)
    try:
        for i in range(T):
            proc.stdin.write(memoryview(frame(i)))
            if i % 60 == 0:
                print(i, "/", T, flush=True)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc:
        raise RuntimeError("Encoding failed")
    streams = probe(args.out)["streams"]
    assert int(streams[0]["nb_frames"]) == T and Fraction(
        streams[0]["r_frame_rate"]
    ) == Fraction(m["rate"])
    if m["audio"]:
        assert (
            abs(float(streams[0]["duration"]) - float(streams[1]["duration"])) < 0.025
        ), "Verify final audio length"
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-i",
            str(args.out),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    print(args.out, T, "frames decoded")


if __name__ == "__main__":
    main()
