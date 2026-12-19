"""Render the decoded source with skeletons, so mistakes can be inspected before retargeting."""

import subprocess as sp, argparse
from pathlib import Path
from source import load
import cv2, numpy as np


def run(job):
    m = load(job)
    data = np.load(job / "pose.npz")
    if str(data["source"]) != m["sha256"]:
        raise ValueError("Stale capture")
    pose = data["pose"]
    ids = data["ids"]
    w, h = m["width"], m["height"]
    vid = str(job / "source.mp4")
    cap = cv2.VideoCapture(vid)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        m["rate"],
        "-i",
        "pipe:0",
        "-i",
        vid,
        "-map",
        "0:v",
        "-map",
        "1:a:0?",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-threads",
        "4",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(job / "overlay.mp4"),
    ]
    enc = sp.Popen(cmd, stdin=sp.PIPE)
    colors = [
        (235, 241, 48),
        (65, 207, 255),
        (147, 97, 255),
        (255, 151, 167),
        (254, 148, 92),
        (112, 238, 164),
    ]
    for i, points in enumerate(pose):
        ok, im = cap.read()
        if not ok:
            raise RuntimeError("Unexpected end of video")
        for j, pt in enumerate(points):
            label = ids[j]
            c = colors["ABCD".index(label) if label in list("ABCD") else (4 + j % 2)]
            size = data["boxes"][i, j, 2]
            xy = np.rint(pt[:, :2]).astype("i")
            a, b = (xy[11] + xy[12]) // 2, (xy[23] + xy[24]) // 2
            head = np.rint(np.mean(xy[[0, 2, 5, 7, 8]], axis=0)).astype("i")
            radius = max(5, round(0.043 * size))
            thick = max(2, round(size * 0.005))
            start = np.rint(
                head + (a - head) * min(1, radius / max(1, np.linalg.norm(a - head)))
            ).astype("i")
            for col, d in [((31, 16, 5), thick + 2), (c, thick)]:
                paths = [
                    xy[[19, 15, 13, 11, 12, 14, 16, 20]],
                    xy[[31, 27, 25, 23, 24, 26, 28, 32]],
                    np.array([start, a, b]),
                ]
                cv2.polylines(im, paths, False, col, d, cv2.LINE_AA)
                cv2.circle(im, tuple(head), radius, col, d, cv2.LINE_AA)
            for k in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                cv2.circle(im, tuple(xy[k]), thick + 2, (31, 16, 5), -1, cv2.LINE_AA)
                cv2.circle(
                    im, tuple(xy[k]), thick, c, 1 if pt[k, 3] > 0.0 else -1, cv2.LINE_AA
                )
        enc.stdin.write(memoryview(im))
    cap.release()
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("Failed to render overlay")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    run(p.parse_args().job)
