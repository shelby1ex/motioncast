"""Deterministically sample a locally generated MOV2RIG viewer at its source PTS."""

import argparse, base64, subprocess as sp
from pathlib import Path
from fractions import Fraction
from source import load, probe
from playwright.sync_api import sync_playwright


def run(args):
    j = args.job
    m = load(j)
    w, h = args.size
    if w < 96 or h < 96 or (w | h) % 2:
        raise ValueError("Set even, positive stage dimensions.")
    if args.out.exists():
        raise FileExistsError(args.out)
    pagefile = args.viewer.resolve(strict=True).as_uri()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=args.chromium,
            args=[
                "--enable-unsafe-swiftshader",
                "--use-gl=angle",
                "--use-angle=swiftshader",
            ],
        )
        page = browser.new_page(viewport={"width": 1180, "height": 860}, offline=True)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(pagefile + "#capture")
        page.wait_for_function("!!(window.mov2rig || window.m2rError)", timeout=90000)
        if error := page.evaluate("window.m2rError"):
            raise ValueError(error)
        assert page.evaluate("mov2rig.hash") == m["sha256"]
        assert page.evaluate("mov2rig.n") == m["frames"]
        page.evaluate("([w,h])=>mov2rig.fit(w,h)", [w, h])
        f = m["frames"]

        def frame(i):
            b = base64.b64decode(page.evaluate("(i)=>mov2rig.jpeg(i)", i))
            if not b.startswith(b"\xff\xd8") or errors:
                raise RuntimeError(errors or "Canvas capture failed")
            return b

        if args.preview:
            args.out.mkdir()
            for i in sorted(set([0, f // 2, f - 1] + args.at)):
                if not 0 <= i < f:
                    raise ValueError("Invalid sample")
                (args.out / f"{i}.jpg").write_bytes(frame(i))
            return
        video = j / ("overlay.mp4" if args.reference == "overlay" else "source.mp4")
        f0 = probe(video)["streams"][0]
        if int(f0["nb_frames"]) != f or Fraction(f0["r_frame_rate"]) != Fraction(
            m["rate"]
        ):
            raise ValueError("Source timeline mismatch")
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "image2pipe",
            "-framerate",
            m["rate"],
            "-vcodec",
            "mjpeg",
            "-i",
            "pipe:0",
            "-i",
            str(video),
        ]
        vf = "[0:v]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1[r]"
        if args.layout != "solo":
            if args.layout == "below":
                vf += f";[1:v]scale={w}:-2,setsar=1,format=yuv420p[s];[s][r]vstack=shortest=1[v]"
            else:
                vf += f";[1:v]scale=-2:{h},setsar=1,format=yuv420p[s];[s][r]hstack=shortest=1[v]"
        else:
            vf = vf.replace("[r]", "[v]")
        command += [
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
            "-threads",
            "4",
            "-crf",
            "15",
            "-preset",
            "fast",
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
        proc = sp.Popen(command, stdin=sp.PIPE)
        try:
            for i in range(f):
                proc.stdin.write(frame(i))
                if i % 60 == 0:
                    print("Frame", i, "/", f, flush=True)
        finally:
            proc.stdin.close()
            rc = proc.wait()
            browser.close()
        if rc:
            raise RuntimeError("Video encoder failed")
        test = probe(args.out)["streams"]
        assert int(test[0]["nb_frames"]) == f and Fraction(
            test[0]["r_frame_rate"]
        ) == Fraction(m["rate"])
        if m["audio"]:
            audio = next(v for v in test if v["codec_type"] == "audio")
            assert abs(float(audio["duration"]) - float(test[0]["duration"])) < 0.1, (
                "Check final audio alignment."
            )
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
        print(args.out, f, "frames decoded")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", type=Path)
    p.add_argument("viewer", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layout", choices=["solo", "below", "right"], default="solo")
    p.add_argument("--reference", choices=["source", "overlay"], default="source")
    p.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    p.add_argument("--chromium")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--at", nargs="*", type=int, default=[])
    run(p.parse_args())
