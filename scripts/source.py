"""Prepare one authoritative clip and output a contact sheet in a new job."""

from fractions import Fraction
from pathlib import Path
import argparse, hashlib, json, math, subprocess as sp


def probe(p):
    return json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=index,codec_name,codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames,start_time,duration,sample_aspect_ratio,pix_fmt:stream_disposition=attached_pic:format=duration",
                "-of",
                "json",
                str(p),
            ]
        )
    )


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(job):
    j = Path(job)
    m = json.loads((j / "take.json").read_text())
    path = j / "source.mp4"
    if not path.is_file() or digest(path) != m["sha256"]:
        raise SystemExit("Missing or changed source.mp4. Prepare a fresh job.")
    return m


def run(args):
    import cv2, numpy as np

    src = Path(args.video).resolve(strict=True)
    s = probe(src)["streams"]
    v = next(
        (
            x
            for x in s
            if x["codec_type"] == "video"
            and not x.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if not v:
        raise SystemExit("A moving source video is required.")
    a = next((x for x in s if x["codec_type"] == "audio"), None)
    rate = args.fps or v["r_frame_rate"]
    if not args.fps and "0" in rate.split("/"):
        rate = "30"
    if not args.fps and (
        rate != v["avg_frame_rate"] or not 1 <= float(Fraction(rate)) <= 120
    ):
        rate = "30"
    fps = Fraction(rate)
    if not 1 <= fps <= 240:
        raise SystemExit("Specify a positive delivery rate up to 240 fps.")
    j = Path(args.job)
    j.mkdir(parents=True, exist_ok=True)
    if any(j.iterdir()):
        raise SystemExit("Choose a new, empty job directory.")
    path = j / "source.mp4"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-i",
        str(src),
        "-map",
        "0:" + str(v["index"]),
        "-map_metadata",
        "-1",
        "-vf",
        f"setpts=PTS-STARTPTS,fps={fps},scale=ceil(iw*sar/2)*2:ceil(ih/2)*2,setsar=1",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "4",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
    ]
    picture = j / "picture.mp4" if a else path
    sp.run(cmd + ["-movflags", "+faststart", str(picture)], check=True)
    if a:
        samples = round(int(probe(picture)["streams"][0]["nb_frames"]) * 48000 / fps)
        delta = float(a.get("start_time", 0)) - float(v.get("start_time", 0))
        filt = f"asetpts=PTS-STARTPTS+({delta})/TB,aresample=48000:async=1:first_pts=0,apad,atrim=end_sample={samples}"
        sp.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                str(picture),
                "-i",
                str(src),
                "-map",
                "0:v:0",
                "-map",
                "1:" + str(a["index"]),
                "-map_metadata",
                "-1",
                "-c:v",
                "copy",
                "-af",
                filt,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(path),
            ],
            check=True,
        )
        picture.unlink()
    streams = probe(path)["streams"]
    info = streams[0]
    if a and abs(float(info["duration"]) - float(streams[1]["duration"])) > 0.025:
        raise ValueError("Verify audio timing on the prepared source.")
    n = int(info["nb_frames"])
    if n < 2:
        raise SystemExit("Need at least two video frames.")
    w, h = info["width"], info["height"]
    m = dict(
        sha256=digest(path),
        input_sha256=digest(src),
        frames=n,
        rate=str(fps),
        width=w,
        height=h,
        audio=bool(a),
        source_rates=[v["r_frame_rate"], v["avg_frame_rate"]],
    )
    capture = cv2.VideoCapture(str(path))
    tw = max(1, min(480, w, round(440 * w / h)))
    th = max(1, round(tw * h / w))
    ids = np.unique(np.linspace(0, n - 1, min(n, 12), dtype=int))
    cols = 3 if w >= h else 4
    sheet = np.zeros((math.ceil(len(ids) / cols) * (th + 26), tw * cols, 3), "uint8")
    for k, i in enumerate(ids):
        capture.set(1, int(i))
        ok, im = capture.read()
        if not ok:
            raise SystemExit("Cannot decode the contact sheet.")
        x = (k % cols) * tw
        y = (k // cols) * (th + 26)
        sheet[y : y + th, x : x + tw] = cv2.resize(
            im, (tw, th), interpolation=cv2.INTER_AREA
        )
        cv2.putText(
            sheet,
            f"#{i}    {float(i / fps):.3f}s",
            (x + 5, y + th + 18),
            0,
            0.49,
            (250, 250, 250),
            1,
            cv2.LINE_AA,
        )
    capture.release()
    m["tile_px"] = [tw, th]
    if not cv2.imwrite(str(j / "sheet.jpg"), sheet):
        raise OSError("Cannot write contact sheet.")
    (j / "take.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("job")
    p.add_argument("--fps", help="Rational or integer, e.g. 30000/1001")
    run(p.parse_args())
