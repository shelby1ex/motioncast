"""Prepare, track, solve, validate and render a take with a single command."""

import argparse
import shutil
import delivery
import json
import os
import zipfile
from fractions import Fraction
from pathlib import Path
import subprocess as sp
import sys
import numpy as np
import capture
import detect
import quality
import source

HERE = Path(__file__).resolve().parent


def step(script, *args):
    sp.run([sys.executable, str(HERE / (script + ".py")), *map(str, args)], check=True)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("job", type=Path, help="A new job directory outside the repository")
    p.add_argument(
        "--model",
        type=Path,
        default=os.getenv("MOV2RIG_MODEL"),
        help="MediaPipe wheel or Full .tflite",
    )
    p.add_argument(
        "--detector", type=Path, help="Optional separate pose_detection.tflite"
    )
    p.add_argument("--anchors", type=Path)
    p.add_argument("--count", type=int, choices=range(1, 5))
    p.add_argument("--fps")
    p.add_argument(
        "--refine",
        action="store_true",
        help="Experimental identity matching, support trials and bounded repair",
    )
    p.add_argument("--mirror", action="store_true")
    p.add_argument("--edits", type=Path)
    p.add_argument(
        "--rig-input",
        action="append",
        default=[],
        metavar="ID=NPZ",
        help="Preserve supplied 29-link world transforms in --agent mode",
    )
    p.add_argument(
        "--pose", type=Path, help="Use a source-bound 33-point pose NPZ in --agent mode"
    )
    p.add_argument(
        "--agent",
        action="store_true",
        help="Keep optional pose and rig changes as proposals",
    )
    p.add_argument(
        "--propose-smoothing",
        action="store_true",
        help="Include smoothing in the agent pose proposal",
    )
    p.add_argument(
        "--decisions", type=Path, help="Source-bound interval choices for --agent"
    )
    p.add_argument(
        "--fork", type=Path, help="Resume into a fresh revision, preserving the parent"
    )
    p.add_argument(
        "--withdraw-edits",
        action="store_true",
        help="Explicitly start a fork without inherited edits",
    )
    p.add_argument(
        "--retry",
        action="store_true",
        help="Revisit low-confidence joints with the supplied landmark model",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Reuse validated detections and raw landmarks",
    )
    p.add_argument(
        "--formation", action="store_true", help="Reconstruct shared stage coordinates"
    )
    p.add_argument(
        "--baseline",
        type=Path,
        help="Reviewed job with aligned pose.npz and rig archives",
    )
    p.add_argument(
        "--checks", type=Path, help="Independent labelled landmarks for comparison"
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Stop before export if review flags remain",
    )
    p.add_argument("--format", choices=("mp4", "html", "both", "qa"), default="mp4")
    p.add_argument(
        "--auto-map",
        action="store_true",
        help="Check aliases, hierarchy and rest geometry on custom rigs",
    )
    p.add_argument(
        "--mesh-qa", action="store_true", help="Sample baked and reopened custom meshes"
    )
    p.add_argument("--actor", action="append", default=[], metavar="ID=MODEL")
    p.add_argument("--map", action="append", default=[], metavar="ID=JSON")
    p.add_argument("--bind", action="append", default=[], metavar="ID=JSON")
    p.add_argument("--rig", action="append", default=[], metavar="ID=NAME")
    p.add_argument("--only", nargs="+")
    p.add_argument("--reference", choices=("source", "overlay"), default="overlay")
    p.add_argument("--layout", choices=("below", "right", "solo"), default="below")
    p.add_argument("--width", type=int, default=1440)
    p.add_argument("--ss", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--web", type=Path, default=Path("web"))
    p.add_argument("--chromium")
    p.add_argument("--blender", default="blender")
    p.add_argument(
        "--out", type=Path, help="Fresh export directory, default JOB/output"
    )
    return p.parse_args()


def assign(values, names):
    result = {}
    for value in values:
        who, sep, item = value.partition("=")
        if not sep or not item or who not in names or who in result:
            raise ValueError("Specify each selected performer once using ID=value")
        result[who] = item
    return result


def process(args):
    parent = args.job
    if (args.propose_smoothing or args.decisions or args.rig_input) and not args.agent:
        raise ValueError("Proposal controls require --agent")
    if args.fork and not args.resume:
        raise ValueError("--fork requires --resume")
    if args.withdraw_edits and (not args.fork or args.edits):
        raise ValueError("Withdraw edits only on a fresh fork without --edits")
    previous = {}
    if args.resume:
        prior = parent / "qa.json"
        previous = json.loads(prior.read_text()) if prior.is_file() else {}
        if previous.get("inspection_bound") and not args.fork:
            raise ValueError("Use --resume --fork NEW_JOB to preserve export evidence")
        if previous.get("has_choices") and not args.decisions:
            raise ValueError(
                "Reapply --decisions or supply an explicit empty choices array to start over"
            )
        if previous.get("comparison") == "approved job" and not args.baseline:
            raise ValueError("Reapply the baseline on resume, or use a fresh capture")
        external = previous.get("capture", {}).get("pose_input")
        if external and not args.pose:
            args.pose = parent / "input-pose.npz"
            if source.digest(args.pose) != external:
                raise ValueError("External pose changed")
        old = previous.get("capture", {}).get("edit_hash")
        if (
            old or previous.get("agent_mode") or args.agent or args.edits
        ) and not args.fork:
            raise ValueError("Use --resume --fork NEW_JOB to preserve reviewed work")
        if old and not args.edits and not args.withdraw_edits:
            saved = parent / "intent.json"
            if not saved.is_file() or source.digest(saved) != old:
                raise ValueError(
                    "Supply the original --edits or explicitly --withdraw-edits on a fork"
                )
            args.edits = saved
        if previous.get("agent_mode") and not args.agent:
            raise ValueError(
                "Resume an agent revision with --agent and reapply reviewed choices"
            )
    if args.pose and (not args.agent or args.anchors or args.detector or args.mirror):
        raise ValueError(
            "--pose requires --agent and replaces detection, anchors and mirroring"
        )
    j = args.fork or parent
    if args.format != "qa" and (args.out or j / "output").exists():
        raise FileExistsError("Choose a fresh --out directory for this export")
    if args.baseline and args.baseline.resolve() == j.resolve():
        raise ValueError("Use separate working and approved directories")
    if args.width < 192 or args.width % 2:
        raise ValueError("Width must be even and at least 192")
    if args.anchors and args.count:
        raise ValueError("Use anchors or a count hint")
    if args.resume:
        m = source.load(parent)
        if source.digest(args.video) != m["input_sha256"] or (
            args.fps and Fraction(args.fps) != Fraction(m["rate"])
        ):
            raise ValueError("Resume requires the same input and normalized rate")
        if args.mirror or args.detector:
            raise ValueError(
                "Resume uses the cached inference. Omit --detector and --mirror"
            )
        if args.fork:
            j.mkdir(parents=True, exist_ok=False)
            for filename in (
                "source.mp4",
                "take.json",
                "sheet.jpg",
                "raw.npz",
                "anchors.auto.json",
                "anchors.proposal.json",
                "tracking.json",
            ):
                if (parent / filename).is_file():
                    shutil.copyfile(parent / filename, j / filename)
            args.job = j
    elif args.pose:
        source.run(args)
        m = source.load(j)
    else:
        if not args.model:
            args.model = next(Path("deps").glob("mediapipe-0.10.21-*.whl"), None)
        if not args.model or not args.model.is_file():
            raise ValueError("Set --model or install the MediaPipe wheel under deps/")
        if (
            not args.anchors
            and not args.detector
            and not zipfile.is_zipfile(args.model)
        ):
            raise ValueError("Provide a detector with --detector or use the full wheel")
        source.run(args)
        m = source.load(j)
    if (
        not args.pose
        and args.resume
        and not args.anchors
        and not (j / "anchors.auto.json").is_file()
    ):
        raise ValueError(
            "Pass the original manual --anchors file when resuming this job"
        )
    if not args.pose and not args.anchors:
        if not args.resume:
            detect.detect(
                j,
                args.detector or args.model,
                args.count,
                refine=args.refine,
                landmark=args.model,
            )
        args.anchors = j / "anchors.auto.json"
    if args.retry and not args.model:
        raise ValueError("Retry requires --model")
    if args.edits:
        snapshot = j / "intent.json"
        if args.edits.resolve() != snapshot.resolve():
            shutil.copyfile(args.edits, snapshot)
        args.edits = snapshot
    args.reuse = args.resume
    if args.pose:
        from edits import apply
        from motion import check_ids

        if args.resume and not previous.get("capture", {}).get("pose_input"):
            raise ValueError(
                "Start a fresh job to switch from detector to supplied poses"
            )
        shutil.copyfile(args.pose, j / "input-pose.npz")
        shutil.copyfile(j / "input-pose.npz", j / "pose.npz")
        pose, boxes, names = quality.read_pose(j, m)
        check_ids(names)
        if set(k.lower() for k in names) & {
            "pose",
            "candidate",
            "input-pose",
            "raw",
            "observed",
            "source",
            "retry",
            "overlay",
            "take",
        }:
            raise ValueError("Reserved pose ID")
        if (
            pose.dtype.kind != "f"
            or pose.dtype.itemsize not in (4, 8)
            or np.any((pose[..., 3] < 0) | (pose[..., 3] > 1))
        ):
            raise ValueError("Invalid supplied pose format")
        manual = json.loads(args.edits.read_text()) if args.edits else {}
        selected, _ = apply(pose, names, manual, m["width"], m["height"])
        np.savez_compressed(
            j / "pose.npz", pose=selected, boxes=boxes, ids=names, source=m["sha256"]
        )
    else:
        capture.run(args)
    with np.load(j / "pose.npz", allow_pickle=False) as pose_file:
        if args.count and len(pose_file["ids"]) != args.count:
            raise ValueError("Cached performer count mismatch")
        rig_inputs = assign(args.rig_input, pose_file["ids"].tolist())
    inherited = previous.get("rig_inputs", {})
    if set(inherited) - set(rig_inputs):
        raise ValueError("Reapply all --rig-input assignments on resume")
    report = quality.motion(
        j,
        m,
        args.formation,
        args.baseline,
        args.checks,
        args.model if args.retry or args.refine else None,
        args.edits,
        refine=args.refine,
        agent=args.agent,
        decisions=args.decisions,
        smoothing=args.propose_smoothing,
        rig_inputs=rig_inputs,
    )
    report["parent_qa_hash"] = (
        source.digest(parent / "qa.json") if args.fork and previous else None
    )
    report["withdrawn_edits"] = bool(args.withdraw_edits)
    report["inspection_bound"] = args.format != "qa"
    if args.decisions:
        report["decisions_hash"] = source.digest(args.decisions)
        # Keep reviewer names and reasons in a private sidecar.
        (j / "choices.json").write_text(
            json.dumps(
                dict(
                    schema="mov2rig.choices/1",
                    source=m["sha256"],
                    parent=report["parent_qa_hash"],
                    choices=report["decision_rows"],
                ),
                indent=2,
            )
        )
    report["has_choices"] = bool(report.pop("decision_rows"))
    report["capture"] = dict(
        edit_hash=source.digest(args.edits) if args.edits else None,
        retry_hash=(
            source.digest(args.model)
            if args.model and (args.retry or args.refine)
            else None
        ),
    )
    if args.pose:
        for name, entry in report["tracks"].items():
            if entry["selected"] != "approved":
                entry["selected"] = entry["provenance"]["pose"] = "supplied"
            else:
                entry["supplied_pose_fallback"] = True
                report["warnings"].append(
                    name
                    + " supplied pose replaced by reference, inspect both revisions"
                )
                if report["status"] == "checked":
                    report["status"] = "review"
        report["capture"]["pose_input"] = source.digest(j / "input-pose.npz")
    else:
        with np.load(j / "raw.npz", allow_pickle=False) as raw:
            report["capture"].update(
                model_hash=str(raw["model_hash"]) if "model_hash" in raw else None,
                mirror=bool(raw["mirror"]) if "mirror" in raw else None,
                anchor_hash=source.digest(args.anchors),
            )
    if args.anchors and args.anchors.resolve() != (j / "anchors.auto.json").resolve():
        for name, entry in report["tracks"].items():
            if entry["selected"] == "approved":
                report["warnings"].append(
                    name + " manual crops fell back to the reference track"
                )
                if report["status"] == "checked":
                    report["status"] = "review"
    (j / "qa.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("QA", report["status"], report["warnings"], j / "qa.json", flush=True)
    return report


def adapt(args, n, model, extras, motion, dst):
    cmd = [
        args.blender,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "-t",
        "2",
        "--python-exit-code",
        "1",
        "-P",
        str(HERE / "retarget.py"),
        "--",
        str(Path(model).resolve()),
        "--motion",
        str(motion.resolve()),
        "--out",
        str(dst.resolve()),
    ]
    for flag, by_id in extras.items():
        if n in by_id:
            cmd += ["--" + flag, by_id[n]]
    for option in ("auto_map", "mesh_qa", "strict"):
        if getattr(args, option):
            cmd.append("--" + option.replace("_", "-"))
    sp.run(cmd, check=True)
    if args.mesh_qa:
        return json.loads(dst.with_suffix(dst.suffix + ".qa.json").read_text())


def export(args, report):
    j = args.job
    if report.get("regressions"):
        raise SystemExit(
            "Export blocked. The selected motion regressed on the approved rig. Inspect qa.json."
        )
    if args.strict and report["warnings"]:
        raise SystemExit("Review the flagged intervals in qa.json before rendering")
    if args.format == "qa":
        return
    if (args.mesh_qa or args.auto_map) and not args.actor:
        raise ValueError("--mesh-qa and --auto-map require a custom actor")
    ids = list(report["tracks"])
    names = args.only or ids
    if len(set(names)) != len(names) or any(name not in ids for name in names):
        raise ValueError("Choose unique captured tracks")
    actors = assign(args.actor, names)
    extras = {
        flag: assign(getattr(args, flag), actors) for flag in ("map", "bind", "rig")
    }
    html = args.format in ("html", "both")
    mp4 = args.format in ("mp4", "both")
    out = args.out or j / "output"
    if (html or actors) and not (args.web / "node_modules/.bin/esbuild").is_file():
        raise ValueError("Provide --web with Three.js and esbuild installed")
    targets = delivery.assets(args)
    out.mkdir(parents=True, exist_ok=False)
    name = "review" if report["warnings"] else "motion"
    if args.reference == "overlay" and args.layout != "solo":
        step("overlay", j)
    if html or actors:
        robots = [n for n in names if n not in actors]
        if robots:
            step("build", j, "--only", *robots)
        assets = []
        for n in names:
            if n not in actors:
                assets.append(j / (n + ".glb"))
                continue
            dst = out / (n + ".glb")
            result = adapt(args, n, actors[n], extras, j / (n + ".npz"), dst)
            if result and result["status"] != "checked":
                report.setdefault("delivery_warnings", []).append(
                    n + " needs a mesh check"
                )
                name = "review"
            assets.append(dst)
        viewer = out / (name + ".html" if html else "stage.html")
        opts = ["--formation"] if args.formation else []
        if html and args.layout != "solo":
            opts += ["--compare", args.reference]
        if not html:
            opts += ["--mute"]
        step("viewer", j, *assets, "--out", viewer, "--web", args.web, *opts)
    if mp4:
        common = [
            "--layout",
            args.layout,
            "--reference",
            args.reference,
            "--out",
            out / (name + ".mp4"),
        ]
        if actors:
            browser = ["--chromium", args.chromium] if args.chromium else []
            height = max(192, round(args.width * min(1.15, 1.55 / len(names)) / 2) * 2)
            step("movie", j, viewer, "--size", args.width, height, *browser, *common)
            if not html:
                viewer.unlink()
        else:
            step(
                "native",
                j,
                "--width",
                args.width,
                "--ss",
                args.ss,
                "--only",
                *names,
                "--blink",
                *common,
            )
    (out / "qa.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if targets != delivery.assets(args):
        raise ValueError("Target changed during export")
    delivery.record(out, j, report, delivery.settings(args), targets)
    print(out.resolve(), name, "pending inspection", flush=True)


if __name__ == "__main__":
    args = options()
    export(args, process(args))
