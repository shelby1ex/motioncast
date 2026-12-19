"""Bind a local review decision to the exact motion, settings, targets and exported files."""

import argparse
import hashlib
import json
from pathlib import Path
from source import digest

SCHEMA = "mov2rig.inspection/1"
RECEIPT = "inspection.json"
VERDICT = "verdict.json"
MEDIA = {".mp4", ".html", ".glb", ".fbx", ".bvh"}


def settings(args):
    return {
        name: getattr(args, name)
        for name in (
            "format",
            "width",
            "ss",
            "reference",
            "layout",
            "only",
            "rig",
            "auto_map",
            "mesh_qa",
            "formation",
            "strict",
            "agent",
        )
        if hasattr(args, name)
    }


def assets(args):
    return {
        option + "." + k: digest(Path(path))
        for option in ("actor", "map", "bind", "rig_input")
        for item in getattr(args, option, [])
        for k, _, path in [item.partition("=")]
    }


def inventory(out):
    files = {}
    for p in out.iterdir():
        if p.name in (RECEIPT, VERDICT):
            continue
        if p.is_symlink() or not p.is_file():
            raise ValueError("Expected regular output files")
        files[p.name] = digest(p)
    if not any(Path(name).suffix.lower() in MEDIA for name in files):
        raise ValueError("Missing delivery artifact")
    return files


def origin(path, archive):
    if archive:
        from motion import read

        manifest, _ = read(path)
        return manifest["revision"]
    report = json.loads((path / "qa.json").read_text())
    files = [
        "take.json",
        "source.mp4",
        "qa.json",
        "pose.npz",
        *(k + ".npz" for k in report["tracks"]),
    ]
    if report.get("capture", {}).get("pose_input"):
        files.append("input-pose.npz")
    if report.get("decisions_hash"):
        files.append("choices.json")
    if report.get("candidate_hash"):
        files.append("candidate.npz")
    if report.get("capture", {}).get("edit_hash"):
        files.append("intent.json")
    return hashlib.sha256(
        json.dumps({k: digest(path / k) for k in files}, sort_keys=True).encode()
    ).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def record(out, path, report, options, targets):
    out, path = Path(out), Path(path)
    archive = "revision" in report
    revision = origin(path, archive)
    if archive and report["revision"] != revision:
        raise ValueError("Archive changed during rendering")
    warnings = list(report["warnings"]) + report.get("delivery_warnings", [])
    if report.get("regressions") or report["status"] == "rejected":
        raise ValueError("Rejected motion")
    if any(
        t.get("conflicts") or t.get("choice_conflicts")
        for t in report.get("tracks", {}).values()
    ):
        warnings.append("Unresolved edit conflicts")
    data = dict(
        schema=SCHEMA,
        archive=archive,
        origin=revision,
        settings=options,
        targets=targets,
        files=inventory(out),
        technical=report["status"],
        warnings=warnings,
        comparison="untested",
    )
    data["checksum"] = checksum(data)
    write(out / RECEIPT, data)


def checksum(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def inspect(out, path, targets, decision=None, reviewer="", reason="", evidence=""):
    out, path = Path(out), Path(path)
    receipt = out / RECEIPT
    verdict = out / VERDICT
    if not receipt.is_file():
        if decision or verdict.exists():
            raise ValueError("Missing export evidence. Re-export before review")
        return "pending"
    data = json.loads(receipt.read_text())
    recorded_checksum = data.pop("checksum", None)
    if (
        recorded_checksum != checksum(data)
        or data["schema"] != SCHEMA
        or inventory(out) != data["files"]
        or targets != data["targets"]
        or origin(path, data["archive"]) != data["origin"]
    ):
        raise ValueError("Stale review. Check the origin, targets and exported files")
    if not decision and not verdict.exists():
        return "pending"
    row = (
        dict(
            binding=digest(receipt),
            decision=decision,
            reviewer=reviewer,
            reason=reason,
            evidence=evidence,
        )
        if decision
        else json.loads(verdict.read_text())
    )
    if (
        row["binding"] != digest(receipt)
        or row["decision"] not in ("approve", "reject")
        or not all(
            isinstance(row[k], str) and row[k].strip()
            for k in ("reviewer", "reason", "evidence")
        )
    ):
        raise ValueError("Provide current evidence, reviewer and reason")
    if row["decision"] == "approve" and (
        data["warnings"] or data["technical"] != "checked"
    ):
        raise ValueError("Resolve warnings and re-export before approval")
    if decision:
        write(verdict, row)
    return {"approve": "approved", "reject": "rejected"}[row["decision"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--origin", type=Path, required=True)
    for option in ("actor", "bind", "map", "rig_input"):
        p.add_argument(
            "--" + option.replace("_", "-"),
            action="append",
            default=[],
            metavar="ID=FILE",
        )
    p.add_argument("--decision", choices=("approve", "reject"))
    for field in ("reviewer", "reason", "evidence"):
        p.add_argument("--" + field, default="")
    p.add_argument("--require-approved", action="store_true")
    args = p.parse_args()
    result = inspect(
        args.out,
        args.origin,
        assets(args),
        args.decision,
        args.reviewer,
        args.reason,
        args.evidence,
    )
    print(result)
    if args.require_approved and result != "approved":
        raise SystemExit(1)
