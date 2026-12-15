"""
Step 2 - Build a master index (manifest) of the Keraal recordings in scope (config.GROUPS).

Usage:
    python src/build_manifest.py

Reads file names, BlazePose frame counts and the .anvil annotation files.
It never changes the raw data. Writes three files into data/processed:

  manifest.csv            one row per recording: group, exercise, ID parts,
                          paths to every modality and to both annotators' files,
                          BlazePose frame count (paths are relative, with /)
  annotations_long.csv    every annotation element from every .anvil file, one
                          row per (recording, annotator, track, element, attribute)
  manifest_summary.txt    counts per group/exercise, missing files, frame stats
"""
import csv
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from config import EXTRACTED, GROUP_FOLDERS, GROUPS, PROCESSED, RAW, SKELETON_SOURCE

# folder name -> (column name, token in the file name to remove to get the recording key)
MODALITIES = {
    "blazepose": ("path_blazepose", "BP"),
    "kinect": ("path_kinect", "Kinect"),
    "openpose": ("path_openpose", "OP"),
    "vicon": ("path_vicon", "Vicon"),
    "videos": ("path_video", "Anon"),
}
ANNOTATORS = {"annotatorA": "path_anno_A", "annotatorB": "path_anno_B"}


def recording_key(stem: str, token: str) -> str:
    """'G1A-BP-CTK-R1-Brest-022' -> 'G1A-CTK-R1-Brest-022'."""
    parts = stem.split("-")
    if len(parts) > 1 and parts[1] == token:
        parts.pop(1)
    return "-".join(parts)


def person_and_site(group: str, rest: list) -> tuple[str, str]:
    """Person ID and site from the key parts after the exercise (naming in the dataset's readme).

    G1A, G2A: subject-site-number, e.g. R1-Brest-022 -> ("R1", "Brest")
    G1B, G2B: site-number, no person ID, e.g. Brest-007 -> ("", "Brest")
    G3:       participant+trial-Unknown-label-repetition, e.g. P1T1-Unknown-C-0 -> ("P1", "")
    """
    if group == "G3":
        return rest[0].split("T")[0], ""
    if len(rest) == 2:
        return "", rest[0]
    return rest[0], rest[1] if len(rest) > 1 else ""


def count_frames(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"ERROR: {exc.__class__.__name__}"

    if isinstance(data, dict) and isinstance(data.get("positions"), dict):
        return len(data["positions"])

    if isinstance(data, list):
        return len(data)

    return "ERROR: unexpected JSON type"


def parse_anvil(path: Path):
    """Return every element of every track as flat rows (generic: no track names assumed)."""
    rows = []
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as exc:
        return [{"track": "PARSE_ERROR", "attribute": "error", "value": str(exc)}]
    for track in root.iter("track"):
        track_name = track.get("name", "")
        for el in track.iter("el"):
            base = {"track": track_name, "el_index": el.get("index", ""),
                    "start": el.get("start", ""), "end": el.get("end", "")}
            attrs = list(el.iter("attribute"))
            if not attrs:
                rows.append({**base, "attribute": "", "value": ""})
            for attr in attrs:
                rows.append({**base, "attribute": attr.get("name", ""),
                             "value": (attr.text or "").strip()})
    return rows


def main(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    records = defaultdict(dict)
    anno_rows = []

    for group in (GROUP_FOLDERS[g] for g in GROUPS):
        gdir = raw / group
        if not gdir.is_dir():
            sys.exit(f"{gdir} not found. Run this from the project root.")
        for folder, (col, token) in MODALITIES.items():
            mdir = gdir / folder
            if not mdir.is_dir():
                continue
            for f in sorted(mdir.iterdir()):  # direct children only (skips kinect/results)
                if f.is_file() and not f.name.startswith("."):
                    key = recording_key(f.stem, token)
                    records[key][col] = f.as_posix()
                    records[key]["group_folder"] = group
        for folder, col in ANNOTATORS.items():
            adir = gdir / folder
            if not adir.is_dir():
                continue
            for f in sorted(adir.glob("*.anvil")):
                if f.name.startswith("."):  # skips the stray '.anvil' file
                    continue
                key = f.stem
                records[key][col] = f.as_posix()
                records[key]["group_folder"] = group
                for row in parse_anvil(f):
                    anno_rows.append({"key": key, "annotator": folder[-1], **row})

    # Build manifest rows
    path_cols = [c for c, _ in MODALITIES.values()] + list(ANNOTATORS.values())
    manifest = []
    for key in sorted(records):
        rec = records[key]
        parts = key.split("-")
        row = {
            "key": key,
            "group": parts[0],
            "group_folder": rec.get("group_folder", ""),
            "exercise": parts[1] if len(parts) > 1 else "",
            "id_rest": "-".join(parts[2:]),  # e.g. R1-Brest-022 / P1T1-Unknown-C-0
            **{f"id_part{i}": p for i, p in enumerate(parts[2:], start=1)},
        }
        row["person"], row["site"] = person_and_site(parts[0], parts[2:])
        for c in path_cols:
            row[c] = rec.get(c, "")
        # the skeleton the whole pipeline uses (our files have the same names as the shipped ones)
        shipped = rec.get("path_blazepose", "")
        own = EXTRACTED / "blazepose" / Path(shipped).name
        row["path_skeleton"] = own.as_posix() if SKELETON_SOURCE == "own" and shipped else shipped
        row["n_frames_blazepose"] = count_frames(Path(rec["path_blazepose"])) if rec.get("path_blazepose") else ""
        manifest.append(row)

    fieldnames = []
    for r in manifest:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest)

    anno_fields = ["key", "annotator", "track", "el_index", "start", "end", "attribute", "value"]
    with open(out / "annotations_long.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=anno_fields)
        w.writeheader()
        w.writerows(anno_rows)

    # Summary
    lines = [f"Recordings in manifest: {len(manifest)}", "",
             "=== Recordings per group x exercise ==="]
    ge = Counter((r["group"], r["exercise"]) for r in manifest)
    for (g, e), n in sorted(ge.items()):
        lines.append(f"  {g:4} {e:4} {n}")

    lines += ["", "=== Missing files per group (recordings lacking each column) ==="]
    for g in sorted({r["group"] for r in manifest}):
        grp = [r for r in manifest if r["group"] == g]
        present_cols = [c for c in path_cols if any(r[c] for r in grp)]
        missing = {c: sum(1 for r in grp if not r[c]) for c in present_cols}
        lines.append(f"  {g}: " + ", ".join(f"{c}={n}" for c, n in missing.items()))

    lines += ["", "=== BlazePose frame counts per group (min / median / max) ==="]
    for g in sorted({r["group"] for r in manifest}):
        n = sorted(r["n_frames_blazepose"] for r in manifest
                   if r["group"] == g and isinstance(r["n_frames_blazepose"], int))
        errs = sum(1 for r in manifest if r["group"] == g
                   and str(r["n_frames_blazepose"]).startswith("ERROR"))
        if n:
            lines.append(f"  {g}: {n[0]} / {n[len(n)//2]} / {n[-1]}  (files={len(n)}, load errors={errs})")

    lines += ["", "=== Annotation tracks and attributes found (count of rows) ==="]
    ta = Counter((r["track"], r["attribute"]) for r in anno_rows)
    for (t, a), n in sorted(ta.items()):
        lines.append(f"  track='{t}'  attribute='{a}'  rows={n}")

    lines += ["", "=== Distinct values per attribute (first 15) ==="]
    vals = defaultdict(Counter)
    for r in anno_rows:
        vals[(r["track"], r["attribute"])][r["value"]] += 1
    for (t, a), c in sorted(vals.items()):
        shown = ", ".join(f"{v!r}={n}" for v, n in c.most_common(15))
        lines.append(f"  {t} / {a}: {shown}")

    lines += ["", "=== Distinct ID parts per group (to work out subject IDs) ==="]
    for g in sorted({r["group"] for r in manifest}):
        grp = [r for r in manifest if r["group"] == g]
        for i in range(1, 5):
            col = f"id_part{i}"
            c = Counter(r.get(col, "") for r in grp if r.get(col))
            if c:
                shown = ", ".join(f"{v}={n}" for v, n in sorted(c.items())[:25])
                more = f" ... (+{len(c) - 25} more)" if len(c) > 25 else ""
                lines.append(f"  {g} {col}: {len(c)} distinct -> {shown}{more}")

    summary = "\n".join(lines)
    (out / "manifest_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nWrote manifest.csv, annotations_long.csv, manifest_summary.txt to {out}")


if __name__ == "__main__":
    main(RAW, PROCESSED)
