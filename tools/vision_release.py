"""Recreate the D release smoke test or score the reviewed validation split.

The smoke test runs without weights. Other modes verify the registered local
checkpoints before loading them and never inspect the held-out test split.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/vision_release"
DATA = ROOT / "data/processed_seg_human_20261217/detail"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(script, *args):
    env = dict(os.environ, RF_ROOT=str(ROOT), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", str(ROOT / script), *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def weights(ids):
    with (RESULTS / "weights.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = {row["id"]: row for row in csv.DictReader(stream)}
    paths = []
    for key in ids:
        row = records[key]
        path = ROOT / row["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key}: {row['path']}. See ARTIFACTS.md.")
        if path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
            raise ValueError(f"Weight verification failed: {key}")
        paths.append(path)
    return paths


def validation_files():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    rows = manifest["val"]
    training = {r["sha256"] for r in manifest["train"]}
    if len(training) != 115 or len(rows) != 20 or len({r["sha256"] for r in rows}) != 20:
        raise ValueError("Expected the frozen 115/20 split")
    source = []
    for i, row in enumerate(rows):
        name = row["image"]
        if name != Path(name).name or row["sha256"] in training:
            raise ValueError("Invalid validation name or train/validation overlap")
        im = DATA / "images/val" / name
        mask = DATA / "masks/val" / Path(name).with_suffix(".png")
        if digest(im) != row["sha256"] or digest(mask) != row["mask_sha256"]:
            raise ValueError(f"Reviewed data changed: {name}")
        source.append((f"{i:06d}", im, mask))
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "demo", "evaluate"])
    parser.add_argument("--profile", choices=["A", "A-combo", "B-combo"], default="A")
    parser.add_argument("--out", type=Path, help="New batch directory for demo/evaluate")
    args = parser.parse_args()
    if args.mode == "smoke":
        with tempfile.TemporaryDirectory() as tmp:
            run("tools/make_demo.py", "--out", tmp)
            run("tools/validate_contract.py", "--batch", tmp)
        return
    if not args.out:
        parser.error("Supply a new --out directory")
    out = args.out.resolve()
    if out.exists():
        parser.error("Choose a fresh output directory. No existing results will be overwritten.")
    primary = "thin_b_last" if args.profile == "B-combo" else "thin_a_best"
    combo = args.profile.endswith("-combo")
    paths = weights([primary, "pit"] if combo else [primary])
    samples = validation_files() if args.mode == "evaluate" else []
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "demo":
        with tempfile.TemporaryDirectory() as tmp:
            run("tools/make_demo.py", "--out", tmp)
            shutil.copytree(Path(tmp) / "frames", out / "frames")
            shutil.copy2(Path(tmp) / "frames_meta.csv", out)
    else:
        (out / "frames").mkdir()
        (out / "gt").mkdir()
        for fid, image, mask in samples:
            shutil.copy2(image, out / "frames" / (fid + image.suffix))
            shutil.copy2(mask, out / "gt" / (fid + ".png"))
        mapping = {fid: im.name for fid, im, _ in samples}
        (out / "frame_map.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    extra = ["--mirror", "--yolo", paths[1]] if combo else []
    run("src/vision/d_thin/predict.py", "--batch", out, "--weights", paths[0], *extra)
    if samples:
        run("src/vision/eval_iou.py", "--batch", out, "--gt", out / "gt", "--out", out / "iou.md")
    print(f"{args.profile} / {args.mode} -> {out}")


if __name__ == "__main__":
    main()
