"""Dataset build pipeline (E / W1-2).

Four steps:
  1. Read raw YOLO labels, remap source classes -> unified 6-class space.
  2. Filter corrupted images and empty labels; log every dropped file.
  3. Fixed-seed train/val/test split (8:1:1).
  4. Emit a statistics report (per-class counts in each subset).

Usage:
  python src/dataset/build.py --raw data/raw --out data/processed

Constraints: standard library only, cross-platform, never modifies raw data,
deterministic on repeated runs, progress printed at every step.
"""
import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from split import split_items, DEFAULT_SEED, DEFAULT_RATIOS  # noqa: E402

# Unified class space (contracts/classes.json) — 6 classes, fixed IDs.
CLASS_NAMES = [
    "pavement_linear_crack",     # 0
    "pavement_alligator_crack",  # 1
    "pavement_pothole",          # 2
    "guardrail_corrosion",       # 3
    "guardrail_deformation",     # 4
    "other",                     # 5
]
# RDD2022 (4-class YOLO export) source id -> unified class id.
# 0 longitudinal + 1 transverse -> 0 linear crack; 2 alligator -> 1; 3 pothole -> 2.
CLASS_MAP = {0: 0, 1: 0, 2: 1, 3: 2}
SOURCE_NAMES = {0: "longitudinal_crack", 1: "transverse_crack",
                2: "alligator_crack", 3: "pothole"}

# ONLY these source datasets feed the main training pipeline.
# Any other dataset under data/raw/ (e.g. corrosion-bi3q3 auxiliary set) is
# intentionally EXCLUDED: its class IDs differ, and the RDD2022-specific
# CLASS_MAP above would silently mislabel them (e.g. corrosion id1 -> line crack).
# To add a new source, write a dedicated mapping and opt it in here explicitly.
ALLOWED_SOURCES = ("rdd2022",)


def is_valid_jpeg(path):
    """Check JPEG magic bytes and size. Returns (ok, reason)."""
    try:
        size = path.stat().st_size
        if size < 1024:
            return False, "too_small"
        with open(path, "rb") as f:
            if f.read(3) != b"\xff\xd8\xff":
                return False, "bad_header"
            f.seek(-2, 2)
            if f.read(2) != b"\xff\xd9":
                return False, "truncated"
        return True, ""
    except Exception as e:
        return False, "read_error:%s" % type(e).__name__


def parse_label(txt_path):
    """Parse a YOLO label file. Returns (rows, notes).

    rows: list of (unified_class_id, cx, cy, w, h).
    notes: list of strings describing coordinate corrections / dropped boxes.
    """
    rows = []
    notes = []
    if not txt_path.exists():
        return rows, ["label_missing"]
    raw = txt_path.read_text(encoding="utf-8", errors="replace")
    for line_no, line in enumerate(raw.splitlines(), 1):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 5:
            notes.append("line%d:bad_field_count" % line_no)
            continue
        try:
            src_id = int(float(parts[0]))
            cx, cy, w, h = (float(x) for x in parts[1:])
        except ValueError:
            notes.append("line%d:non_numeric" % line_no)
            continue
        if src_id not in CLASS_MAP:
            # Unmappable source class -> drop (red line: never force-fit).
            notes.append("line%d:unmapped_class_%d" % (line_no, src_id))
            continue
        # Convert normalized center/size to corners, clamp to [0,1], then back.
        x1, y1 = cx - w / 2.0, cy - h / 2.0
        x2, y2 = cx + w / 2.0, cy + h / 2.0
        cx1, cy1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        cx2, cy2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if cx2 <= cx1 or cy2 <= cy1:
            notes.append("line%d:degenerate_box_dropped" % line_no)
            continue
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            notes.append("line%d:clamped_to_image" % line_no)
        ncx = (cx1 + cx2) / 2.0
        ncy = (cy1 + cy2) / 2.0
        nw = cx2 - cx1
        nh = cy2 - cy1
        rows.append((CLASS_MAP[src_id], ncx, ncy, nw, nh))
    return rows, notes


def collect(raw_root):
    """Find all train images under raw_root and their paired labels."""
    images = []
    for img in sorted(raw_root.rglob("*.jpg")):
        rel = img.relative_to(raw_root)
        # Only use the official train split; val/test will be created by us.
        if "images" not in rel.parts or "train" not in rel.parts:
            continue
        # Whitelist: never mix in datasets whose IDs use a different mapping
        # (corrosion-bi3q3 id1=corrosion would be wrongly mapped to line crack).
        if not any(part in ALLOWED_SOURCES for part in rel.parts):
            continue
        label_rel = Path(str(rel).replace("images", "labels", 1)).with_suffix(".txt")
        images.append((img, raw_root / label_rel, rel.name))
    return images


def write_yolo_label(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for cid, cx, cy, w, h in rows:
            f.write("%d %.6f %.6f %.6f %.6f\n" % (cid, cx, cy, w, h))


def main():
    ap = argparse.ArgumentParser(description="Build a trainable YOLO dataset")
    ap.add_argument("--raw", default="data/raw", help="Raw data root")
    ap.add_argument("--out", default="data/processed", help="Output root")
    args = ap.parse_args()

    raw_root = Path(args.raw).resolve()
    out_root = Path(args.out).resolve()
    print("[build] raw  : %s" % raw_root)
    print("[build] out  : %s" % out_root)
    print("[build] seed : %d  ratios: %s" % (DEFAULT_SEED, DEFAULT_RATIOS))

    # ---- Step 1: map classes + Step 2: clean ----------------------------
    print("\n[1/4] Reading labels, remapping classes, filtering bad files...")
    candidates = collect(raw_root)
    print("  found %d raw train images" % len(candidates))

    items = []           # (item_id, rows) that survived cleaning
    log_rows = []        # (file, reason, detail)
    dropped = 0
    for i, (img, label, name) in enumerate(candidates, 1):
        ok, reason = is_valid_jpeg(img)
        if not ok:
            log_rows.append((str(img), "corrupt_image", reason))
            dropped += 1
            continue
        rows, notes = parse_label(label)
        if not rows:
            why = notes[0] if notes else "empty_label"
            log_rows.append((str(img), "empty_label", why))
            dropped += 1
            continue
        for n in notes:
            log_rows.append((str(img), "label_note", n))
        items.append((name, rows, img))
        if i % 200 == 0:
            print("  scanned %d/%d" % (i, len(candidates)))
    print("  kept %d clean images; dropped %d (log entries: %d incl. notes)"
          % (len(items), dropped, len(log_rows)))

    # ---- Step 3: deterministic split ------------------------------------
    print("\n[2/4] Fixed-seed split...")
    names = [name for name, _, _ in items]
    train, val, test = split_items(names, seed=DEFAULT_SEED, ratios=DEFAULT_RATIOS)
    by_name = {name: rows for name, rows, _ in items}
    img_by_name = {name: img for name, _, img in items}
    print("  train=%d val=%d test=%d" % (len(train), len(val), len(test)))

    # ---- Write outputs (fresh each run -> reproducible) -----------------
    print("\n[3/4] Writing dataset under data/processed ...")
    for sub in ("images", "labels"):
        for split in ("train", "val", "test"):
            d = out_root / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)

    stats = {s: Counter() for s in ("train", "val", "test")}
    for split, split_names in (("train", train), ("val", val), ("test", test)):
        for j, name in enumerate(split_names, 1):
            src_img = img_by_name[name]
            shutil.copyfile(src_img, out_root / "images" / split / name)
            rows = by_name[name]
            write_yolo_label((out_root / "labels" / split / name).with_suffix(".txt"), rows)
            for cid, *_ in rows:
                stats[split][cid] += 1
            if j % 200 == 0:
                print("  %s: wrote %d/%d" % (split, j, len(split_names)))

    # data.yaml for Ultralytics (6 unified classes; classes 3/4/5 have no samples yet).
    yaml_lines = [
        "path: .",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "nc: %d" % len(CLASS_NAMES),
        "names:",
    ]
    yaml_lines += ["  %d: %s" % (i, n) for i, n in enumerate(CLASS_NAMES)]
    (out_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Filter log (CSV).
    with open(out_root / "filter_log.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "reason", "detail"])
        w.writerows(log_rows)

    # Split manifest (JSON) — also written by split.py standalone.
    manifest = {
        "seed": DEFAULT_SEED,
        "ratios": {"train": DEFAULT_RATIOS[0], "val": DEFAULT_RATIOS[1], "test": DEFAULT_RATIOS[2]},
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "splits": {"train": train, "val": val, "test": test},
        "source": str(raw_root),
        "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_root / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Step 4: statistics report --------------------------------------
    print("\n[4/4] Writing statistics report...")
    lines = [
        "# 数据集构建统计报告",
        "",
        "生成时间（本地）：%s" % manifest["built_at"],
        "",
        "- 随机种子：`%d`（重跑结果一致）" % DEFAULT_SEED,
        "- 切分比例：train/val/test = %s" % "/".join(str(x) for x in DEFAULT_RATIOS),
        "- 原始图片：%d；清洗后保留：%d；丢弃：%d" % (
            len(candidates), len(items), len(candidates) - len(items)),
        "",
        "## 各类别标注框数量（统一 6 类）",
        "",
        "| class_id | 统一类别 | train | val | test | 合计 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for cid, name in enumerate(CLASS_NAMES):
        t, v, te = stats["train"][cid], stats["val"][cid], stats["test"][cid]
        lines.append("| %d | %s | %d | %d | %d | %d |" % (cid, name, t, v, te, t + v + te))
    lines += [
        "",
        "## 说明",
        "",
        "- RDD2022 的 D00 纵向裂缝与 D10 横向裂缝合并为统一类 `pavement_linear_crack`（id 0）。",
        "- 统一类 id 3/4/5（护栏锈蚀、护栏变形、其他）在 RDD2022 中无样本，"
        "训练时输出层保留但无监督信号；护栏类按 R-2 预案用实拍补充。",
        "- 被丢弃的文件及坐标修正记录见 `filter_log.csv`。",
        "",
    ]
    (out_root / "stats_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n[done] Dataset ready at %s" % out_root)
    print("  images: %d train / %d val / %d test" % (len(train), len(val), len(test)))
    print("  files : data.yaml, split_manifest.json, filter_log.csv, stats_report.md")


if __name__ == "__main__":
    main()
