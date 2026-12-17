"""分割数据集交付门禁：E 交数据前跑一次，D 收到数据后跑一次。

用法：
    python tools/check_seg_dataset.py --root data/processed_seg --min-per-class 30
    python tools/check_seg_dataset.py --root data/processed_seg --strict

退出码：0 = 全部通过；1 = 有失败项（可直接用在 CI 或交接群里贴截图）。

检查项：
    S1 三个子集目录齐全（train / val / test）
    S2 图像与标签图同名配对、尺寸一致
    S3 标签图必须为 L 模式，像素值 = class_id + 1（0 为背景）
    S4 前景占比在 0.05% – 60% 之间
    S5 逐类实例数 >= --min-per-class（读 labels/*.txt 的 YOLO-seg 多边形）
    S6 切分无重叠（同一文件名不出现在两个子集里）
    S7 标签图与 polygons 的类别不越界（0..nc-1）

依赖：Pillow。其余为标准库。
"""
import argparse
import hashlib
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(d):
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def check_mask(img_path, mask_path, fg_min, fg_max, nc):
    """返回 (ok, reason, kind, ratio_pct) 。kind ∈ {empty, binary, labelmap, invalid}"""
    try:
        with Image.open(img_path) as im:
            im.load()
            iw, ih = im.size
    except Exception as e:
        return False, "图像无法读取: %s" % type(e).__name__, "invalid", 0.0

    if not mask_path.exists():
        return False, "缺标签图", "invalid", 0.0
    try:
        with Image.open(mask_path) as mk:
            mk.load()
            mw, mh = mk.size
            if mk.mode != "L":
                return False, "标签图必须为 8 位单通道 L 模式", "invalid", 0.0
            gray = mk.copy()
    except Exception as e:
        return False, "标签图无法读取: %s" % type(e).__name__, "invalid", 0.0

    if (mw, mh) != (iw, ih):
        return False, "尺寸不一致 mask=%dx%d img=%dx%d" % (mw, mh, iw, ih), "invalid", 0.0

    hist = gray.histogram()
    total = float(mw * mh)
    fg = total - hist[0]
    if fg == 0:
        return True, "空标签图", "empty", 0.0

    values = {v for v, c in enumerate(hist) if c > 0}
    if values <= {0, 255}:
        return False, "训练标签图不能使用 0/255 实例掩膜，应为 0..nc", "binary", 0.0
    elif max(values) <= nc and all(v == 0 or 1 <= v <= nc for v in values):
        kind = "labelmap"
    else:
        return False, "值域非法（max=%d，应为 0..%d）" % (max(values), nc), "invalid", 0.0

    ratio_pct = fg / total * 100.0
    if ratio_pct < fg_min:
        return False, "前景过少 %.4f%% (<%.2f%%)" % (ratio_pct, fg_min), kind, ratio_pct
    if ratio_pct > fg_max:
        return False, "前景过多 %.2f%% (>%.0f%%)" % (ratio_pct, fg_max), kind, ratio_pct
    return True, "", kind, ratio_pct


def read_polygons(txt, nc):
    """Reject detection boxes, non-finite coordinates and degenerate polygons."""
    rows = []
    for number, line in enumerate(txt.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        tag = "%s:%d" % (txt.name, number)
        if len(parts) < 7 or len(parts) % 2 != 1:
            raise ValueError(tag + " 需要至少三个顶点的分割多边形，不能用检测框")
        if parts[0] not in {str(c) for c in range(nc)}:
            raise ValueError(tag + " 类别必须为 0..nc-1 的整数")
        coords = [float(v) for v in parts[1:]]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError(tag + " 坐标必须为 [0,1] 内有限数")
        pts = list(zip(coords[::2], coords[1::2]))
        area = sum(a*d-b*c for (a,b),(c,d) in zip(pts, pts[1:]+pts[:1]))
        if len(set(pts)) < 3 or abs(area) <= 1e-14:
            raise ValueError(tag + " 多边形退化")
        rows.append((int(parts[0]), pts))
    return rows


def count_classes(labels_dir, nc):
    """统计 YOLO-seg 标签里每类的多边形数，返回 (Counter, 文件数, 越界数)。"""
    per = Counter()
    files = 0
    bad = 0
    if not labels_dir.is_dir():
        return per, files, bad
    for txt in sorted(labels_dir.glob("*.txt")):
        files += 1
        try:
            for cid, _ in read_polygons(txt, nc):
                per[cid] += 1
        except Exception:
            bad += 1
    return per, files, bad


def main():
    ap = argparse.ArgumentParser(description="分割数据集交付检查")
    ap.add_argument("--root", default="data/processed_seg")
    ap.add_argument("--min-per-class", type=int, default=30)
    ap.add_argument("--nc", type=int, default=3, help="参与训练的类别数（默认 3）")
    ap.add_argument("--fg-min", type=float, default=0.05, help="前景占比下限（%%）")
    ap.add_argument("--fg-max", type=float, default=60.0, help="前景占比上限（%%）")
    ap.add_argument("--out", default=None, help="Markdown 报告路径")
    ap.add_argument("--strict", action="store_true", help="空标签图也判失败")
    ap.add_argument("--require-test", action="store_true",
                    help="要求 test 子集必须存在（最终交付时用；平时可缺）")
    args = ap.parse_args()
    if args.nc < 1 or args.min_per_class < 1 or not 0 <= args.fg_min <= args.fg_max <= 100:
        ap.error("nc/min-per-class 必须为正整数，前景比例满足 0 <= min <= max <= 100")

    root = Path(args.root)
    problems = []
    notes = []
    per_split = {}
    class_counts = Counter()
    label_files = 0
    bad_labels = 0

    print("[check] root = %s  nc = %d" % (root.resolve(), args.nc))
    if not root.is_dir():
        print("[FAIL] 根目录不存在：%s" % root)
        return 1

    labels_root = root / "labels"
    if not labels_root.is_dir() and (root / "labels_seg").is_dir():
        labels_root = root / "labels_seg"
        notes.append("S5 使用 labels_seg/，建议改名为 labels/ 以适配 ultralytics 默认约定")

    seen = defaultdict(set)
    hashes = {}
    split_classes = {}

    for split in SPLITS:
        img_dir = root / "images" / split
        mask_dir = root / "masks" / split
        imgs = list_images(img_dir)
        per_split[split] = len(imgs)
        if not img_dir.is_dir():
            if split == "test" and not args.require_test:
                notes.append("S1 没有 test 子集（可训练，但最终交付要补上；"
                             "加 --require-test 可强制要求）")
            else:
                problems.append("S1 %s 缺少 images 目录" % split)
            continue
        if not mask_dir.is_dir():
            problems.append("S1 %s 缺少 masks 目录" % split)
        if not imgs:
            if split != "test" or args.require_test:
                problems.append("S1 %s 子集为空" % split)
            else:
                notes.append("S1 test 子集为空，不能报告测试集性能")

        label_dir = labels_root / split
        stems = {p.stem.casefold() for p in imgs}
        if len(stems) != len(imgs):
            problems.append("S2 %s 存在同名不同扩展名或大小写冲突的图像" % split)
        for directory, pattern in ((label_dir, "*.txt"), (mask_dir, "*.png")):
            for path in directory.glob(pattern):
                if path.stem.casefold() not in stems:
                    problems.append("S2 孤立标签或掩膜：%s" % path)

        bad = 0
        empty = 0
        kinds = Counter()
        for img in imgs:
            seen[img.stem.casefold()].add(split)
            digest = hashlib.sha256(img.read_bytes()).hexdigest()
            if digest in hashes and hashes[digest][0] != split:
                problems.append("S6 跨子集图像内容相同：%s / %s" % (hashes[digest][1], img))
            hashes[digest] = (split, img)
            label = label_dir / (img.stem + ".txt")
            try:
                polygons = read_polygons(label, args.nc)
            except (OSError, ValueError) as exc:
                problems.append("S7 [%s] %s: %s" % (split, img.name, exc))
                polygons = None
            ok, reason, kind, _ = check_mask(
                img, mask_dir / (img.stem + ".png"), args.fg_min, args.fg_max, args.nc)
            kinds[kind] += 1
            if kind == "empty":
                empty += 1
            if not ok:
                bad += 1
                if bad <= 5:
                    problems.append("S2-S4 [%s] %s: %s" % (split, img.name, reason))
            elif polygons is not None:
                with Image.open(mask_dir / (img.stem + ".png")) as mk:
                    mask_classes = {v-1 for v, n in enumerate(mk.histogram()) if v and n}
                if mask_classes != {c for c, _ in polygons}:
                    problems.append("S7 [%s] %s 多边形和标签图的类别不一致" % (split, img.name))
        if empty:
            msg = "S4 [%s] 空标签图 %d 张" % (split, empty)
            (problems if args.strict else notes).append(msg)
        print("  %-5s 图像 %5d  异常 %3d  空 %3d  二值 %3d  标签图 %3d"
              % (split, len(imgs), bad, empty, kinds["binary"], kinds["labelmap"]))

        per, files, badn = count_classes(labels_root / split, args.nc)
        split_classes[split] = per
        class_counts.update(per)
        label_files += files
        bad_labels += badn

    for name, splits in seen.items():
        if len(splits) > 1:
            problems.append("S6 文件出现在多个子集：%s -> %s" % (name, sorted(splits)))
            if len([p for p in problems if p.startswith("S6")]) > 10:
                break

    if label_files:
        for cid in range(args.nc):
            n = class_counts[cid]
            print("  类别 %2d 实例 %5d" % (cid, n))
            train_n = split_classes.get("train", Counter())[cid]
            if train_n < args.min_per_class:
                problems.append("S5 train 类别 %d 实例数 %d < %d" % (cid, train_n, args.min_per_class))
            for split in ("val", "test"):
                if per_split.get(split, 0) and not split_classes.get(split, Counter())[cid]:
                    notes.append("S5 %s 缺少类别 %d 真值，不能报告该类有效性能" % (split, cid))
        if bad_labels:
            problems.append("S7 标签文件中有 %d 处类别越界或格式错误" % bad_labels)
    else:
        problems.append("S5 未找到 YOLO-seg 标签，必须先生成 labels/ 才能训练")

    total_imgs = sum(per_split.values())
    if total_imgs == 0:
        problems.append("S1 三个子集均为空")

    print("-" * 60)
    print("图像合计 %d  标签文件 %d  失败项 %d  提示 %d"
          % (total_imgs, label_files, len(problems), len(notes)))
    for p in problems:
        print("  FAIL  " + p)
    for n in notes:
        print("  note  " + n)

    out = Path(args.out) if args.out else root / "check_seg_report.md"
    lines = ["# 分割数据集检查报告", "",
             "- 根目录：`%s`" % root,
             "- 类别数 nc：%d" % args.nc,
             "- 图像合计：%d（train %d / val %d / test %d）"
             % (total_imgs, per_split.get("train", 0), per_split.get("val", 0),
                per_split.get("test", 0)),
             "- 标签文件：%d" % label_files,
             "- 结论：**%s**" % ("PASS" if not problems else "FAIL"),
             ""]
    if class_counts:
        lines += ["## 逐类实例数", "", "| class_id | 实例数 |", "| --- | ---: |"]
        lines += ["| %d | %d |" % (c, n) for c, n in sorted(class_counts.items())]
        lines.append("")
    if problems:
        lines += ["## 失败项", ""] + ["- " + p for p in problems] + [""]
    if notes:
        lines += ["## 提示", ""] + ["- " + n for n in notes] + [""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("[check] 报告 -> %s" % out)

    if problems:
        print("[结论] FAIL —— 数据不具备开训条件")
        return 1
    print("[结论] PASS —— 格式与覆盖检查通过；语义与边界仍需人工复核")
    return 0


if __name__ == "__main__":
    sys.exit(main())
