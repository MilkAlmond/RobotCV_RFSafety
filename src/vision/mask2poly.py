"""PNG 标签图 -> YOLO-seg 多边形标签（训练用）。

全项目统一的 GT 约定（重要，先读这段）：
    masks/<split>/<frame_id>.png
        8 位灰度标签图，像素值 = class_id + 1，0 = 背景。
        例：像素值 1 -> class_id 0（路面线裂），2 -> class_id 1（网裂），3 -> 坑槽。
        不要用 0/255 二值图，否则三类病害无法区分。

    这与推理输出不是一回事：
        - 训练 / 评估的 GT 用「每帧一张标签图」（本文件读的就是它）
        - 推理输出用「每实例一张掩膜」（契约 pred.json 的 mask_path 要求它）
        两者通过 run_vision.py 和 eval_iou.py 衔接。

输出：
    labels/<split>/<frame_id>.txt
        每行一个实例：class x1 y1 x2 y2 ...（归一化到 [0,1] 的多边形）

用法：
    # 整棵树一次转完
    python src/vision/mask2poly.py --root data/processed_seg

    # 只转一个子集
    python src/vision/mask2poly.py --masks data/processed_seg/masks/train \\
        --out data/processed_seg/labels/train

依赖：numpy + opencv-python（装 ultralytics 时自带）。
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # pragma: no cover
    print("[mask2poly] 缺少 opencv，请先 pip install opencv-python-headless")
    sys.exit(1)

SPLITS = ("train", "val", "test")


def polygon_from_component(comp, min_area, eps_ratio, max_points):
    """单个连通域 -> 归一化多边形（已裁剪、已校验）。返回 (ok, pts, why)。"""
    h, w = comp.shape[:2]
    # OpenCV 3.x 返回 3 元组，4.x/5.x 返回 2 元组，这里兼容两种
    found = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = found[0] if len(found) == 2 else found[1]
    if not cnts:
        return False, None, "no_contour"
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < min_area:
        return False, None, "area_lt_min"

    eps = eps_ratio * cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps, True)
    # 点太少时放宽一次，仍不够就丢弃
    if len(approx) < 3:
        approx = cv2.approxPolyDP(cnt, max(eps * 0.3, 0.5), True)
    if len(approx) < 3:
        return False, None, "degenerate_polygon"
    if len(approx) > max_points:
        approx = approx[:: max(1, len(approx) // max_points)]

    pts = approx.reshape(-1, 2).astype(np.float64)
    # 去掉连续重复点（approxPolyDP 偶尔会给出重复坐标）
    keep_idx = [0]
    for k in range(1, len(pts)):
        if pts[k, 0] != pts[k - 1, 0] or pts[k, 1] != pts[k - 1, 1]:
            keep_idx.append(k)
    pts = pts[keep_idx]
    if len(pts) < 3:
        return False, None, "duplicate_point"

    # 归一化并裁剪到 [0,1]；面积过小（退化）丢弃
    pts[:, 0] = np.clip(pts[:, 0] / float(w), 0.0, 1.0)
    pts[:, 1] = np.clip(pts[:, 1] / float(h), 0.0, 1.0)
    denorm = np.asarray(pts * np.array([w, h]), dtype=np.float32)
    if abs(cv2.contourArea(denorm)) < min_area:
        return False, None, "area_after_clip"
    return True, pts, ""


def convert_one(label_png, out_txt, min_area, eps_ratio, max_points, nc_hint):
    """一张标签图 -> 一个 txt。返回 (lines, per_class_counter, drops)。"""
    with Image.open(label_png) as im:
        arr = np.array(im.convert("L"))
    uniq = [int(v) for v in np.unique(arr) if v > 0]
    lines = []
    per_class = Counter()
    drops = Counter()

    for v in uniq:
        cls = v - 1
        if cls < 0 or (nc_hint and cls >= nc_hint):
            drops["class_out_of_range_%d" % v] += 1
            continue
        comp_mask = (arr == v).astype(np.uint8)
        n, labels = cv2.connectedComponents(comp_mask, connectivity=8)
        for i in range(1, n):
            comp = (labels == i).astype(np.uint8)
            ok, pts, why = polygon_from_component(comp, min_area, eps_ratio, max_points)
            if not ok:
                drops[why] += 1
                continue
            coords = " ".join("%.6f" % x for x in pts.reshape(-1))
            lines.append("%d %s" % (cls, coords))
            per_class[cls] += 1

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return lines, per_class, drops


def main():
    ap = argparse.ArgumentParser(description="PNG 标签图 -> YOLO-seg 多边形标签")
    ap.add_argument("--root", default=None,
                    help="数据集根目录，自动处理 train/val/test 三个子集")
    ap.add_argument("--masks", default=None, help="单个 masks 目录")
    ap.add_argument("--out", default=None, help="单个输出 labels 目录（与 --masks 配对）")
    ap.add_argument("--min-area", type=int, default=20, help="最小实例面积（像素），默认 20")
    ap.add_argument("--eps", type=float, default=0.002, help="多边形简化系数（占周长比例）")
    ap.add_argument("--max-points", type=int, default=200)
    ap.add_argument("--nc", type=int, default=6, help="类别总数上限，超出判为脏数据")
    args = ap.parse_args()

    if args.root:
        pairs = []
        root = Path(args.root)
        for split in SPLITS:
            m = root / "masks" / split
            if m.is_dir():
                pairs.append((m, root / "labels" / split))
    elif args.masks:
        m = Path(args.masks)
        out = Path(args.out) if args.out else m.parent.parent / "labels" / m.name
        pairs = [(m, out)]
    else:
        ap.error("需要 --root 或 --masks")

    grand_classes = Counter()
    grand_drops = Counter()
    total_files = 0

    for mask_dir, out_dir in pairs:
        pngs = sorted(mask_dir.glob("*.png"))
        per_split = Counter()
        for p in pngs:
            lines, per_class, drops = convert_one(
                p, out_dir / (p.stem + ".txt"), args.min_area, args.eps,
                args.max_points, args.nc)
            per_split[p.name] = 0
            grand_classes.update(per_class)
            grand_drops.update(drops)
            total_files += 1
        n_inst = sum(grand_classes.values())
        print("[mask2poly] %-28s 标签图 %4d  累计实例 %4d  -> %s"
              % (mask_dir, len(pngs), n_inst, out_dir))

    print("-" * 60)
    print("标签图合计 %d" % total_files)
    for cid in sorted(grand_classes):
        print("  class %d 实例 %d" % (cid, grand_classes[cid]))
    if grand_drops:
        print("丢弃明细：")
        for k, v in grand_drops.most_common():
            print("  %-24s %d" % (k, v))
    if total_files == 0:
        print("[mask2poly] 没有找到任何 PNG，检查目录：%s"
              % (args.root or args.masks))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
