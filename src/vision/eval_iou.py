"""逐类 IoU / Dice：pred.json + masks/ 对比 GT 标签图。

为什么不用 ultralytics 的 seg.map
-------------------------------
ultralytics 的 `metrics.seg.map` 是 mask mAP，不是 IoU。报告里写"mIoU"必须
由混淆矩阵自己算，否则数字对不上定义，答辩一问就穿。

GT 约定（与 mask2poly.py 一致）
------------------------------
    <gt>/<frame_id>.png   8 位灰度标签图，像素值 = class_id + 1，0 = 背景。
    若整张图只有 0/255 两个值，按"单类二值图"处理，255 视为 class 0（会提示）。

用法
----
    python src/vision/eval_iou.py --batch data/sim/20261220_seg \\
        --gt data/processed_seg/masks/test --classes 0,1,2 \\
        --out artifacts/iou_table.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load_pred(batch):
    fp = batch / "pred.json"
    if not fp.exists():
        raise SystemExit("[eval] 缺少 %s" % fp)
    return json.loads(fp.read_text(encoding="utf-8"))


def pred_labelmap(batch, frame, w, h, binary_as_class0=False):
    """把一帧内的实例掩膜合成为标签图（值 = class_id + 1）。"""
    canvas = np.zeros((h, w), dtype=np.uint8)
    for p in frame.get("predictions", []):
        mp = batch / p.get("mask_path", "")
        if not mp.exists():
            continue
        with Image.open(mp) as im:
            arr = np.array(im.convert("L"))
        if arr.shape[1] != w or arr.shape[0] != h:
            arr = np.array(Image.fromarray(arr).resize((w, h), Image.NEAREST))
        cid = int(p["class_id"])
        canvas[(arr > 127) & (canvas == 0)] = cid + 1
    return canvas


def gt_labelmap(path, w, h):
    with Image.open(path) as im:
        arr = np.array(im.convert("L"))
    if arr.shape[1] != w or arr.shape[0] != h:
        arr = np.array(Image.fromarray(arr).resize((w, h), Image.NEAREST))
    uniq = set(int(v) for v in np.unique(arr))
    if uniq <= {0, 255}:
        out = np.zeros_like(arr, dtype=np.uint8)
        out[arr > 127] = 1          # 二值图视为 class 0
        return out, True
    return arr.astype(np.uint8), False


def main():
    ap = argparse.ArgumentParser(description="逐类 IoU / Dice")
    ap.add_argument("--batch", required=True, help="含 pred.json 与 masks/ 的批次目录")
    ap.add_argument("--gt", required=True, help="GT 标签图目录（<frame_id>.png）")
    ap.add_argument("--classes", default="0,1,2")
    ap.add_argument("--out", default=None, help="Markdown 表格输出路径")
    args = ap.parse_args()

    batch = Path(args.batch)
    gt_dir = Path(args.gt)
    classes = [int(x) for x in args.classes.split(",") if x.strip() != ""]

    data = load_pred(batch)
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    used = 0
    skipped = 0
    warned_binary = False

    for frame in data.get("frames", []):
        fid = frame["frame_id"]
        gpath = gt_dir / (fid + ".png")
        if not gpath.exists():
            skipped += 1
            continue
        with Image.open(gpath) as im:
            w, h = im.size
        pred = pred_labelmap(batch, frame, w, h)
        gt, is_binary = gt_labelmap(gpath, w, h)
        warned_binary = warned_binary or is_binary

        for c in classes:
            p = pred == (c + 1)
            g = gt == (c + 1)
            tp[c] += int(np.logical_and(p, g).sum())
            fp[c] += int(np.logical_and(p, ~g).sum())
            fn[c] += int(np.logical_and(~p, g).sum())
        used += 1

    if used == 0:
        print("[eval] 没有一帧能对上 GT，检查 <gt>/<frame_id>.png 命名")
        return 1
    if warned_binary:
        print("[eval] 提示：GT 中有二值图（0/255），已按单一类别处理")

    rows = []
    ious = []
    for c in classes:
        denom = tp[c] + fp[c] + fn[c]
        iou = tp[c] / denom if denom else float("nan")
        dice_denom = 2 * tp[c] + fp[c] + fn[c]
        dice = 2 * tp[c] / dice_denom if dice_denom else float("nan")
        ious.append(iou)
        rows.append((c, tp[c], fp[c], fn[c], iou, dice))

    print("[eval] 帧 %d（跳过无 GT %d）" % (used, skipped))
    print("%-6s %9s %9s %9s %8s %8s" % ("class", "TP", "FP", "FN", "IoU", "Dice"))
    for c, a, b, d, iou, dice in rows:
        print("%-6d %9d %9d %9d %8s %8s"
              % (c, a, b, d,
                 "n/a" if np.isnan(iou) else "%.4f" % iou,
                 "n/a" if np.isnan(dice) else "%.4f" % dice))
    valid = [x for x in ious if not np.isnan(x)]
    miou = float(np.mean(valid)) if valid else float("nan")
    print("-" * 52)
    print("mIoU（有效类别 %d 个）= %s" % (len(valid),
                                          "n/a" if np.isnan(miou) else "%.4f" % miou))

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# 逐类分割精度", "",
                 "| class_id | TP | FP | FN | IoU | Dice |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for c, a, b, d, iou, dice in rows:
            lines.append("| %d | %d | %d | %d | %s | %s |"
                         % (c, a, b, d,
                            "n/a" if np.isnan(iou) else "%.4f" % iou,
                            "n/a" if np.isnan(dice) else "%.4f" % dice))
        lines += ["", "mIoU = %s（有效类别 %d 个）"
                  % ("n/a" if np.isnan(miou) else "%.4f" % miou, len(valid)), ""]
        out.write_text("\n".join(lines), encoding="utf-8")
        print("[eval] 表格 -> %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
