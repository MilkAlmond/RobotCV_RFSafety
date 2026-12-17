"""逐类 IoU / Dice：pred.json + masks/ 对比 GT 标签图。

为什么不用 ultralytics 的 seg.map
-------------------------------
ultralytics 的 `metrics.seg.map` 是 mask mAP，不是 IoU。报告里写"mIoU"必须
由混淆矩阵自己算，否则数字对不上定义，答辩一问就穿。

GT 约定（与 mask2poly.py 一致）
------------------------------
    <gt>/<frame_id>.png   8 位灰度标签图，像素值 = class_id + 1，0 = 背景。
    拒绝 0/255 实例图、缺失帧/掩膜和尺寸不一致；不能静默丢弃困难样本。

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


def pred_labelmap(batch, frame, w, h):
    """把一帧内的实例掩膜合成为标签图（值 = class_id + 1）。"""
    canvas = np.zeros((h, w), dtype=np.uint8)
    for p in sorted(frame.get("predictions", []), key=lambda p: p.get("conf", 0), reverse=True):
        mp = batch / p.get("mask_path", "")
        if not mp.is_file():
            raise ValueError("预测掩膜缺失：%s" % mp)
        with Image.open(mp) as im:
            if im.mode != "L":
                raise ValueError("预测掩膜必须为 L 模式：%s" % mp)
            arr = np.array(im)
        if arr.shape[1] != w or arr.shape[0] != h:
            raise ValueError("预测掩膜与 GT 尺寸不一致：%s" % mp)
        if not set(np.unique(arr)) <= {0, 255}:
            raise ValueError("预测掩膜必须为 0/255：%s" % mp)
        cid = p["class_id"]
        if type(cid) is not int or cid not in range(6):
            raise ValueError("预测 class_id 不在契约类别空间内")
        canvas[(arr > 127) & (canvas == 0)] = cid + 1
    return canvas


def gt_labelmap(path, w, h):
    with Image.open(path) as im:
        if im.mode != "L":
            raise ValueError("GT 必须为 L 模式：%s" % path)
        arr = np.array(im)
    if arr.shape[1] != w or arr.shape[0] != h:
        raise ValueError("GT 尺寸不一致：%s" % path)
    uniq = set(int(v) for v in np.unique(arr))
    if not uniq <= set(range(7)):
        raise ValueError("GT 应为 class_id+1 标签图（0..6），不能用 0/255：%s" % path)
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
    if not classes or len(set(classes)) != len(classes) or any(c not in range(6) for c in classes):
        ap.error("classes 应为 0..5 内不重复的类别列表")

    data = load_pred(batch)
    fids = [frame["frame_id"] for frame in data.get("frames", [])]
    gt_ids = {path.stem for path in gt_dir.glob("*.png")}
    if len(set(fids)) != len(fids):
        raise ValueError("pred.json 含重复 frame_id")
    if set(fids) != gt_ids:
        raise ValueError("预测与 GT 帧集合不一致，缺预测=%s，缺GT=%s；无检出帧也必须显式输出空 predictions" %
                         (sorted(gt_ids-set(fids)), sorted(set(fids)-gt_ids)))
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    used = 0

    for frame in data.get("frames", []):
        fid = frame["frame_id"]
        gpath = gt_dir / (fid + ".png")
        with Image.open(gpath) as im:
            w, h = im.size
        pred = pred_labelmap(batch, frame, w, h)
        gt, _ = gt_labelmap(gpath, w, h)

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

    rows = []
    ious = []
    for c in classes:
        denom = tp[c] + fp[c] + fn[c]
        iou = tp[c] / denom if denom else float("nan")
        dice_denom = 2 * tp[c] + fp[c] + fn[c]
        dice = 2 * tp[c] / dice_denom if dice_denom else float("nan")
        ious.append(iou)
        rows.append((c, tp[c], fp[c], fn[c], iou, dice))

    print("[eval] 帧 %d（预测与 GT 完整对应）" % used)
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
    try:
        sys.exit(main())
    except (ValueError, KeyError, OSError) as exc:
        print("[eval] FAIL: %s" % exc)
        sys.exit(1)
