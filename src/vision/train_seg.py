"""训练入口：调 ultralytics 训分割，并把结果追加到 artifacts/exp_log.csv。

三个用途
--------
1. 造一份 24 张的合成数据集，用来验证 Kaggle/本地环境能不能跑通（不依赖任何下载）
2. 真训练（支持断点续训）
3. 每跑完一次，自动往 exp_log.csv 追加一行，保证报告里的数字都有出处

用法
----
    # 1) 造冒烟数据（640x480，三类，各 24 个实例）
    python src/vision/train_seg.py --make-smoke-data /kaggle/working/smoke --n 24

    # 2) 冒烟训练（2 轮，只看 loss 和权重是否生成）
    python src/vision/train_seg.py --data /kaggle/working/smoke/data.yaml \
        --model yolov8n-seg.pt --epochs 2 --imgsz 640 --batch 4 --name smoke

    # 3) 真训练
    python src/vision/train_seg.py --data configs/seg3.yaml \
        --model yolov8s-seg.pt --epochs 150 --imgsz 1024 --batch 8 --name seg3_yolov8s

    # 4) 断点续训（Kaggle 配额中断后用）
    python src/vision/train_seg.py --resume runs/seg3_yolov8s/weights/last.pt

注意
----
- exp_log.csv 的 mAP 记的是 **mask mAP50-95**；mIoU 这一列留空，
  由 eval_iou.py 单独算（两者定义不同，不能互相替代）。
- 追加是"读表头 → 同一格式写一行"，不会重排已有行。
"""
import argparse
import csv
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
EXP_LOG = REPO / "artifacts" / "exp_log.csv"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CLASS_NAMES = ["pavement_linear_crack", "pavement_alligator_crack", "pavement_pothole"]
HEADER = ["日期", "任务", "骨干", "数据集", "训练轮数", "mAP", "mIoU", "备注", "执行人"]


# ------------------------------------------------------------------ 工具
def append_exp_log(row, log_path=EXP_LOG):
    """按固定表头追加一行；表头不存在时先写表头。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = not log_path.exists() or log_path.stat().st_size == 0
    with open(log_path, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if need_header:
            w.writerow(HEADER)
        w.writerow([row.get(k, "") for k in HEADER])
    print("[train] 实验记录已追加 -> %s" % log_path)
    print("        " + " | ".join(str(row.get(k, "")) for k in HEADER))


def pick_metric(results, keys):
    """从 ultralytics 返回的 results_dict 里按候选键取名，取不到返回 None。"""
    rd = {}
    try:
        rd = dict(getattr(results, "results_dict", {}) or {})
    except Exception:
        return None, {}
    for k in keys:
        if k in rd and rd[k] is not None:
            value = float(rd[k])
            if math.isfinite(value):
                return value, rd
    return None, rd


# ------------------------------------------------------------- 冒烟数据
def make_smoke_data(root, n=24, size=(640, 480)):
    """生成合成分割数据集：标签图像素值 = class_id + 1。"""
    from mask2poly import convert_one
    import cv2

    root = Path(root).resolve()
    if n < 4:
        raise ValueError("冒烟数据至少需要 4 张")
    if root.exists() and any(root.iterdir()):
        raise ValueError("冒烟输出目录非空，请指定新目录：%s" % root)
    rng = np.random.default_rng(20261213)
    n_train = max(2, int(n * 0.8))
    n_val = max(1, int(n * 0.1))
    n_test = max(0, n - n_train - n_val)
    splits = [("train", n_train), ("val", n_val), ("test", n_test)]

    made = 0
    for split, cnt in splits:
        for sub in ("images", "masks"):
            (root / sub / split).mkdir(parents=True, exist_ok=True)
        for i in range(cnt):
            fid = "%s_%03d" % (split, i)
            base = np.full((size[1], size[0], 3), 108, dtype=np.uint8)
            base = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
            label = np.zeros((size[1], size[0]), dtype=np.uint8)

            # class 0：斜向裂缝（值 1）
            x0, y0 = int(rng.integers(20, 200)), int(rng.integers(20, 200))
            x1, y1 = x0 + int(rng.integers(180, 380)), y0 + int(rng.integers(60, 200))
            cv2.line(label, (x0, y0), (x1, y1), 1, thickness=int(rng.integers(3, 6)))
            # class 1：网裂区域（值 2）
            cx, cy = int(rng.integers(320, 600)), int(rng.integers(80, 380))
            rr = int(rng.integers(28, 55))
            cv2.ellipse(label, (cx, cy), (rr, int(rr * 0.7)), 0, 0, 360, 2, -1)
            # class 2：坑槽（值 3）
            px, py = int(rng.integers(60, 560)), int(rng.integers(60, 400))
            cv2.ellipse(label, (px, py), (int(rng.integers(14, 26)), int(rng.integers(10, 20))),
                        0, 0, 360, 3, -1)

            Image.fromarray(base).save(root / "images" / split / (fid + ".jpg"), quality=92)
            Image.fromarray(label).save(root / "masks" / split / (fid + ".png"))
            convert_one(root / "masks" / split / (fid + ".png"),
                        root / "labels" / split / (fid + ".txt"),
                        min_area=20, eps_ratio=0.002, max_points=200, nc_hint=6)
            made += 1

    yaml_lines = [
        "# 冒烟数据集（train_seg.py --make-smoke-data 生成）",
        "path: %s" % root.as_posix(),
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "nc: %d" % len(CLASS_NAMES),
        "names:",
    ] + ["  %d: %s" % (i, n_) for i, n_ in enumerate(CLASS_NAMES)]
    (root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print("[smoke] 生成 %d 张 -> %s" % (made, root))
    print("[smoke] 配置 -> %s" % (root / "data.yaml"))
    return root / "data.yaml"


# ----------------------------------------------------------------- 训练
def train(args):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[train] 未安装 ultralytics：pip install ultralytics")
        return 1

    if args.resume:
        print("[train] 断点续训：%s" % args.resume)
        model = YOLO(args.resume)
        if model.task != "segment":
            raise ValueError("只允许续训实例分割模型")
        results = model.train(resume=True)
        run_name = Path(args.resume).resolve().parents[1].name
        dataset = "(resume)"
        epochs = "(resume)"
    else:
        if not args.data:
            print("[train] 需要 --data，或用 --make-smoke-data 先生成")
            return 1
        print("[train] 训练：data=%s model=%s epochs=%d imgsz=%d"
              % (args.data, args.model, args.epochs, args.imgsz))
        model = YOLO(args.model)
        if model.task != "segment":
            raise ValueError("需要 -seg 分割模型，不能使用检测模型")
        results = model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            device=args.device, project=str(Path(args.project).resolve()), name=args.name,
            exist_ok=False, patience=args.patience, seed=0, deterministic=True,
            workers=args.workers, val=True, mosaic=args.mosaic,
            amp=args.amp, plots=args.plots,
        )
        run_name = args.name
        dataset = Path(args.data).stem
        epochs = args.epochs

    # --- 指标 ---
    map95, rd = pick_metric(results, [
        "metrics/seg/mAP50-95(M)", "metrics/mAP50-95(M)",
    ])
    map50, _ = pick_metric(results, [
        "metrics/seg/mAP50(M)", "metrics/mAP50(M)",
    ])

    save_dir = Path(getattr(getattr(model, "trainer", None), "save_dir", REPO / "runs" / run_name))
    best = save_dir / "weights" / "best.pt"
    run_name = save_dir.name
    (save_dir / "results_metrics.json").write_text(
        json.dumps(rd, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("\n[train] 输出目录：%s" % save_dir)
    print("[train] 权重：%s  %s" % (best, "存在" if best.exists() else "缺失"))
    print("[train] mask mAP50-95 = %s | mAP50 = %s"
          % ("n/a" if map95 is None else "%.4f" % map95,
             "n/a" if map50 is None else "%.4f" % map50))

    if not args.no_log:
        append_exp_log({
            "日期": date.today().isoformat(),
            "任务": "seg",
            "骨干": Path(args.model).stem if not args.resume else "(resume)",
            "数据集": dataset,
            "训练轮数": epochs,
            "mAP": "" if map95 is None else round(map95, 4),
            "mIoU": "",
            "备注": "%s｜mask mAP50=%s｜mIoU 待 eval_iou.py" % (
                run_name, "n/a" if map50 is None else round(map50, 4)),
            "执行人": args.executor,
        }, log_path=Path(args.exp_log))
    return 0


def main():
    ap = argparse.ArgumentParser(description="分割训练 + 实验记录")
    ap.add_argument("--make-smoke-data", dest="smoke_dir", default=None,
                    help="生成合成数据集到该目录，然后退出")
    ap.add_argument("--n", type=int, default=24, help="冒烟数据张数")
    ap.add_argument("--data", default=None, help="ultralytics 数据集 yaml")
    ap.add_argument("--model", default="yolov8n-seg.pt")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default=None, help="0 或 cpu；Kaggle 一般 0")
    ap.add_argument("--name", default="smoke")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--mosaic", type=float, default=0.0, help="默认关闭 mosaic，避免切断裂纹")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--project", default=str(REPO / "runs"))
    ap.add_argument("--exp-log", default=str(EXP_LOG), help="冒烟试验应使用独立日志")
    ap.add_argument("--resume", default=None, help="last.pt 路径")
    ap.add_argument("--executor", default="D")
    ap.add_argument("--no-log", action="store_true", help="不写 exp_log.csv")
    args = ap.parse_args()
    if not 0 <= args.mosaic <= 1:
        ap.error("mosaic 必须位于 [0,1]")

    if args.smoke_dir:
        make_smoke_data(args.smoke_dir, n=args.n)
        print("\n下一步：python src/vision/train_seg.py --data %s "
              "--model yolov8n-seg.pt --epochs 2 --imgsz 640 --name smoke"
              % (Path(args.smoke_dir) / "data.yaml"))
        return 0
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
