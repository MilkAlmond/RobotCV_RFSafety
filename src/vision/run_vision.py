"""批次目录 -> pred.json + masks/（严格按 CONTRACT.md 第五节）。

两种模式
--------
    --mock              把批次里已有的 masks/ 当作"模型输出"，重建 pred.json。
                        不加载任何权重，用来验证契约适配层写得对不对。
    --weights xxx.pt    用 ultralytics YOLO-seg 真推理。

用法
----
    # 契约自测（不需要模型，几秒跑完）
    python src/vision/run_vision.py --batch data/sim/20261202_demo --mock
    python tools/validate_contract.py --batch data/sim/20261202_demo   # 应 53/53

    # 真推理
    python src/vision/run_vision.py --batch data/sim/20261220_seg \\
        --weights artifacts/seg_yolov8s_20261220.pt --imgsz 1024 --conf 0.25

契约硬要求（本脚本逐条落实）
--------------------------
1. inst_id 形如 f<frame_id>_i<两位序号>，全局唯一
2. 掩膜为 8 位灰度 PNG，前景 255 / 背景 0，尺寸 == 原图
3. conf 保留三位小数，低于阈值不写入
4. class_id 只取契约的 0..5，并同时给出 class_key
5. bbox_xyxy 四个数
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CLASSES_JSON = REPO / "contracts" / "classes.json"
FALLBACK_KEYS = [
    "pavement_linear_crack", "pavement_alligator_crack", "pavement_pothole",
    "guardrail_corrosion", "guardrail_deformation", "other",
]


# ---------------------------------------------------------------- 小工具
def load_class_keys():
    if CLASSES_JSON.exists():
        try:
            data = json.loads(CLASSES_JSON.read_text(encoding="utf-8"))
            keys = {c["class_id"]: c["class_key"] for c in data["classes"]}
            if keys:
                return keys
        except Exception:
            pass
    return dict(enumerate(FALLBACK_KEYS))


def load_meta(batch):
    fp = batch / "frames_meta.csv"
    meta = {}
    if not fp.exists():
        return meta
    with open(fp, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            meta[row.get("frame_id", "")] = row
    return meta


def resolve_image(batch, frame_id, meta):
    """按 frames_meta.image_path -> frames/<id>.<ext> 的顺序找图。"""
    rel = (meta.get(frame_id) or {}).get("image_path")
    if rel:
        p = batch / rel
        if p.exists():
            return p
    for ext in (".jpg", ".jpeg", ".png", ".bmp"):
        p = batch / "frames" / (frame_id + ext)
        if p.exists():
            return p
    return None


def image_size(path):
    """原图尺寸；文件不存在或读不了时返回 None（不要编一个默认值，
    否则会把掩膜上采样到虚假尺寸，量化结果全错）。"""
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def mask_bbox(mask_arr):
    ys, xs = np.nonzero(mask_arr)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def save_mask(path, mask_arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask_arr > 0).astype(np.uint8) * 255, mode="L").save(path)


def same_mask(path, mask_arr):
    """已有掩膜与待写入的是否像素级一致（一致就不重写，避免二进制 churn）。"""
    if not path.exists():
        return False
    try:
        with Image.open(path) as im:
            old = np.array(im.convert("L"))
        cur = (mask_arr > 0).astype(np.uint8) * 255
        return old.shape == cur.shape and np.array_equal(old, cur)
    except Exception:
        return False


def write_pred(batch, payload):
    out = batch / "pred.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    n = sum(len(f["predictions"]) for f in payload["frames"])
    print("[vision] pred.json -> %s  (%d 帧 / %d 实例)" % (out, len(payload["frames"]), n))


# ---------------------------------------------------------------- mock 模式
def run_mock(batch, model_name, backbone, weights_tag):
    """把已有的 masks/ 当成模型输出：重算 bbox、重写 pred.json、归一化掩膜。"""
    masks_dir = batch / "masks"
    if not masks_dir.is_dir():
        print("[vision] mock 模式需要批次内已有 masks/ 目录：%s" % masks_dir)
        return None
    print("[vision] 注意：mock 会覆盖 %s 下的 pred.json 与 masks/；"
          "若要保留样例，先把整个批次复制一份再跑" % batch)

    meta = load_meta(batch)
    old = {}
    old_frames = []
    old_pred = batch / "pred.json"
    if old_pred.exists():
        try:
            d = json.loads(old_pred.read_text(encoding="utf-8"))
            old_frames = [f["frame_id"] for f in d.get("frames", [])]
            for f in d.get("frames", []):
                for p in f.get("predictions", []):
                    old[p["inst_id"]] = p
        except Exception:
            pass

    # masks/<frame>_<idx>.png
    grouped = {}
    for p in sorted(masks_dir.glob("*.png")):
        stem = p.stem
        if "_" not in stem:
            continue
        frame, idx = stem.rsplit("_", 1)
        if not idx.isdigit():
            continue
        grouped.setdefault(frame, []).append((int(idx), p))

    frame_ids = old_frames or sorted(grouped)
    for fid in sorted(grouped):
        if fid not in frame_ids:
            frame_ids.append(fid)

    class_keys = load_class_keys()
    frames = []
    warned_missing = False
    for fid in frame_ids:
        img = resolve_image(batch, fid, meta)
        w = h = None
        if img is not None:
            w, h = image_size(img) or (None, None)
        rel_img = (meta.get(fid) or {}).get("image_path") or (
            str(img.relative_to(batch)).replace("\\", "/") if img else "frames/%s.jpg" % fid)

        preds = []
        for idx, mpath in sorted(grouped.get(fid, [])):
            with Image.open(mpath) as im:
                arr = np.array(im.convert("L"))
            mh, mw = arr.shape[:2]
            if w is None:
                # 没有原图（frames/ 不入库）：以掩膜尺寸为准，绝不上采样
                w, h = mw, mh
                if not warned_missing:
                    print("[vision] 提示：%s 缺少原图，按掩膜尺寸 %dx%d 处理"
                          "（frames/ 被 .gitignore 忽略，属正常）" % (fid, w, h))
                    warned_missing = True
            elif (mw, mh) != (w, h):
                print("[vision] 警告：掩膜尺寸 %dx%d 与原图 %dx%d 不一致，已缩放"
                      % (mw, mh, w, h))
                arr = np.array(Image.fromarray(arr).resize((w, h), Image.NEAREST))
            bbox = mask_bbox(arr)
            if bbox is None:
                continue
            inst_id = "f%s_i%02d" % (fid, idx)
            src = old.get(inst_id, {})
            cid = int(src.get("class_id", 0))
            conf_v = round(float(src.get("conf", 0.90)), 3)
            dst_mask = batch / "masks" / (fid + "_%02d.png" % idx)
            if not same_mask(dst_mask, arr):
                save_mask(dst_mask, arr)
            preds.append({
                "inst_id": inst_id,
                "class_id": cid,
                "class_key": class_keys.get(cid, FALLBACK_KEYS[0]),
                "conf": conf_v,
                "bbox_xyxy": bbox,
                "mask_path": "masks/%s_%02d.png" % (fid, idx),
            })
        frames.append({"frame_id": fid, "image_path": rel_img, "predictions": preds})

    return {
        "schema_version": "1.0",
        "model": {"name": model_name, "backbone": backbone,
                  "weights": weights_tag, "date": date.today().isoformat()},
        "thresholds": {"conf": 0.0, "iou": 0.5},
        "frames": frames,
    }


# ---------------------------------------------------------------- 真推理
def run_model(batch, weights, imgsz, conf_th, iou_th, model_name, backbone, device):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[vision] 未安装 ultralytics：pip install ultralytics")
        return None

    meta = load_meta(batch)
    frame_ids = list(meta.keys())
    if not frame_ids:
        frames_dir = batch / "frames"
        if frames_dir.is_dir():
            frame_ids = sorted(
                p.stem for p in frames_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not frame_ids:
        print("[vision] 找不到帧：检查 frames/ 与 frames_meta.csv")
        return None

    model = YOLO(weights)
    class_keys = load_class_keys()
    frames = []

    for fid in frame_ids:
        img_path = resolve_image(batch, fid, meta)
        if img_path is None:
            print("[vision] 跳过 %s：找不到图像" % fid)
            continue
        w, h = image_size(img_path)
        res = model.predict(str(img_path), imgsz=imgsz, conf=conf_th, iou=iou_th,
                            device=device, verbose=False)[0]

        preds = []
        if res.masks is not None and len(res.masks) > 0:
            polys = res.masks.xy
            clss = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            keep = 0
            for poly, cid, cf in zip(polys, clss, confs):
                if poly is None or len(poly) < 3 or float(cf) < conf_th:
                    continue
                mask = np.zeros((h, w), dtype=np.uint8)
                pts = np.round(np.asarray(poly)).astype(np.int32)
                try:
                    import cv2
                    cv2.fillPoly(mask, [pts], 255)
                except ImportError:
                    from PIL import ImageDraw
                    m = Image.fromarray(mask)
                    ImageDraw.Draw(m).polygon([tuple(p) for p in pts.tolist()], fill=255)
                    mask = np.array(m)
                bbox = mask_bbox(mask)
                if bbox is None:
                    continue
                cid = int(cid)
                if cid not in class_keys:
                    continue
                save_mask(batch / "masks" / ("%s_%02d.png" % (fid, keep)), mask)
                preds.append({
                    "inst_id": "f%s_i%02d" % (fid, keep),
                    "class_id": cid,
                    "class_key": class_keys[cid],
                    "conf": round(float(cf), 3),
                    "bbox_xyxy": bbox,
                    "mask_path": "masks/%s_%02d.png" % (fid, keep),
                })
                keep += 1

        frames.append({
            "frame_id": fid,
            "image_path": str(img_path.relative_to(batch)).replace("\\", "/"),
            "predictions": preds,
        })

    return {
        "schema_version": "1.0",
        "model": {"name": model_name, "backbone": backbone,
                  "weights": Path(weights).name, "date": date.today().isoformat()},
        "thresholds": {"conf": conf_th, "iou": iou_th},
        "frames": frames,
    }


def main():
    ap = argparse.ArgumentParser(description="批次 -> pred.json + masks/")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--mock", action="store_true", help="不推理，用已有 masks 重建 pred.json")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default=None)
    ap.add_argument("--name", default="seg_yolov8s")
    ap.add_argument("--backbone", default="yolov8s-seg")
    args = ap.parse_args()

    batch = Path(args.batch)
    if not batch.is_dir():
        print("[vision] 批次目录不存在：%s" % batch)
        return 1

    if args.mock:
        payload = run_mock(batch, args.name, args.backbone, "mock")
    else:
        if not args.weights:
            print("[vision] 需要 --weights，或加 --mock 做契约自测")
            return 1
        payload = run_model(batch, args.weights, args.imgsz, args.conf, args.iou,
                            args.name, args.backbone, args.device)

    if payload is None:
        return 1
    write_pred(batch, payload)
    print("[vision] 下一步：python tools/validate_contract.py --batch %s" % batch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
