# -*- coding: utf-8 -*-
"""生成一份端到端联调样例批次，覆盖 L1→L4 的全部契约文件。

纯标准库实现（自带极简 PNG 编码器），不需要任何第三方包。
用法：
    python tools/make_demo.py [--out data/sim/20261202_demo]
"""
import argparse, csv, json, os, struct, zlib

CLASS_KEYS = {0: "pavement_linear_crack", 1: "pavement_alligator_crack",
              2: "pavement_pothole", 3: "guardrail_corrosion",
              4: "guardrail_deformation", 5: "other"}


def write_gray_png(path, w, h, fn):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.append(fn(x, y) & 0xFF)

    def chunk(typ, data):
        return (struct.pack(">I", len(data)) + typ + data +
                struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


# 三个"帧"：底图 + 一块病害区域（仅示意，用于联调）
FRAMES = [
    {"frame_id": "000000", "station_m": 1010.0, "illum_lux": 8200.0,
     "defects": [{"bbox": (30, 40, 90, 46), "cls": 0}]},
    {"frame_id": "000001", "station_m": 1032.0, "illum_lux": 6100.0,
     "defects": [{"bbox": (40, 30, 120, 90), "cls": 1},
                 {"bbox": (100, 100, 150, 130), "cls": 2}]},
    {"frame_id": "000002", "station_m": 1055.0, "illum_lux": 4300.0,
     "defects": [{"bbox": (20, 20, 160, 70), "cls": 4}]},
]
W, H = 200, 160


def in_box(x, y, bb):
    return bb[0] <= x < bb[2] and bb[1] <= y < bb[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sim/20261202_demo")
    args = ap.parse_args()
    out = args.out
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    os.makedirs(os.path.join(out, "masks"), exist_ok=True)

    meta_rows = []
    pred_frames = []
    quant_insts = []
    risk_insts = []

    scale = 0.62  # mm/px

    for fr in FRAMES:
        fid = fr["frame_id"]
        # 底图：灰色噪点纹理
        write_gray_png(os.path.join(out, "frames", fid + ".png"), W, H,
                       lambda x, y: 150 + ((x * 7 + y * 13) % 40))
        preds = []
        for idx, df in enumerate(fr["defects"]):
            iid = "f%s_i%02d" % (fid, idx)
            mask_name = "%s_%02d.png" % (fid, idx)
            # 掩膜：病害区域内 255，其余 0
            write_gray_png(os.path.join(out, "masks", mask_name), W, H,
                           lambda x, y, bb=df["bbox"]: 255 if in_box(x, y, bb) else 0)
            bb = list(df["bbox"])
            npx = (bb[2] - bb[0]) * (bb[3] - bb[1])
            preds.append({
                "inst_id": iid, "class_id": df["cls"], "class_key": CLASS_KEYS[df["cls"]],
                "conf": round(0.75 + 0.05 * idx, 3), "bbox_xyxy": bb,
                "mask_path": "masks/" + mask_name,
            })
            # 量化：像素→毫米/平方厘米
            w_mm = round((bb[2] - bb[0]) * scale, 1)
            h_mm = round((bb[3] - bb[1]) * scale, 1)
            q = {"inst_id": iid, "frame_id": fid, "class_id": df["cls"],
                 "class_key": CLASS_KEYS[df["cls"]],
                 "length_mm": max(w_mm, h_mm), "width_mm": min(w_mm, h_mm),
                 "max_width_mm": min(w_mm, h_mm),
                 "area_cm2": round(npx * scale * scale / 100.0, 2),
                 "offset_mm": round(h_mm, 1) if df["cls"] in (3, 4) else None,
                 "orientation_deg": 0.0, "station_m": fr["station_m"],
                 "quality": {"mask_px": npx, "width_lt_3px": min(w_mm, h_mm) / scale < 3.0,
                             "valid": True, "notes": "demo sample"}}
            quant_insts.append(q)
            # 风险：演示规则（正式判据见 docs/rules/rules_v1.0.md）
            if df["cls"] in (0, 1):
                lv, rid, rtxt = "II", "R-CIV-01", "线裂/网裂宽度>3mm 判 II"
            elif df["cls"] == 2:
                lv, rid, rtxt = "III", "R-CIV-04", "坑槽面积超限 判 III"
            else:
                lv, rid, rtxt = "III", "R-CIV-06", "护栏变形偏移>30mm 判 III"
            risk_insts.append({
                "inst_id": iid, "frame_id": fid, "class_key": CLASS_KEYS[df["cls"]],
                "rules_hit": [{"rule_id": rid, "rule_text": rtxt,
                               "param": "width_mm", "value": q["width_mm"],
                               "threshold": 3.0, "grade": lv}],
                "civil_grade": lv, "traffic_grade": "none", "final_level": lv,
                "action": "列入修复计划，建议 30 天内处治",
                "station_m": fr["station_m"], "evidence_img": None,
            })
        pred_frames.append({"frame_id": fid, "image_path": "frames/%s.png" % fid,
                            "predictions": preds})
        meta_rows.append([fid, 0, "%.1f" % fr["station_m"], "1.20", "0.00", "0.95",
                          "-18.0", "0.0", "0.0", "%.0f" % fr["illum_lux"],
                          "1.20", "0.15", "frames/%s.png" % fid])

    with open(os.path.join(out, "frames_meta.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_id", "timestamp_ms", "station_m", "pos_x_m", "pos_y_m", "pos_z_m",
                    "pitch_deg", "yaw_deg", "roll_deg", "illum_lux", "speed_mps",
                    "lateral_offset_m", "image_path"])
        w.writerows(meta_rows)

    with open(os.path.join(out, "pred.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": "1.0",
                   "model": {"name": "seg_yolov8s", "backbone": "yolov8s",
                             "weights": "seg_yolov8s_20261213.pt", "date": "2026-12-13"},
                   "thresholds": {"conf": 0.25, "iou": 0.5},
                   "frames": pred_frames}, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out, "quant.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": "1.0",
                   "calibration": {"method": "reference_object", "scale_mm_per_px": scale,
                                   "reference": "guardrail_beam_height", "ref_true_mm": 110.0,
                                   "ref_meas_mm": round(110 * 1.0018, 1), "err_pct": 0.18,
                                   "per_frame_scale": {}},
                   "instances": quant_insts}, f, ensure_ascii=False, indent=2)

    tally = {"I": 0, "II": 0, "III": 0, "IV": 0, "none": 0}
    for it in risk_insts:
        tally[it["final_level"]] += 1
    with open(os.path.join(out, "risk.json"), "w", encoding="utf-8") as f:
        json.dump({"schema_version": "1.0",
                   "ruleset": {"name": "civil+traffic+coupling", "version": "1.0",
                               "source_doc": "docs/rules/rules_v1.0.md"},
                   "instances": risk_insts, "summary": tally}, f, ensure_ascii=False, indent=2)

    print("已生成样例批次：%s" % out)
    print("  帧 %d，实例 %d，等级分布 %s" % (len(FRAMES), len(quant_insts), tally))
    print("  下一步：python tools/validate_contract.py --batch %s" % out)


if __name__ == "__main__":
    main()
