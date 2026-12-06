# -*- coding: utf-8 -*-
"""按 CONTRACT.md v1.0 校验一个批次的 四件套 + masks。

纯标准库实现，不依赖第三方包。用法：
    python tools/validate_contract.py --batch data/sim/20261202_demo
退出码 0 = 全项 PASS，1 = 存在 FAIL。
"""
import argparse, csv, json, os, sys

FROZEN_COLS = ["frame_id", "timestamp_ms", "station_m", "pos_x_m", "pos_y_m", "pos_z_m",
               "pitch_deg", "yaw_deg", "roll_deg", "illum_lux", "speed_mps",
               "lateral_offset_m", "image_path"]
CLASS_KEYS = {0: "pavement_linear_crack", 1: "pavement_alligator_crack",
              2: "pavement_pothole", 3: "guardrail_corrosion",
              4: "guardrail_deformation", 5: "other"}
LEVELS = ["I", "II", "III", "IV", "none"]

errors, warnings, checks = [], [], []


def check(name, ok, detail=""):
    checks.append((name, ok, detail))
    if not ok:
        errors.append("%s：%s" % (name, detail))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True, help="批次目录")
    args = ap.parse_args()
    b = args.batch

    # ---- 1. frames_meta.csv ----
    fm = os.path.join(b, "frames_meta.csv")
    frame_ids = []
    if not os.path.isfile(fm):
        check("frames_meta.csv 存在", False, "文件缺失")
    else:
        with open(fm, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        header = rows[0] if rows else []
        check("frames_meta 表头与冻结字段一致", header == FROZEN_COLS,
              "实际=%s" % header)
        for i, r in enumerate(rows[1:], start=2):
            if len(r) != len(FROZEN_COLS):
                check("frames_meta 第%d行列数" % i, False, "列数=%d" % len(r))
                break
            frame_ids.append(r[0])

    # ---- 2. pred.json ----
    pred_insts = {}
    p = os.path.join(b, "pred.json")
    if not os.path.isfile(p):
        check("pred.json 存在", False, "文件缺失")
    else:
        d = load_json(p)
        for k in ("schema_version", "model", "thresholds", "frames"):
            check("pred.json 顶层含 %s" % k, k in d)
        for fr in d.get("frames", []):
            for pr in fr.get("predictions", []):
                iid = pr.get("inst_id")
                check("pred inst_id 唯一(%s)" % iid, iid not in pred_insts, "重复")
                pred_insts[iid] = pr
                check("pred class_key 合法(%s)" % iid,
                      CLASS_KEYS.get(pr.get("class_id")) == pr.get("class_key"),
                      "class_id=%s key=%s" % (pr.get("class_id"), pr.get("class_key")))
                mp = os.path.join(b, pr.get("mask_path", ""))
                check("pred 掩膜存在(%s)" % iid, os.path.isfile(mp), pr.get("mask_path"))
                if not (isinstance(pr.get("bbox_xyxy"), list) and len(pr["bbox_xyxy"]) == 4):
                    check("pred bbox 长度=4(%s)" % iid, False, str(pr.get("bbox_xyxy")))
        check("pred 帧数>0", len(d.get("frames", [])) > 0, "空")

    # ---- 3. quant.json ----
    quant_insts = {}
    q = os.path.join(b, "quant.json")
    if not os.path.isfile(q):
        check("quant.json 存在", False, "文件缺失")
    else:
        d = load_json(q)
        check("quant 含 calibration.scale_mm_per_px",
              "scale_mm_per_px" in d.get("calibration", {}), "缺比例因子")
        for it in d.get("instances", []):
            iid = it.get("inst_id")
            quant_insts[iid] = it
            check("quant inst 来自 pred(%s)" % iid, iid in pred_insts, "pred 中无此实例")
            if it.get("class_id") in (3, 4):
                check("护栏类 offset_mm 非空(%s)" % iid,
                      it.get("offset_mm") is not None, "护栏类必须给偏移量")
            qlt = it.get("quality", {})
            check("quant quality.mask_px>0(%s)" % iid,
                  isinstance(qlt.get("mask_px"), int) and qlt.get("mask_px") > 0, str(qlt))
            for fld in ("length_mm", "width_mm", "offset_mm", "area_cm2"):
                v = it.get(fld)
                if v is not None and not isinstance(v, (int, float)):
                    check("quant %s 数值(%s)" % (fld, iid), False, str(v))

    # ---- 4. risk.json ----
    r = os.path.join(b, "risk.json")
    if not os.path.isfile(r):
        check("risk.json 存在", False, "文件缺失")
    else:
        d = load_json(r)
        for k in ("schema_version", "ruleset", "instances", "summary"):
            check("risk.json 顶层含 %s" % k, k in d)
        tally = {lv: 0 for lv in LEVELS}
        for it in d.get("instances", []):
            iid = it.get("inst_id")
            check("risk inst 来自 quant(%s)" % iid, iid in quant_insts, "quant 中无此实例")
            lv = it.get("final_level")
            check("risk final_level 属于五档(%s)" % iid, lv in LEVELS, "level=%s" % lv)
            if lv in tally:
                tally[lv] += 1
            hits = it.get("rules_hit", [])
            check("risk 结论可追溯(%s)" % iid,
                  lv == "none" or len(hits) > 0, "非 none 但未命中任何规则")
            for h in hits:
                check("risk 命中含 rule_id(%s)" % iid, bool(h.get("rule_id")), "缺 rule_id")
                check("risk 命中含 value(%s)" % iid, "value" in h, "缺触发值")
        s = d.get("summary", {})
        check("risk summary 与实例分布一致", all(s.get(k, -1) == tally[k] for k in LEVELS),
              "summary=%s 实际=%s" % (s, tally))

    # ---- 输出 ----
    print("批次：%s" % b)
    print("帧数：%d　实例：pred=%d / quant=%d" %
          (len(frame_ids), len(pred_insts), len(quant_insts)))
    print("-" * 56)
    for name, ok, detail in checks:
        if not ok:
            print("  FAIL  %s  %s" % (name, detail))
    n_pass = sum(1 for _, ok, _ in checks if ok)
    print("-" * 56)
    print("校验项 %d　通过 %d　失败 %d" % (len(checks), n_pass, len(errors)))
    if errors:
        print("结论：FAIL —— 接口契约未满足，不得进入下游联调。")
        return 1
    print("结论：PASS —— 该批次满足接口契约 v1.0。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
