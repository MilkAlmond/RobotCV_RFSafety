"""Reference-object error verification for calibration (E + B / 4.4).

Given a CSV of reference measurements (true size in mm and measured pixel size),
compute per-row relative error and emit a summary + ready-to-paste Markdown table
for report section 4.4.

Input CSV columns: ref_id,true_mm,measured_px[,scale_mm_per_px]
Usage:
  python src/calib/verify_error.py --refs artifacts/ref_measurements.csv --out artifacts/calib_error_table.md
"""
import argparse
import csv
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description="Calibration reference error check")
    ap.add_argument("--refs", required=True, help="CSV with true_mm and measured_px")
    ap.add_argument("--scale", type=float, default=0.62, help="Fallback scale mm/px")
    ap.add_argument("--out", default="artifacts/calib_error_table.md")
    args = ap.parse_args()

    rows = []
    with open(args.refs, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            true_mm = float(r["true_mm"])
            px = float(r["measured_px"])
            scale = float(r.get("scale_mm_per_px") or args.scale)
            calc_mm = px * scale
            err = abs(calc_mm - true_mm) / true_mm * 100.0
            rows.append((r.get("ref_id", ""), true_mm, px, scale, calc_mm, err))

    errs = [r[5] for r in rows]
    mean_err = statistics.mean(errs) if errs else 0.0
    max_err = max(errs) if errs else 0.0

    md = [
        "# 标定误差验证（4.4 节，E + B）",
        "",
        "真值 = 参照物已知尺寸；反算值 = 测得像素 × 比例因子。相对误差 = |反算-真值|/真值 × 100%。",
        "",
        "| 参照物 | 真值 (mm) | 测得像素 (px) | 反算值 (mm) | 相对误差 (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for ref, true_mm, px, s, meas, err in rows:
        md.append("| %s | %.1f | %.1f | %.2f | %.3f |" % (ref, true_mm, px, meas, err))
    md += [
        "",
        "- 平均相对误差：**%.2f%%**" % (sum(r[5] for r in rows) / len(rows) if rows else 0.0),
        "- 最大相对误差：**%.3f%%**" % max_err,
        "",
        "误差来源：参照物边缘判定、透视畸变、俯仰角变化、掩膜像素离散化。",
        "若误差超标，按 R-4 改为「相对尺度」结论并如实说明局限。",
        "",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print("[calib] wrote %s" % out)
    print("[calib] references=%d  mean_err=%.3f%%  max_err=%.3f%%"
          % (len(rows), sum(r[5] for r in rows) / max(1, len(rows)), max([r[5] for r in rows] or [0])))


if __name__ == "__main__":
    main()
