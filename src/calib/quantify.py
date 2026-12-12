"""Pixel-to-physical quantification (E / 12-13).

Reads a batch's pred.json + masks + frames_meta.csv, converts pixel measurements
to millimetres via a reference-object scale (with optional pitch compensation),
and writes quant.json exactly matching contracts/quant.schema.json.

Usage:
  python src/calib/quantify.py --batch data/sim/20261202_demo --out artifacts/quant.json
  python src/calib/quantify.py --batch <dir> --config configs/calib.yaml --out <path>

Standard library only; cross-platform.
"""
import argparse
import csv
import json
import math
import struct
import zlib
from pathlib import Path

CLASS_KEYS = [
    "pavement_linear_crack",      # 0
    "pavement_alligator_crack",   # 1
    "pavement_pothole",           # 2
    "guardrail_corrosion",        # 3
    "guardrail_deformation",      # 4
    "other",                      # 5
]
GUARDRAIL_IDS = {3, 4}


# ---------- minimal YAML subset parser (no PyYAML dependency) ----------
def load_config(path):
    """Parse the small subset of YAML used in configs/calib.yaml."""
    cfg = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip() or ":" not in line:
            continue
        key, val = line.split(":", 1)
        key, val = key.strip(), val.strip()
        if not val:
            continue
        if val == "{}":
            cfg[key] = {}
        elif val.lower() in ("true", "false"):
            cfg[key] = val.lower() == "true"
        else:
            try:
                cfg[key] = float(val) if "." in val or "e" in val.lower() else int(val)
            except ValueError:
                cfg[key] = val
    return cfg


# ---------- minimal PNG reader (grayscale / RGB, no Pillow) ----------
def read_png_size(path):
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def read_png_gray(path):
    """Return (width, height, pixels) where pixels[y][x] is 0..255 grayscale."""
    data = Path(path).read_bytes()
    pos = 8
    width = height = bit_depth = color_type = None
    idat = b""
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        if ctype == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat += chunk
        elif ctype == b"IEND":
            break
        pos += 12 + length
    if bit_depth != 8 or color_type not in (0, 2):
        raise ValueError("unsupported PNG (bit_depth=%s color=%s)" % (bit_depth, color_type))
    channels = 1 if color_type == 0 else 3
    raw = zlib.decompress(idat)
    stride = width * channels
    pixels = []
    prev = bytearray(stride)
    idx = 0
    for _ in range(height):
        filt = raw[idx]
        idx += 1
        row = bytearray(raw[idx:idx + stride])
        idx += stride
        for i in range(stride):
            a = row[i - channels] if i >= channels else 0
            b = prev[i]
            c = prev[i - channels] if i >= channels else 0
            if filt == 1:
                row[i] = (row[i] + a) & 0xFF
            elif filt == 2:
                row[i] = (row[i] + b) & 0xFF
            elif filt == 3:
                row[i] = (row[i] + ((a + b) // 2)) & 0xFF
            elif filt == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        if channels == 1:
            pixels.append(list(row))
        else:
            pixels.append([int(0.299 * row[i] + 0.587 * row[i + 1] + 0.114 * row[i + 2])
                           for i in range(0, len(row), 3)])
        prev = row
    return width, height, pixels


def mask_stats(path):
    """Compute foreground pixel count, width in px, length in px, orientation."""
    w, h, px = read_png_gray(path)
    coords = [(x, y) for y in range(h) for x in range(w) if px[y][x] >= 128]
    if not coords:
        return 0, 0.0, 0.0, 0.0, 0.0
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    bw, bh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
    width_px = float(min(bw, bh))
    length_px = float(max(bw, bh))
    # orientation from bounding-box aspect (crude but deterministic)
    orientation = 0.0 if bw >= bh else 90.0
    return len(coords), width_px, length_px, orientation, float(bw)


def load_meta(batch):
    meta = {}
    fp = Path(batch) / "frames_meta.csv"
    if not fp.exists():
        return meta
    with open(fp, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            meta[row["frame_id"]] = row
    return meta


def pitch_factor(pitch_deg, enabled):
    """Ground-plane longitudinal scale correction: 1 / cos(|pitch|)."""
    if not enabled or pitch_deg is None:
        return 1.0
    angle = abs(float(pitch_deg))
    if angle >= 89.0:
        return 1.0 / math.cos(math.radians(89.0))
    return 1.0 / math.cos(math.radians(angle))


def main():
    ap = argparse.ArgumentParser(description="Pixel-to-physical quantification")
    ap.add_argument("--batch", required=True, help="Batch directory with pred.json")
    ap.add_argument("--config", default="configs/calib.yaml")
    ap.add_argument("--out", default="artifacts/quant.json")
    args = ap.parse_args()

    batch = Path(args.batch)
    cfg = load_config(args.config) if Path(args.config).exists() else {}
    scale = float(cfg.get("scale_mm_per_px", 0.62))
    method = cfg.get("method", "reference_object")
    ref = cfg.get("reference", "guardrail_beam_height")
    ref_true = float(cfg.get("ref_true_mm", 110.0))
    per_frame = cfg.get("per_frame_scale", {}) or {}
    pitch_on = bool(cfg.get("enable_pitch_compensation", True))
    min_w_px = int(cfg.get("min_width_px", 3))

    pred = json.loads((batch / "pred.json").read_text(encoding="utf-8"))
    meta = load_meta(batch)

    instances = []
    for frame in pred.get("frames", []):
        fid = frame["frame_id"]
        m = meta.get(fid, {})
        pitch = m.get("pitch_deg")
        if pitch is None:
            pitch = cfg.get("default_pitch_deg")
        pf = pitch_factor(pitch, pitch_on)
        s = float(per_frame.get(fid, scale))

        for p in frame.get("predictions", []):
            mask_rel = p.get("mask_path")
            if not mask_rel:
                continue
            mask_path = batch / mask_rel
            if not mask_path.exists():
                continue
            mask_px, width_px, length_px, orient, bbox_w = mask_stats(mask_path)
            if mask_px == 0:
                continue
            cid = int(p["class_id"])
            ckey = p.get("class_key") or CLASS_KEYS[cid]

            # Physical quantities. Longitudinal dimension gets pitch correction;
            # transverse (width) does not.
            length_mm = round(length_px * s * pf, 2)
            width_mm = round(width_px * s, 2)
            max_width_mm = round(width_px * s, 2)
            area_cm2 = round(mask_px * (s * s) / 100.0, 3)

            width_lt_3 = width_px < min_w_px
            inst = {
                "inst_id": p.get("inst_id", "f%s_i00" % fid),
                "frame_id": fid,
                "class_id": cid,
                "class_key": ckey,
                "length_mm": length_mm,
                "width_mm": width_mm,
                "max_width_mm": max_width_mm,
                "area_cm2": area_cm2,
                "offset_mm": round(width_mm, 2) if cid in GUARDRAIL_IDS else None,
                "orientation_deg": round(orient, 1),
                "station_m": float(m["station_m"]) if m.get("station_m") else None,
                "quality": {
                    "mask_px": int(mask_px),
                    "width_lt_3px": bool(width_lt_3),
                    "valid": not width_lt_3,
                    "notes": "width<3px, unreliable" if width_lt_3 else "",
                },
            }
            instances.append(inst)

    # Reference-object back-calculation error.
    # ref_measured_px must come from B's real measurement; we never invent it.
    ref_meas_px = cfg.get("ref_measured_px")
    if ref_meas_px is not None:
        ref_meas = float(ref_meas_px)
        calc_mm = ref_meas * scale
        err_pct = round(abs(calc_mm - ref_true) / ref_true * 100.0, 3) if ref_true else None
    else:
        ref_meas = None
        err_pct = None

    calibration = {
        "method": method,
        "scale_mm_per_px": scale,
        "reference": ref,
        "ref_true_mm": ref_true,
        "per_frame_scale": per_frame,
    }
    if ref_meas is not None:
        calibration["ref_meas_mm"] = round(ref_meas * scale, 2)
        calibration["err_pct"] = err_pct
    quant = {
        "schema_version": "1.0",
        "calibration": calibration,
        "instances": instances,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(quant, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[quantify] batch=%s" % batch)
    print("[quantify] scale=%.4f mm/px  pitch_comp=%s" % (scale, pitch_on))
    print("[quantify] instances=%d -> %s" % (len(instances), out))


if __name__ == "__main__":
    main()
