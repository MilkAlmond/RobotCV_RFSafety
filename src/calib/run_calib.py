"""Entry point for calibration: python src/calib/run_calib.py --batch <dir>

Wraps quantify.py with the batch-oriented invocation from src/calib/README.md.
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Calibration entry point")
    ap.add_argument("--batch", required=True, help="Batch directory containing pred.json")
    ap.add_argument("--config", default="configs/calib.yaml")
    ap.add_argument("--out", default=None, help="Output quant.json path")
    args = ap.parse_args()

    out = args.out or str(Path(args.batch) / "quant.json")
    cmd = [sys.executable, str(HERE / "quantify.py"),
           "--batch", args.batch, "--config", args.config, "--out", out]
    print("[run_calib] " + " ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
