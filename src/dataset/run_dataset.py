"""Convenience entry point: python src/dataset/run_dataset.py --batch <dir>

Wraps build.py for batch-oriented invocation. For a full rebuild from raw data,
use build.py directly (see src/dataset/README.md).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Dataset pipeline entry point")
    ap.add_argument("--batch", default=None,
                    help="Batch directory (legacy wrapper; currently ignored)")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()

    cmd = [sys.executable, str(HERE / "build.py"),
           "--raw", args.raw, "--out", args.out]
    print("[run_dataset] " + " ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
