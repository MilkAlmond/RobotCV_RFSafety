"""Fixed-seed train/val/test split for the dataset pipeline.

Standalone usage:
    python src/dataset/split.py --items <json list> --out <dir>

Imported by build.py:
    from split import split_items, DEFAULT_SEED, DEFAULT_RATIOS
"""
import argparse
import json
import random
from pathlib import Path

DEFAULT_SEED = 20261206
DEFAULT_RATIOS = (0.8, 0.1, 0.1)  # train / val / test


def split_items(items, seed=DEFAULT_SEED, ratios=DEFAULT_RATIOS):
    """Split a list of IDs into train/val/test deterministically.

    Same input -> same output on any machine / Python version.
    Sorts first so the result does not depend on input order.
    """
    ids = sorted(str(x) for x in items)
    rng = random.Random(seed)
    ids_shuffled = ids[:]
    rng.shuffle(ids_shuffled)

    n = len(ids_shuffled)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train = ids_shuffled[:n_train]
    val = ids_shuffled[n_train:n_train + n_val]
    test = ids_shuffled[n_train + n_val:]
    return train, val, test


def main():
    ap = argparse.ArgumentParser(description="Fixed-seed train/val/test split")
    ap.add_argument("--items", required=True, help="JSON file containing a list of item IDs")
    ap.add_argument("--out", required=True, help="Output directory for the split manifest")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    train, val, test = split_items(items, seed=args.seed, ratios=ratios)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": args.seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "splits": {"train": train, "val": val, "test": test},
    }
    (out / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[split] seed={args.seed} ratios={ratios}")
    print(f"[split] train={len(train)} val={len(val)} test={len(test)}")
    print(f"[split] manifest -> {out / 'split_manifest.json'}")


if __name__ == "__main__":
    main()
