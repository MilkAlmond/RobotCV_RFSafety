"""D 的数据交接工具，Python 3.10+，依赖 Pillow。请在仓库根目录运行。

python prepare_vision_data.py prepare
    只读 data/processed。默认抽取 train 24、val 6、test 0，优先均衡覆盖三类。
    用 _tmp/d_review/images 下的干净图片做标注，preview 为框参考图，请勿用于训练。
    类别依次为 0 线裂、1 网裂、2 坑槽。每张图的所有可见病害都要标。
    将人工复核后的 YOLO 分割多边形文件放入 _tmp/d_review/polygons/对应子集/同名.txt。
    每行一个实例，格式为 class_id x1 y1 x2 y2 x3 y3 ...，坐标归一化到 0~1。
    经复核确实无病害的图可用空 txt 明示，缺少 txt 会报错。
python prepare_vision_data.py pack
    保留多边形作为实例真值，同时生成评估用 0/1/2/3 单通道 PNG。
    此时无需运行 mask2poly.py。输出目录默认 data/processed_seg，已有目录不覆盖。
    data.yaml 指向本机绝对路径，换机器须更新 path。数据目录不要提交 Git。
    要准备全量（含锁定测试集），运行 prepare --counts all --work _tmp/d_full；
    同名图片已标注的文件可按原子集复用。再用 pack --work _tmp/d_full --out 新目录。
    仅能检查格式和划分，不能自动确认多边形真实、完整，标注质量需人工复核。
"""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

SPLITS = ("train", "val", "test")
NAMES = ("pavement_linear_crack", "pavement_alligator_crack", "pavement_pothole")
COLORS = ("#ffb000", "#28e6cd", "#ff528a")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filename(name):
    check(
        isinstance(name, str)
        and name
        and "/" not in name
        and "\\" not in name
        and ":" not in name
        and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"},
        f"无效图像名 {name}",
    )
    return name


def rows(path, polygon):
    check(path.is_file(), f"缺少标签 {path}")
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        tag = f"{path} 第 {number} 行"
        check(parts[0] in {"0", "1", "2"}, f"{tag} 类别应为 0、1 或 2，请核对映射")
        valid = (
            (len(parts) >= 7 and len(parts) % 2 == 1) if polygon else len(parts) == 5
        )
        check(
            valid,
            f"{tag} 需要" + ("多边形，不能使用五列检测框" if polygon else "五列检测框"),
        )
        try:
            v = [float(x) for x in parts[1:]]
        except ValueError:
            raise ValueError(f"{tag} 含非数字坐标") from None
        check(all(math.isfinite(x) and 0 <= x <= 1 for x in v), f"{tag} 坐标越界")
        if polygon:
            points = list(zip(v[::2], v[1::2]))
            area2 = sum(
                a * d - b * c for (a, b), (c, d) in zip(points, points[1:] + points[:1])
            )
            check(abs(area2) > 1e-14, f"{tag} 多边形退化")
        else:
            x, y, w, h = v
            check(
                w > 0
                and h > 0
                and min(x - w / 2, y - h / 2, 1 - x - w / 2, 1 - y - h / 2) >= -2e-6,
                f"{tag} 框超出原图或退化",
            )
        yield int(parts[0]), v


def pick(items, n, rng):
    if n >= len(items):
        return items
    pool = list(items)
    rng.shuffle(pool)
    counts = Counter()
    selected = []
    for _ in range(n):
        # 多标签图片只选一次，优先覆盖当前所选图中较少的类别。
        def score(item):
            classes = {c for c, _ in item[1]}
            return sum(1 / (1 + counts[c]) for c in classes)

        best = max(range(len(pool)), key=lambda i: score(pool[i]))
        item = pool.pop(best)
        selected.append(item)
        counts.update({c for c, _ in item[1]})
    return selected


def prepare(args, dst):
    source = args.source.resolve()
    manifest = source / "split_manifest.json"
    splits = json.loads(manifest.read_text(encoding="utf-8-sig"))["splits"]
    amounts = [None] * 3 if args.counts == ["all"] else [int(x) for x in args.counts]
    check(
        len(amounts) == 3 and all(x is None or x >= 0 for x in amounts),
        "--counts 应为三个非负整数或 all",
    )
    check(amounts[0] != 0 and amounts[1] != 0, "至少需要训练集与验证集")
    rng = random.Random(args.seed)
    seen, hashes, entries = set(), {}, []
    (dst / "classes.txt").write_text("\n".join(NAMES) + "\n", encoding="utf-8")
    for split, n in zip(SPLITS, amounts):
        items = []
        for name in sorted(splits[split]):
            name = filename(name)
            stem = Path(name).stem
            check(stem.casefold() not in seen, f"图像编号重复 {stem}")
            seen.add(stem.casefold())
            img = source / "images" / split / name
            boxes = list(rows(source / "labels" / split / (stem + ".txt"), False))
            sha = digest(img)
            check(
                hashes.get(sha, split) == split,
                f"跨子集图片内容完全相同 {name}，请核查切分",
            )
            hashes[sha] = split
            items.append((img, boxes, sha))
        check(items or n == 0, f"{split} 子集为空")
        if n == 0:
            continue
        for folder in ("images", "preview", "polygons"):
            (dst / folder / split).mkdir(parents=True, exist_ok=True)
        selected = pick(items, len(items) if n is None else n, rng)
        counts = Counter()
        for img, boxes, sha in selected:
            with Image.open(img) as src:
                check(
                    src.getexif().get(274, 1) == 1,
                    f"{img} 有 EXIF 旋转，请先统一方向和标签",
                )
                preview = src.convert("RGB")
            w, h = preview.size
            draw = ImageDraw.Draw(preview)
            for c, (x, y, bw, bh) in boxes:
                x0, y0 = max(0, (x - bw / 2) * w), max(0, (y - bh / 2) * h)
                draw.rectangle(
                    (x0, y0, (x + bw / 2) * w, (y + bh / 2) * h),
                    outline=COLORS[c],
                    width=2,
                )
                draw.text(
                    (x0, y0),
                    str(c) + " " + NAMES[c].removeprefix("pavement_"),
                    fill=COLORS[c],
                    stroke_width=1,
                    stroke_fill="black",
                )
            preview.save(dst / "preview" / split / (img.stem + ".jpg"), quality=93)
            shutil.copyfile(img, dst / "images" / split / img.name)
            ids = [c for c, _ in boxes]
            counts.update(ids)
            entries.append(
                {"split": split, "name": img.name, "sha256": sha, "box_ids": ids}
            )
        print(
            f"{split} 选中 {len(selected)}/{len(items)} 张，三类框数 {[counts[i] for i in range(3)]}"
        )
    (dst / "selection.json").write_text(
        json.dumps(
            {
                "source_manifest_sha256": digest(manifest),
                "seed": args.seed,
                "items": entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (dst / "review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["子集", "图像", "线裂框", "网裂框", "坑槽框", "已复核", "备注"]
        )
        for e in entries:
            writer.writerow(
                [
                    e["split"],
                    e["name"],
                    *[e["box_ids"].count(i) for i in range(3)],
                    "",
                    "",
                ]
            )
    print(
        "请在 images 原图上标注，逐一核对 preview 参考框，再将分割 txt 放入 polygons 对应子集。"
    )


def pack(args, dst):
    work = args.work.resolve()
    selection = work / "selection.json"
    entries = json.loads(selection.read_text(encoding="utf-8"))["items"]
    counts = {s: Counter() for s in SPLITS}
    used = set()
    stems = set()
    for e in entries:
        split, name = e["split"], filename(e["name"])
        stem = Path(name).stem
        check(
            split in SPLITS and stem.casefold() not in stems,
            f"子集错误或编号重复 {name}",
        )
        stems.add(stem.casefold())
        img = work / "images" / split / name
        check(digest(img) == e["sha256"], f"原图有变动 {img}")
        labels = work / "polygons" / split / (stem + ".txt")
        with Image.open(img) as im:
            w, h = im.size
        mask = Image.new("L", (w, h), 0)
        lines = []
        for c, v in rows(labels, True):
            points = [
                (min(w - 1, round(x * w)), min(h - 1, round(y * h)))
                for x, y in zip(v[::2], v[1::2])
            ]
            check(len(set(points)) >= 3, f"{labels} 栅格化后顶点不足")
            layer = Image.new("L", (w, h), 0)
            ImageDraw.Draw(layer).polygon(points, fill=255)
            conflicts = mask.point(
                [255 if i not in (0, c + 1) else 0 for i in range(256)]
            )
            check(
                not ImageChops.multiply(conflicts, layer).getbbox(),
                f"{labels} 不同类别在像素上重叠，请复核边界",
            )
            mask.paste(c + 1, (0, 0, w, h), layer)
            counts[split][c] += 1
            lines.append(str(c) + " " + " ".join(map(str, v)) + "\n")
        if not lines:
            print(f"注意 {labels} 显式空标签，按无病害处理，请复核")
        used.add(split)
        for folder in ("images", "masks", "labels"):
            (dst / folder / split).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(img, dst / "images" / split / name)
        (dst / "labels" / split / labels.name).write_text(
            "".join(lines), encoding="utf-8"
        )
        mask.save(dst / "masks" / split / (stem + ".png"))
    check({"train", "val"} <= used, "缺少训练集或验证集")
    for s in SPLITS:
        if s not in used:
            continue
        print(s, "三类实例数", [counts[s][i] for i in range(3)])
        missing = [i for i in range(3) if not counts[s][i]]
        if missing:
            check(s != "train", f"训练集缺类别 {missing}，请补样本")
            print(f"注意 {s} 无类别 {missing} 真值，不能证明这些类别的识别效果")
    yaml = ["path: " + json.dumps(args.out.resolve().as_posix(), ensure_ascii=False)]
    yaml += [f"{s}: images/{s}" for s in SPLITS if s in used]
    yaml += ["nc: 3", "names:"] + [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (dst / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    shutil.copyfile(selection, dst / "selection.json")
    print("训练读取 data.yaml。已保留实例多边形，请勿再次运行 mask2poly.py 覆盖标签。")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", type=Path, default=Path("data/processed"))
    p.add_argument("--counts", nargs="+", default=["24", "6", "0"])
    p.add_argument("--seed", type=int, default=20261206)
    q = sub.add_parser("pack")
    q.add_argument("--out", type=Path, default=Path("data/processed_seg"))
    for a in (p, q):
        a.add_argument("--work", type=Path, default=Path("_tmp/d_review"))
    args = ap.parse_args()
    preparing = args.cmd == "prepare"
    dest = (args.work if preparing else args.out).resolve()
    source = (args.source if preparing else args.work).resolve()
    check(not dest.exists(), f"目录已存在，不覆盖 {dest}。请指定新目录")
    check(not dest.is_relative_to(source), "输出不能位于输入目录内部")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        (prepare if preparing else pack)(args, stage)
        check(not dest.exists(), "输出目录已出现，请指定新目录")
        stage.rename(dest)
    print("完成", dest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"无法完成 {exc}")
