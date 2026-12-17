"""Regression tests for training-data and evaluation acceptance gates."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = load("gate", "tools/check_seg_dataset.py")
train = load("train", "src/vision/train_seg.py")


class DataGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for index, split in enumerate(("train", "val", "test")):
            for kind in ("images", "masks", "labels"):
                (self.root / kind / split).mkdir(parents=True)
            Image.new("RGB", (32, 32), (index*30, 100, 50)).save(self.root / "images" / split / f"{split}.png")
            mask = Image.new("L", (32, 32))
            draw = ImageDraw.Draw(mask)
            for c in range(3):
                draw.rectangle((2+c*8, 2, 6+c*8, 6), fill=c+1)
            mask.save(self.root / "masks" / split / f"{split}.png")
            (self.root / "labels" / split / f"{split}.txt").write_text(
                "\n".join(f"{c} {0.1+c*0.25} 0.1 {0.2+c*0.25} 0.1 {0.2+c*0.25} 0.2" for c in range(3)), encoding="utf-8")

    def check(self):
        proc = subprocess.run([sys.executable, str(REPO / "tools/check_seg_dataset.py"), "--root", str(self.root), "--nc", "3", "--min-per-class", "1", "--require-test"], capture_output=True, text=True, encoding="utf-8")
        return proc.returncode, proc.stdout + proc.stderr

    def test_valid_three_class_dataset(self):
        code, output = self.check()
        self.assertEqual(code, 0, output)

    def test_reject_missing_class_even_if_present_in_validation(self):
        label = self.root / "labels/train/train.txt"
        label.write_text("0 .1 .1 .2 .1 .2 .2\n", encoding="utf-8")
        Image.new("L", (32, 32), 0).save(self.root / "masks/train/train.png")
        code, output = self.check()
        self.assertEqual(code, 1, output)
        self.assertIn("S5 train", output)

    def test_reject_missing_label(self):
        (self.root / "labels/val/val.txt").unlink()
        self.assertEqual(self.check()[0], 1)

    def test_reject_binary_training_mask(self):
        Image.new("L", (32, 32), 255).save(self.root / "masks/train/train.png")
        self.assertEqual(self.check()[0], 1)

    def test_reject_renamed_cross_split_duplicate(self):
        (self.root / "images/val/val.png").write_bytes((self.root / "images/train/train.png").read_bytes())
        code, output = self.check()
        self.assertEqual(code, 1, output)
        self.assertIn("S6", output)

    def test_reject_empty_required_split(self):
        for kind in ("images", "masks", "labels"):
            for path in (self.root / kind / "test").iterdir():
                path.unlink()
        self.assertEqual(self.check()[0], 1)

    def test_reject_invalid_polygon_rows(self):
        for row in ("0 .5 .5 .2 .2", "0.5 .1 .1 .2 .1 .2 .2", "0 nan .1 .2 .1 .2 .2", "0 2 .1 .2 .1 .2 .2", "0 .1 .1 .2 .2 .3 .3", "0 .1 .1 .2 .1 .2 .2 .5"):
            with self.subTest(row=row):
                label = self.root / "labels/train/train.txt"
                label.write_text(row, encoding="utf-8")
                with self.assertRaises(ValueError):
                    gate.read_polygons(label, 3)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "gt").mkdir()
        Image.new("L", (8, 8), 1).save(self.root / "gt/000001.png")
        Image.new("L", (8, 8), 255).save(self.root / "mask.png")
        self.frames = [{"frame_id": "000001", "predictions": [{"class_id": 0, "conf": .9, "mask_path": "mask.png"}]}]

    def evaluate(self):
        (self.root / "pred.json").write_text(json.dumps({"frames": self.frames}), encoding="utf-8")
        p = subprocess.run([sys.executable, str(REPO / "src/vision/eval_iou.py"), "--batch", str(self.root), "--gt", str(self.root / "gt"), "--classes", "0"], capture_output=True, text=True, encoding="utf-8")
        return p.returncode, p.stdout+p.stderr

    def test_known_perfect_prediction(self):
        code, output = self.evaluate()
        self.assertEqual(code, 0, output)
        self.assertIn("1.0000", output)

    def test_explicit_empty_prediction_counts_as_miss(self):
        self.frames[0]["predictions"] = []
        code, output = self.evaluate()
        self.assertEqual(code, 0, output)
        self.assertIn("0.0000", output)

    def test_reject_omitted_frame(self):
        Image.new("L", (8, 8), 1).save(self.root / "gt/000002.png")
        self.assertEqual(self.evaluate()[0], 1)

    def test_reject_missing_mask(self):
        (self.root / "mask.png").unlink()
        self.assertEqual(self.evaluate()[0], 1)

    def test_reject_resized_mask(self):
        Image.new("L", (4, 4), 255).save(self.root / "mask.png")
        self.assertEqual(self.evaluate()[0], 1)

    def test_reject_binary_ground_truth(self):
        Image.new("L", (8, 8), 255).save(self.root / "gt/000001.png")
        self.assertEqual(self.evaluate()[0], 1)


class TrainingTests(unittest.TestCase):
    def test_box_metric_never_written_as_mask_metric(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "weights").mkdir()
            (path / "weights/best.pt").write_bytes(b"test placeholder")
            calls = []
            class FakeModel:
                task = "segment"
                trainer = types.SimpleNamespace(save_dir=path)
                def __init__(self, name):
                    pass
                def train(self, **kwargs):
                    calls.append(kwargs)
                    return types.SimpleNamespace(results_dict={"metrics/mAP50-95(B)": .9})
            args = types.SimpleNamespace(resume=None, data="data.yaml", model="yolov8n-seg.yaml", epochs=2, imgsz=320, batch=4, device="cpu", project=tmp, name="smoke", patience=3, workers=0, mosaic=0, amp=False, plots=False, no_log=False, exp_log=str(path / "log.csv"), executor="D")
            with patch.dict(sys.modules, {"ultralytics": types.SimpleNamespace(YOLO=FakeModel)}):
                self.assertEqual(train.train(args), 0)
            with (path / "log.csv").open(encoding="utf-8", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["mAP"], "")
            self.assertEqual(calls[0]["mosaic"], 0)
            self.assertFalse(calls[0]["exist_ok"])

    def test_nonfinite_metric_is_not_a_result(self):
        result = types.SimpleNamespace(results_dict={"metrics/mAP50-95(M)": float("nan")})
        self.assertIsNone(train.pick_metric(result, ["metrics/mAP50-95(M)"])[0])


if __name__ == "__main__":
    unittest.main()
