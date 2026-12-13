# src/vision

- 主责：D
- 输入：批次目录的 `frames/*.jpg` + `frames_meta.csv`；或 `data/processed_seg/` 的训练集
- 输出：`pred.json` + `masks/*.png`（契约第五节）、逐类 IoU/Dice 表
- 契约：`CONTRACT.md` 第五节、`contracts/pred.schema.json`

## 两套"掩膜"，别混

| 用途 | 形态 | 命名 | 像素值 |
| --- | --- | --- | --- |
| 训练 / 评估 GT | 每帧**一张标签图** | `masks/<split>/<frame_id>.png` | `class_id + 1`，0 = 背景 |
| 推理输出 | 每实例**一张掩膜** | `masks/<frame_id>_<两位序号>.png` | 255 前景 / 0 背景 |

第一套给 `mask2poly.py` 与 `eval_iou.py` 用；第二套是契约要求的预测形态。
把训练 GT 存成 0/255 二值图，三类病害就分不开了——这是最容易踩的坑。

## 文件

| 文件 | 作用 |
| --- | --- |
| `mask2poly.py` | 标签图 → YOLO-seg 多边形标签（含连通域拆分与退化检查） |
| `run_vision.py` | 批次 → `pred.json` + `masks/`；`--mock` 模式不需要权重即可自测契约 |
| `eval_iou.py` | 混淆矩阵算逐类 IoU / Dice（不是 ultralytics 的 seg mAP） |

## 用法

```bash
# 1) 标签图转多边形（E 交数据后第一步）
python src/vision/mask2poly.py --root data/processed_seg

# 2) 契约自测：不加载模型，几秒跑完，应该 53/53
#    注意：mock 会覆盖批次里的 pred.json 与 masks/，所以先复制一份再跑，
#    别把共享的 demo 夹具改脏了
cp -r data/sim/20261202_demo data/sim/20261202_mock
python src/vision/run_vision.py --batch data/sim/20261202_mock --mock
python tools/validate_contract.py --batch data/sim/20261202_mock

# 3) 真推理
python src/vision/run_vision.py --batch data/sim/<批次> \
    --weights artifacts/seg_yolov8s_YYYYMMDD.pt --imgsz 1024 --conf 0.25

# 4) 逐类指标
python src/vision/eval_iou.py --batch data/sim/<批次> \
    --gt data/processed_seg/masks/test --classes 0,1,2 --out artifacts/iou_table.md
```

## 训练

```bash
# 一级：实例分割 / 定位
yolo segment train model=yolov8s-seg.pt data=configs/seg3.yaml \
  imgsz=1024 epochs=150 batch=8 patience=30 project=runs name=seg3_yolov8s

# 断点续训（Kaggle 配额中断后用）
yolo segment train model=runs/seg3_yolov8s/weights/last.pt resume=True
```

改配置前先看 `configs/seg3.yaml` 的注释。裂缝任务建议 `mosaic=0`，
默认的 mosaic 会把裂缝切断。

## 交付判据

1. `tools/check_seg_dataset.py` 对数据 PASS；
2. `run_vision.py --mock` 后 `validate_contract.py` 53/53；
3. `eval_iou.py` 能出逐类 IoU/Dice 表，数字写进 `artifacts/exp_log.csv`。

## 两个环境相关的坑

1. **新克隆后 `data/sim/20261202_demo/frames/` 是空的**（`.gitignore` 忽略了 `data/sim/*/frames/`），
   先跑 `python tools/make_demo.py` 补回来；否则 `run_vision.py` 找不到原图。
2. **不要直接对共享批次跑 `--mock`**，它会重写该批次的 `pred.json` 与 `masks/`，
   把 demo 夹具改成 `"weights": "mock"`。要跑就复制一份。
