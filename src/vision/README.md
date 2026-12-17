# src/vision

最新入口为 [D 组混合分割](d_thin/README.md) 和[实验结果](../../docs/report/d_vision_results.md)。
2026-12-17 已完成三类路面分割的 115 张训练与 20 张验证，独立分割测试尚未完成。下文保留 YOLO 与 mock 的接口说明。
`check_seg_dataset.py` 现在严格要求 YOLO 分割标签与 class_id+1 标签图配对；
`eval_iou.py` 要求预测/GT 帧完整对应，不再静默跳过缺失帧或缩放错误掩膜。
训练默认关闭 mosaic，新运行自动使用独立目录；冒烟请用 `--exp-log` 指定独立日志。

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
| `train_seg.py` | 训练入口；`--make-smoke-data` 造合成数据验环境；跑完自动追加 `exp_log.csv` |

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
# 0) 先验环境：造 24 张合成数据（三类各 24 个实例），不需要下载任何数据集
python src/vision/train_seg.py --make-smoke-data /kaggle/working/smoke --n 24
python tools/check_seg_dataset.py --root /kaggle/working/smoke --nc 3 --min-per-class 1

# 冒烟训练：2 轮，只看 loss 与权重是否生成
python src/vision/train_seg.py --data /kaggle/working/smoke/data.yaml \
    --model yolov8n-seg.pt --epochs 2 --imgsz 640 --batch 4 --name smoke --device 0

# 一级：实例分割 / 定位
python src/vision/train_seg.py --data configs/seg3.yaml \
    --model yolov8s-seg.pt --epochs 150 --imgsz 1024 --batch 8 --name seg3_yolov8s

# 断点续训（Kaggle 配额中断后用）
python src/vision/train_seg.py --resume runs/seg3_yolov8s/weights/last.pt
```

改配置前先看 `configs/seg3.yaml` 的注释。裂缝任务建议 `mosaic=0`，
默认的 mosaic 会把裂缝切断。

训练结束会自动往 `artifacts/exp_log.csv` 追加一行：mAP 记 **mask mAP50-95**，
mIoU 那列留空——它由 `eval_iou.py` 单独算，两者定义不同，不能互相替代。

## 交付判据

1. `tools/check_seg_dataset.py` 对数据 PASS；
2. `run_vision.py --mock` 后 `validate_contract.py` 53/53；
3. `eval_iou.py` 能出逐类 IoU/Dice 表，数字写进 `artifacts/exp_log.csv`。

## 两个环境相关的坑

1. **新克隆后 `data/sim/20261202_demo/frames/` 是空的**（`.gitignore` 忽略了 `data/sim/*/frames/`），
   先跑 `python tools/make_demo.py` 补回来；否则 `run_vision.py` 找不到原图。
2. **不要直接对共享批次跑 `--mock`**，它会重写该批次的 `pred.json` 与 `masks/`，
   把 demo 夹具改成 `"weights": "mock"`。要跑就复制一份。
