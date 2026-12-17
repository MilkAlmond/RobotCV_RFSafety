# D 组路面病害分割复现

2026-12-17　|　RobotCV_RFSafety　|　仅在本项目数据上复现与迁移

## 结果

在 artifacts/d_repro_20261217/validation 下打开 report.html。选择模型或点击表格行可以浏览全部验证图。summary.csv、per_image.csv、metrics.json 分别保存汇总、逐图分类像素计数和混淆矩阵。所有指标以 20 张验证图汇总，背景不参与三类平均。CT 二分类只计算线裂，日志中的 miou 对它等于单类 IoU。

| 模型 | 选中轮次 | 线裂 IoU | 网裂 IoU | 坑槽 IoU | 三类 mIoU |
|---|---:|---:|---:|---:|---:|
| 原 YOLOv8n-seg clean | — | 23.83% | 23.10% | 57.38% | 34.77% |
| 原 YOLOv8n-seg flip | — | 22.76% | 26.21% | 57.60% | 35.52% |
| SegFormer-B0 普通交叉熵 | 25 / 40 | 5.20% | 47.60% | 53.58% | 35.46% |
| SegFormer-B0 加权交叉熵加 Dice | 13 / 40 | 24.73% | 49.40% | 41.18% | 38.44% |
| CT-CrackSeg | 16 / 20 | 25.14% | — | — | — |
| CT 线裂 + SegFormer 网裂与坑槽 | — | 26.10% | 49.40% | 41.18% | 38.89% |
| SegFormer 两类裂缝 + YOLO clean 坑槽 | — | 24.75% | 49.40% | 57.38% | 43.84% |

两种组合为本地工程实验。dual 保留 SegFormer 的网裂和坑槽，其他像素交给 CT 二分类。hybrid 先保留 SegFormer 硬分类中的两类裂缝，再由 YOLO clean 的坑槽掩膜覆盖，背景不填补。组合时不使用 GT。项目保留所有原模型，未自动切换默认模型。

建议在单模型场景先用加权 SegFormer，在接受双模型开销的场景试用 hybrid。验证图 China_Drone_000260 左上角井盖与 000333 左侧补面在加权 SegFormer 中分别产生 3752、1548 个坑槽误报像素，hybrid 两处均为零。001428 上加权 SegFormer 的坑槽 IoU 为 88.88%，hybrid 完全漏检。000823 的深色物体仍会被两者误报。前一轮剔除的 5 个非坑槽轮廓均在训练集，包含排水带。没有独立排水带专项测试，不能据此判定此类误报已解决。

## 复现边界

- 使用 data/processed_seg_human_20261217/detail 的 115 张训练图和 20 张验证图。每张 512 × 512，单通道标签为 0 背景、1 线裂、2 网裂、3 坑槽。按文件名匹配图像和掩膜，检查 selection.json 的图像 SHA-256 和跨集合重复。两版 YOLO 的 20 张验证原图与标签均经核对。测试集 99 张保持封存。
- 线裂、网裂、坑槽分别出现在 15、6、4 张验证图中。仅用一个随机种子，验证集参与选轮和方案选择，尤其是坑槽结果容易受单张图影响。这里没有重跑原论文的公开数据集基准，也没有把连通域当成真实实例测 mAP。
- [CT-CrackSeg 论文](https://arxiv.org/abs/2302.11728) 和 [作者代码](https://github.com/HqiTao/CT-crackseg/tree/cae03437fb8a44157c1f2a4543e95522e0fd2a08) 采用 TransMUNet。保留该提交的模型、DiceBCELoss 和 MIT 许可，使用作者 [Crack500 权重](https://drive.google.com/drive/folders/1QACf6O9TmtEVfqQeNldZJoG5UTAg27uQ)。对下载文件做尺寸、压缩包 CRC、独立下载 SHA-256 一致性和状态字典严格加载检查。初始线裂 IoU 为 1.43%。保留作者归一化、5 × 5 菱形外边界、0.8 主分支和 0.2 边界分支、Adam 1e-4、batch 2 及验证损失调度。仅线裂为正类。对有线裂的训练图以 70% 概率围绕线裂像素裁剪，其余随机裁剪。按 256 × 256 原分辨率训练，验证时四块无重叠拼回，可能有拼缝。阈值固定为 0.5。按线裂 IoU 选本地最佳轮次。
- [SegFormer 论文](https://arxiv.org/abs/2105.15203) 和 [NVIDIA 模型卡](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) 对应 Transformers 4.48.3 实现。完整加载 ADE20K B0 编码器和解码器后重置四通道分类层。RGB ImageNet 归一化，512 全图输入，水平翻转、90 度旋转和亮度对比度扰动，双线性插值后按最大概率分类。两组均为 AdamW、编码器 6e-5 和解码器 6e-4、预热 2 轮和余弦衰减、batch 4，按三类 mIoU 选轮。自定义损失用权重 [1,8,4,6] 的交叉熵加三类前景 soft Dice 损失，普通交叉熵为对照。两组共同改变了类别权重和 Dice 项，无法单独归因于 Dice。NVIDIA 权重适用上游研究用途许可，公开分发或商用前须自行核对许可。
- 复查每个 best.pt 后重算的像素混淆矩阵与最佳训练轮完全一致。使用 8 邻域连通域导出项目格式，保留全部像素，conf 为区域内平均分数。语义分割没有 NMS，thresholds 里不适用的值记为 0。每个预测批次附 frames、gt、masks、pred.json 和 frame_map.json。导出的二值掩膜重新合成后与预测标签图逐像素一致，并用项目的 src/vision/eval_iou.py 独立复算。

## 在仓库根目录运行

使用 yolo 环境。实测 Python 3.11.15、PyTorch 2.13.0+cu126、torchvision 0.28.0、NumPy 2.4.6、OpenCV 5.0.0、Pillow 12.3.0、RTX 4060 Laptop 8 GB。训练 seed 为 20261217，GPU 数值可能因硬件或库版本不同略有差别。预训练文件使用 _tmp/d_repro_20261217 缓存。以下命令用于复现实验，日常推理可直接使用[交付入口](../../../README.md)。

```powershell
python -m pip install -r requirements.txt
python src/vision/d_repro/fetch.py
```

初始权重的 SHA-256 在 fetch.py 中固定。最终权重在 runs/d_repro_20261217 下。预测只需要最终权重和代码。将 512 × 512 的数字编号图放在新批次 frames 子目录，使用未写入过预测的批次。模型可选 segformer、segformer_ce、ct、dual 和 hybrid。hybrid 需要另一个含相同编号、相同原图的 YOLO 批次。下面两个示例使用各自的空白输出批次。

```powershell
python src/vision/d_repro/predict.py --mode segformer --batch BATCH_A
python src/vision/d_repro/predict.py --mode hybrid --batch BATCH_B --yolo-batch YOLO_BATCH
```

复跑三次训练时指定新的 RF_RUNS 目录。复评需要保留 artifacts/d_seg_20261217 下已有 clean 和 flip 的验证输出。只想重算已有最佳模型时，在未设置 RF_RUNS 的终端运行最后两行，指定新的输出路径。运行脚本会拒绝覆盖已有训练及评估目录。

```powershell
$env:RF_RUNS = 'runs/d_repro_repeat'
python src/vision/d_repro/train_segformer.py --name segformer_ce --ce-only
python src/vision/d_repro/train_segformer.py
python src/vision/d_repro/train_ct.py
python src/vision/d_repro/evaluate.py --out artifacts/d_repro_repeat
python src/vision/d_repro/report.py --out artifacts/d_repro_repeat
```

本分支仅保留 CT-crackseg-main 的模型、损失函数与 [MIT 许可](CT-crackseg-main/LICENSE)。保留上游文件头，清理行末空白。运行训练使用本组的 train_ct.py。
