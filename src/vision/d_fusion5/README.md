# D 组五通道路面病害分割

本次在原项目的 SegFormer-B0 上训练了两个五通道网络，并用两个独立训练的四通道网络做消融。两种融合结构属于本项目的实验设计。项目原有模型、人工标签和封存测试集均未修改。

## 验证结果

先打开 `artifacts/d_fusion5_20261217/validation/report.html`。可以切换左右模型，对照原图、边缘、黑帽响应、复核标签和预测。每个指标先汇总 20 张验证图的像素，再计算前景三类的等权平均。表中数值均为百分比。

| 模型 | 最佳轮 | 线裂 IoU | 网裂 IoU | 坑槽 IoU | 三类 mIoU | 末五轮均值 |
|---|---:|---:|---:|---:|---:|---:|
| 原 RGB 基线 | 13 | 24.73 | 49.40 | 41.18 | 38.44 | 34.85 |
| 原三通道暗线增强重训 | 30 | 27.43 | 45.33 | 52.93 | 41.89 | 40.92 |
| RGB + Canny | 26 | 26.57 | 50.18 | 52.48 | 43.08 | 37.79 |
| RGB + 黑帽 | 25 | 27.63 | 50.42 | 58.02 | **45.36** | 42.56 |
| 五通道直接融合 | 26 | 27.36 | 49.92 | 57.37 | **44.88** | 42.74 |
| 五通道门控细化 | 26 | 28.21 | 50.16 | 51.16 | 43.18 | 39.25 |
| 原 RGB + 增强 YOLO | — | 24.75 | 49.40 | 63.36 | 45.83 | — |
| 五通道直接融合 + 增强 YOLO | — | 27.36 | 49.92 | 63.36 | 46.88 | — |
| 五通道门控细化 + 增强 YOLO | — | 28.22 | 50.16 | 63.36 | **47.24** | — |

同批验证图上，五通道直接融合比 RGB 基线高 6.45 个百分点，比上一轮三通道暗线增强重训高 2.99 个百分点。仅加入黑帽的四通道最佳成绩还高出 0.48 个百分点。建议保留这个对照组。门控结构对两种裂缝更有利，单独使用时坑槽弱于直接融合。在双模型实验中，YOLO 独立提供坑槽，覆盖与裂缝相交的区域。门控版组合比上一轮增强 YOLO 组合高 1.41 个百分点。逐次剔除任意一张验证图后重新计算，这个差值为 0.18 至 2.28 个百分点。逐张剔除反映样本敏感性，不能代替独立测试。

**误差边界**　验证集有 15 张线裂、6 张网裂和 4 张坑槽阳性图，验证集参与选轮。各组仅一个随机种子。000260 的井盖和 000333 的平整补面在五通道直接融合中仍各有 758、698 个坑槽误报像素。增强 YOLO 分支消除了这两处误报，但完全漏掉了 001428 的坑槽。排水区域没有独立的专项验证集。99 张测试图继续封存。

## 算法

1. 从 512 × 512 彩色图生成灰度图，经过 5 × 5 高斯平滑，标准差 1。第 4 通道用 Canny，阈值 40 和 100，使用 L2 梯度。第 5 通道为 11 × 11 椭圆结构元素做形态学闭运算后减去平滑灰度图，突出细暗纹。
2. 按 R、G、B、边缘、黑帽的顺序拼接。RGB 用 ImageNet 均值与标准差，两个辅助通道分别用训练集统计量标准化，限制在正负 4 个标准差内。图像、特征和标签一起翻转、旋转，亮度对比度扰动只施加于 RGB。没有使用标签生成输入通道。
3. **直接融合**　将首层投影扩展为 32 × 5 × 7 × 7。保留 NVIDIA ADE20K 预训练的三组 RGB 核与偏置，新增两组核从零初始化，训练时全部更新。四级编码特征交给 SegFormer 解码头，双线性上采样后对背景、线裂、网裂、坑槽四类做像素分类。
4. **门控细化**　在上述结构上并联全分辨率分支。用 3 × 3 卷积和深度卷积得到 12 通道局部特征 D。令 Z 为主干上采样后的四类 logits，将 D 与 softmax(Z) 拼接，经 1 × 1 卷积和 sigmoid 得到四类门值 G。最终 logits 为 Z + G ⊙ Conv1×1(D)。残差输出层从零初始化。
5. 单模型使用逐像素 argmax。可选双模型从原始 RGB 再生成一张暗线增强图给 YOLOv8n-seg。其置信度阈值为 0.25，NMS IoU 为 0.5。只保留 YOLO 坑槽以及语义网络的两类裂缝。输出保留全部预测像素，8 邻域连通区域用于兼容项目接口。若某帧超过 100 个区域，为满足两位编号约束，保留前 97 个最大区域，其余按类别合并。区域分数为相应分支的平均像素置信度。

## 对照与复核

使用 `data/processed_seg_human_20261217/detail` 中的 115 张训练图及 20 张验证图。各组均校验图像及掩膜摘要。训练使用 AdamW、编码器学习率 6e-5、解码器与门控分支学习率 6e-4、权重衰减 0.01、预热 2 轮及余弦衰减、batch 4、40 轮、seed 20261217。损失为类别权重 [1,8,4,6] 的交叉熵加三类前景 soft Dice。使用相同验证集 mIoU 选择最佳轮。

每次训练在 runs/d_fusion5_20261217 下保存 best.pt、last.pt、训练历史、首批各通道梯度、配置和数据清单。权重内含网络类型、通道顺序、归一化统计量和类别顺序。两个五通道模型在第一步都测得五个非零梯度。固定直接融合权重后，单独将边缘通道换为训练均值，mIoU 为 44.60%，单独屏蔽黑帽后为 43.10%，同时屏蔽后为 43.23%。这些数值衡量当前权重对输入的依赖，不等同于重新训练四通道网络。

复评重新加载四组最佳权重，检查重算混淆矩阵。六组导出结果均通过二值掩膜逐像素回读和项目 eval_iou.py 复算。validation 下有 metrics.json、summary.csv、per_image.csv、ablation.json、checks.json 和分模型的 val_batch。报告和输入通道预览均可离线打开。

## 运行

使用本机 yolo 环境，在 RobotCV_RFSafety 仓库根目录运行。复用 src/vision/d_repro 中的公共代码与 hf_config.json。使用仓库根目录的 requirements.txt 安装依赖。训练初始权重沿用 NVIDIA SegFormer-B0 ADE20K，推理直接加载本次训练出的 best.pt。脚本要求输入目录的 frames 下放置 512 × 512 的数字编号图。每个模型使用新批次目录。

```powershell
python src/vision/d_fusion5/infer.py --batch BATCH_A --weights runs/d_fusion5_20261217/five/best.pt
python src/vision/d_fusion5/infer.py --batch BATCH_B --weights runs/d_fusion5_20261217/gated/best.pt --pothole-yolo runs/d_seg_20261217/clean/weights/best.pt
```

训练复跑使用新的权重和评估目录，避免覆盖原实验。可选模式还有 rgb、edge 和 blackhat。复评命令默认读取四组模型。省略 --previous 时会跳过上一轮的增强输入与 YOLO 组合对照。

```powershell
$env:RF5_RUNS = 'runs/d_fusion5_repeat'
python src/vision/d_fusion5/train.py five
python src/vision/d_fusion5/train.py gated
python src/vision/d_fusion5/train.py edge
python src/vision/d_fusion5/train.py blackhat
python src/vision/d_fusion5/evaluate.py --out artifacts/d_fusion5_repeat --previous artifacts/d_fusion5_20261217/previous
python src/vision/d_fusion5/report.py --out artifacts/d_fusion5_repeat
```

参考 [SegFormer 论文](https://arxiv.org/abs/2105.15203)、[NVIDIA B0 权重](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512)、[OpenCV Canny](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html) 和 [形态学运算](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)。上游权重的使用与分发遵循原许可。
