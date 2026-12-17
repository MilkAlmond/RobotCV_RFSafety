# D 组 · 五通道 Transformer + CNN 细裂缝实验

[查看分析报告](../../../docs/report/d_vision_results.md)　·　[交付包与校验值](../../../ARTIFACTS.md)

本模块复用 d_repro 和 d_fusion5。先在仓库根目录安装 requirements.txt。训练需要 ADE 初始化权重和含 manifest.json 的复核数据。完整复现本轮结果还需要原门控训练目录、几组归档验证预测和增强 YOLO 权重。单独推理无需训练集及 ADE 权重。

## 推理

从仓库根目录运行。准备含 frames 的新批次，帧名用不重复的数字，批次有 frames_meta.csv 时保留原文件。已有 pred、quant、risk 或掩膜的批次会被拒绝。默认单次推理。添加 --mirror 会对原图、水平、垂直、双翻四次预测做逆变换并平均概率。可选 --yolo 指向独立训练的坑槽模型，运行一次并替换语义模型的坑槽预测。

```powershell
$env:PYTHONUTF8 = '1'
$py = 'python'
& $py -B src/vision/d_thin/predict.py --batch data/sim/new_batch --weights runs/d_thin_20261217/thin_115_s20261217/best.pt
& $py -B src/vision/d_thin/predict.py --batch data/sim/another_batch --weights runs/d_thin_20261217/thin_115_s20261218/last.pt --mirror --yolo runs/d_seg_20261217/clean/weights/best.pt
```

输出 pred.json、逐实例 masks、语义 labels、推理参数 inference.json 及线裂诊断 width_px.json。输入采用等比缩放和复制边界填充。标签与选定类别的概率同步按最近邻还原到原图，恢复坐标后再拆连通域。非 512 图已检查形状和坐标回映，精度需要新图真值。极端宽高比或高分辨率下缩可能丢掉细裂，诊断宽度处于原图网格。

像素诊断独立可用。未校准物理尺寸，保持 physical_valid=false。此文件不覆盖 quant.json，不是风险判级输入。

```powershell
& $py -B src/vision/d_thin/geometry.py --batch data/sim/other_batch --out artifacts/d_thin_20261217/extra_width_px.json
```

## 可移植复评

完成根目录安装，解压本地权重包和复核数据包到新检出的仓库根目录后运行下列命令。选择 A 表示最佳轮单模型，A-combo 和 B-combo 均使用四向翻转与独立坑槽权重。工具先校验权重和验证标签，再创建新批次。自动生成的帧号是本次复评顺序，原图文件名在 frame_map.json 中。

```powershell
python tools/vision_release.py evaluate --profile A --out artifacts/vision_eval_a
python tools/vision_release.py evaluate --profile B-combo --out artifacts/vision_eval_b
```

## 复核与复现

以下为研究记录。只做上述验证无需旧实验输出。重新训练请在未解压权重的干净目录内解压复核包，并运行 `python src/vision/d_repro/fetch.py ade.safetensors` 准备初始化权重。下列 measure、candidates、verify、report 脚本还使用既有的训练池、复核历史或其他实验目录，数据不在公开源码内。

当前模型目录已存在，训练器会保护已有结果。以下训练命令用于空的实验目录复现。其余脚本在实验产物目录更新派生报表。种子 A 的原门控对照来自 runs/d_fusion5_20261217/gated。两档小样本只训练了种子 A。

```powershell
& $py -B src/vision/d_thin/experiment.py --jobs thin:115:20261217 thin:58:20261217 thin:29:20261217 control:115:20261218 thin:115:20261218 --epochs 40
& $py -B src/vision/d_thin/benchmark_geometry.py
& $py -B src/vision/d_thin/measure.py
& $py -B src/vision/d_thin/candidates.py
& $py -B src/vision/d_thin/verify.py
& $py -B src/vision/d_thin/report.py
& $py -B -m unittest discover -s tests -v
```

- experiment.py 保存训练子集图片和标签哈希、配置、梯度、逐轮指标、最佳轮和末轮权重。预训练初始化始终来自原 ADE 权重。control 复用原门控网络，thin 添加多尺度分支及加权局部损失。
- measure.py 从原版归档读取既有 YOLO 坑槽结果进行逐像素比较，复载全部完整数据规模的门控模型。verify.py 对两组代表配置运行真实双模型推理、重新计算 IoU、检查掩膜回读和 L3 编号，另测混合尺寸和推理耗时。
- geometry.py 使用 Guo–Hall 细化、局部主方向和双向截面。benchmark_geometry.py 使用合成直条和圆弧，调用原版量化函数做对照。
- candidates.py 在原始 train 子集中排除上一轮审过的图片，从其余图像中挑选复核对象，输出待复核清单。不会自动写入标签。
- report.py 读取离线结果生成浏览器对照页。页面引用本地原图，移动时应保持仓库目录结构。
