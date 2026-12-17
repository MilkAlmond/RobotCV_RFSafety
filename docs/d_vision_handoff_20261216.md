# D 视觉模块续接记录（2026-12-16）

> 历史记录，下面的待标注状态仅对应 12 月 16 日。当日后的成果见 [12 月 17 日实验报告](report/d_vision_results.md)。

## 当日结论

下一步是完成现有 30 张图的人工分割复核，再做小样本训练。当前真实分割数据尚不具备开训条件。已完成代码检查、训练门禁修复、GPU 冒烟训练与推理验证。此次没有产生可用于实际道路性能报告的模型或指标。

检查范围包括本地可见的全部项目源码、模块说明、接口契约、配置、已有 D_review 工具与复核记录；对数据做全量文件、解码、映射和划分核对。这不等于逐张完成了人工病害判读。

已联网读取全部三个远端分支，核对时间为本轮执行时：`dev/d-vision=d602b35` 与桌面一致，默认 `dev/e-data=3b84443`；另外存在桌面未跟踪的 `dev/b-civil=2e4ddfd`，新增 7 项判据/标定成果。已阅读该分支的 CSV、报告、量化 JSON、工作簿单元格/公式和图表，未合并其他成员分支。

## 已有成果核对

| 项目 | 核对结果 |
| --- | --- |
| 本地分支 | dev/d-vision，起点 d602b35 |
| 原始数据 | 1000 张 RDD2022 检测图 |
| 清洗后数据 | 983 张；train 786 / val 98 / test 99 |
| 检测实例 | 线裂 1153 / 网裂 118 / 坑槽 316 |
| 全量技术核对 | 983 张均能解码、与 raw 字节一致；映射标签与现有规则重算一致；固定种子切分重算一致 |
| 数据泄漏检查 | 983 个不同的图像 SHA-256；未发现跨子集字节完全重复；此检查不能排除相邻视角或重叠路段 |
| 复核包 | train 24 / val 6；83 个检测参考框；30 张原图摘要及归属均匹配 |
| 已确认分割 | 未找到 review.json；polygons 中 0 个标签；用户确认尚未完成人工标注 |
| 环境 | Python 3.11.15 / PyTorch 2.13.0+cu126 / Ultralytics 8.4.126 / OpenCV 5.0.0；RTX 4060 Laptop，8 GB |

`artifacts/exp_log.csv` 原有两行“基线”随初始化提交 24e13af 一起导入。本地没有与之对应的权重、训练日志或数据版本证据。因此其中 0.612、0.548、0.703 不能作为本次实测结果引用。保留原记录，未覆盖或伪造新的正式实验。

## 本次改动

- `tools/check_seg_dataset.py`：拒绝检测框冒充多边形、0/255 训练图、缺标签、空的必需子集、非有限数或越界坐标、退化多边形、孤立标签、类别不一致、跨子集同名或字节重复图；逐类最低数量按训练集检查，缺失类别不再漏检。验证集缺类会单独提示。
- `src/vision/train_seg.py`：默认 mosaic=0；仅记录 mask mAP，不再回退到 box mAP；拒绝检测模型；新实验不覆盖同名目录；支持独立输出、独立日志和关闭 AMP/绘图；合成数据使用绝对路径且拒绝覆盖非空目录。
- `src/vision/eval_iou.py`：预测与 GT 必须逐帧完整对应；拒绝丢失掩膜、错误尺寸及非法标签图；重叠实例按置信度处理。无检出帧应显式使用空 predictions，不能省略该帧。
- `.gitignore`：补充 processed_seg 数据目录与人工复核进度文件，避免误提交。
- `tests/test_vision_readiness.py`：新增 15 项回归测试，覆盖上述主要失败情形及已知正确的指标计算。

未修改冻结接口、类别编号、真实数据划分、原图和人工标注状态。A/B/C/E 的模块没有代为签字或宣称验收。

## 验证证据

| 验证 | 结果 |
| --- | --- |
| 回归测试 | 15 项通过 |
| 独立 demo + mock | 3 帧 / 4 实例；原契约检查 53/53 通过 |
| 合成数据门禁 | 24 张，19/2/3 划分，三类通过 |
| GPU 训练 | yolov8n-seg.yaml 随机初始化，2 epochs，320px，batch 4，workers 0，mosaic 0，AMP 关闭；生成 best.pt、last.pt 和 results.csv |
| 真模型推理 | 对两张合成验证图，conf=0.001，产生 40 个实例；字段、实例 ID、图像尺寸、0/255 掩膜、bbox、置信度检查通过 |
| IoU/Dice 脚本 | 两帧全部参与；输出三类表 |

合成数据的图像是噪声背景，标签是独立生成的形状，只验证流程。冒烟 mask mAP 为 0，低阈值推理的 mIoU 约 0.0012；这些数字没有道路识别能力含义。日志独立保存，不写入正式 exp_log。`53/53` 是现有自测脚本覆盖的检查，不代表完成实际工程安全验收。

## 按此继续

在 Anaconda Prompt 中进入桌面仓库，使用 `conda activate yolo`。先打开 `D_review/review.html`，建议先练习第 20、14、17、22、5 张训练图；第 29 张是验证图，应独立手绘。最终逐张检查整图，存疑图保留“存疑”，不能当作无病害。

标注前和 E 统一网裂是“裂纹本体”还是“受影响区域外缘”，以及修补/灌缝、跨类接触和实例拆分规则；这会直接改变面积定义。保留双人独立复核记录，不虚填一致率或签名。此前候选轮廓仍只是草稿，不可直接当人工真值。

保存进度到 `D_review/review.json`。完成一批后按顺序运行，每步成功才执行下一步（输出目录已存在时换新名称）：

```bat
python D_review/export_review.py D_review/review.json --out _tmp/d_checked_20261216
python prepare_vision_data.py pack --work _tmp/d_checked_20261216 --out data/processed_seg_pilot_20261216
python tools/check_seg_dataset.py --root data/processed_seg_pilot_20261216 --nc 3 --min-per-class 1 --out artifacts/d_pilot_data_check.md
```

`min-per-class 1` 仅为小样本流程试验最低门槛，不能视为样本充足。训练集必须包含三类；验证集若缺类，补齐前不报告对应类别性能。优先使用打包脚本生成的绝对路径 `data.yaml`，换机器需更新其中的 path。已经保留实例多边形，不再执行 mask2poly 覆盖标签。

门禁通过后运行短训练，先看数据加载、损失、预测图和错误案例，再决定是否扩大数据与训练轮数：

```bat
python src/vision/train_seg.py --data data/processed_seg_pilot_20261216/data.yaml --model yolov8n-seg.pt --epochs 20 --imgsz 512 --batch 4 --device 0 --workers 0 --mosaic 0 --name d_pilot_20261216 --exp-log artifacts/d_pilot_exp_log.csv
```

首次使用预训练权重需要联网下载，或将 `--model` 改为已有的本地分割权重路径。正式性能评估使用独立测试集，保持既有 99 张测试集锁定；不能将这 6 张开发验证图称为最终测试。近邻视角/路段分组泄漏尚未全量核验，应在最终性能报告前解决。

## 复现本次冒烟

```bat
python -m unittest discover -s tests -v
python src/vision/train_seg.py --make-smoke-data _tmp/d_smoke_data_20261216 --n 24
python tools/check_seg_dataset.py --root _tmp/d_smoke_data_20261216 --nc 3 --min-per-class 1 --require-test
python src/vision/train_seg.py --data _tmp/d_smoke_data_20261216/data.yaml --model yolov8n-seg.yaml --epochs 2 --imgsz 320 --batch 4 --device 0 --workers 0 --no-amp --no-plots --name synthetic_smoke --exp-log _tmp/d_smoke_exp_log.csv
```

## 其他模块的衔接

A 仍需提供实际采集批次及最终工况；E 的量化使用包围盒短边近似宽度、全局尺度及简化俯角补偿，D 不据此声称真实裂缝宽度或坑深精度。

B 分支已新增 `src/risk/damage_grading_rules.csv`（12 条，带标准来源链接）和公开棋盘格验证成果。其 19 张独立验证照片的报告给出平均相对误差 38.39%、最大 69.20%，说明固定尺度跨视角使用的局限；这不是机器人实拍精度，也不是 D 的模型结果。本轮阅读了这些成果，未重新审核所引标准原文。[B 的标定报告](https://github.com/MilkAlmond/RobotCV_RFSafety/blob/2e4ddfd08307d96571fe625af9b0c83c3b8a5ecd/docs/report/ch04_calibration_error.md)

本地旧版 `docs/rules/rules_v1.0.md` 仍为草案；B 新表中的“轻度/重度/标度”等损伤判级及指标键不能直接替代冻结的 `risk.json` 五档枚举与 `quant.json` 字段，需 C 做映射和适用性处理，不能悄悄改契约。C 的 risk/app 目前只有入口约定。现有 demo 是接口夹具，不是已完成实际采集和风险评估的证据。

参考：[项目仓库](https://github.com/MilkAlmond/RobotCV_RFSafety)、[Ultralytics 训练参数及输出说明](https://docs.ultralytics.com/modes/train/)。
