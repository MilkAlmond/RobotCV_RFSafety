# data/README.md —— 数据集登记与类别映射（E 负责）

> 手册 3.6 / 6.1 规定的交付物。12/4 前填完，D 依赖本文件确定标注格式。
> 原始数据放 `data/raw/`（只读），转换结果放 `data/processed/`，两者都不要提交到 Git。

## 一、数据集登记表

| 数据集 | 来源网址 | 许可 | 规模（实际下载） | 标注格式 | 用途 | 下载日期 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RDD2022 4类YOLO导出版（道路病害） | https://huggingface.co/datasets/dronefreak/RDD2022 | CC BY-SA 4.0 | train/shard_000：1000 张图 + 1000 个标签（约 70 MB） | YOLO txt：`class x_center y_center width_height`（归一化） | 路面线裂/网裂/坑槽 主力训练 | 2026-12-03 | 已落地✅ |
| corrosion-bi3q3（锈蚀/裂缝，护栏锈蚀辅助） | https://huggingface.co/datasets/LibreYOLO/corrosion-bi3q3 | CC BY 4.0 | train 840 + valid 304 + test 105 张图，各配同名 YOLO 标签（约 69 MB） | YOLO txt：`class x_center y_center width height`（归一化） | 护栏锈蚀(id3) 辅助样本 + 定性展示（R-2） | 2026-12-19 | 已落地✅ |

**RDD2022 说明**
- 本地路径：`data/raw/rdd2022/data/images/train/shard_000/`（图片）、`data/raw/rdd2022/data/labels/train/shard_000/`（标签）。
- 这是**非官方重分发版**（4 类 CRDDC2022 taxonomy），原始出处 RDD2022 官方仓库 https://github.com/sekilab/RoadDamageDetector ，论文 https://arxiv.org/abs/2209.08538 。报告引用**引原论文**，不要引这个重分发仓库。
- 许可为 **CC BY-SA 4.0**（官方原版同许可证），使用时须署名原作者并保持一致共享；报告致谢中写明。
- 只下 1 个分片（1000 张 China_Drone 无人机拍的路面图）；如需更多，改 `download_rdd2022.py` 里的 `SHARD` 重跑即可，脚本支持断点续传。

**corrosion-bi3q3 说明**
- 本地路径：`data/raw/corrosion-bi3q3/{train,valid,test}/images/*.jpg` 与 `.../labels/*.txt`，图片标签一一对应。
- 源仓库 Roboflow-100 基准集（https://universe.roboflow.com/roboflow-100/corrosion-bi3q3/dataset/1），3 类：`0=Slippage(剥落)`、`1=corrosion(锈蚀)`、`2=crack(裂缝)`。
- 许可 **CC BY 4.0**（与 RDD2022 的 CC BY-SA 4.0 不同，报告需分别标注）。
- 用途定位：只有 `corrosion` 能对应统一 id3 护栏锈蚀；`Slippage`/`crack` 非护栏病害，**不硬并类**——按 R-2 本集子仅作辅助样本 + 定性展示，主力仍是 RDD2022。
- 下载脚本 `download_corrosion.py`（逐文件 + 断点续传 + 通道自适应），双击 `双击我下载.bat` 可续传。数据不入库（被 `.gitignore` 的 `data/raw/` 规则挡住）。

候选下载地址（已核对）：

- RDD2022 官方 archive（figshare）：https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
- RDD2022 官方仓库（说明与脚本）：https://github.com/sekilab/RoadDamageDetector
- RDD2022 4 类 YOLO 导出版（本项目采用）：https://huggingface.co/datasets/dronefreak/RDD2022
- CODEBRIM 官方（Zenodo）：https://doi.org/10.5281/zenodo.2620293
- CODEBRIM 国内镜像（OpenDataLab）：https://opendatalab.com/OpenDataLab/CODEBRIM

> 全量 RDD2022 约 14.8 GB，不要全下。本项目以能训起来为准，不够的部分用实拍补。

## 二、类别映射表（12/4 定稿）

统一类别空间（6 类，来自 `contracts/classes.json`，只增不改）：

| class_id | 统一类别 (class_key) | 源数据集原始类别 | 映射理由 | 是否丢弃 |
| --- | --- | --- | --- | --- |
| 0 | 路面线裂 (pavement_linear_crack) | RDD2022: D00 `longitudinal_crack`(纵向裂缝) + D10 `transverse_crack`(横向裂缝) | 二者都是线性裂缝，统一归为"线裂"；源 id 0、1 → 统一 id 0 | 否 |
| 1 | 路面网裂 (pavement_alligator_crack) | RDD2022: D20 `alligator_crack`(网裂/疲劳裂缝) | 语义直接对应；源 id 2 → 统一 id 1 | 否 |
| 2 | 路面坑槽 (pavement_pothole) | RDD2022: D40 `pothole`(坑槽) | 语义直接对应；源 id 3 → 统一 id 2 | 否 |
| 3 | 护栏锈蚀 (guardrail_corrosion) | corrosion-bi3q3: `corrosion`(源 id1) 作辅助；主力靠实拍 | 锈蚀语义相近，作辅助训练；非护栏实拍，定性展示为主 | 否（辅助样本，主力靠实拍） |
| 4 | 护栏变形 (guardrail_deformation) | 无公开集；实拍采集 | 公开数据集不含护栏变形，走 R-2 降级用实拍定性展示 | 否（无数据时留空） |
| 5 | 其他 (other) | RDD2022 第 5 类（block cracks / road repairs 等，已在导出版中剔除） | 统一类保留占位；当前 RDD2022 导出版已无此类样本 | 否 |

**转换规则（给 D 和自己的管道脚本）**
- 源 id → 统一 id：`0→0, 1→0, 2→1, 3→2`（RDD2022 四类）。
- 一个 `.txt` 行 = 一个框：`class x_center y_center width height`，坐标已归一化到 [0,1]。
- 类别 3/4/5 在 RDD2022 中无样本，训练时 6 类输出层保留但无监督信号；护栏类由实拍/CODEBRIM 补。

红线：映射不上的类别一律丢弃，不要硬凑。语义冲突处单独说明：

- **RDD2022 的 D00/D10 合并**：官方 4 类把纵向、横向裂缝分开，本统一空间只设"线裂"一类，故合并（2 个源类 → 1 个统一类）。这是本次映射最大的语义改动，需在报告 3.2 节说明。
- **无护栏类公开数据**：6 类里 3/4 在 RDD2022 中完全没有；CODEBRIM 是桥梁构件不是护栏，只能作近似辅助。按 R-2 预案，护栏以实拍定性展示为主，不强行凑数。
- **许可证一致性**：RDD2022 是 CC BY-SA 4.0，派生标注数据须同许可证共享，报告致谢注明原作者（Arya et al., 2022）。

## 三、待办（按手册排期）

- [x] 12/3 检索并确定两个数据集，开始下载
- [x] 12/4 前 RDD2022 落地 `data/raw/`，登记来源、许可、规模（1000 张，shard_000）
- [x] 12/4 类别映射表定稿（4 类 → 6 类规则如上）
- [ ] 12/4 把映射表发到群里文字确认（C 拍板），并同步给 D
- [x] 12/4 CODEBRIM 最小包 7.9GB 不可行，按 R-2 放弃；改用 corrosion-bi3q3 轻量替代
- [x] 12/19 corrosion-bi3q3 落地 `data/raw/corrosion-bi3q3/`（1249 张，护栏锈蚀辅助）
- [ ] 12/6 数据管道交付，D 能直接读出一批

## 四、降级预案（风险 R-2）

标注格式混乱或类别对不上时，只保留一个最干净的数据集（优先 RDD2022），
其余放弃。护栏类样本不足时以实拍做定性展示，不强行标注凑数。
**当前状态**：RDD2022 已落地且格式干净（YOLO txt，主力训练集）；CODEBRIM 因体积过大放弃；corrosion-bi3q3 已落地作护栏锈蚀辅助（同为 YOLO txt 格式）。护栏变形(id4) 仍无公开数据，靠实拍定性展示。
