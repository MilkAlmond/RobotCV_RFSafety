# inspection-vision

路面—护栏多病害视觉感知与安全风险评估 · 巡检机器人课程实践
仓库骨架与接口契约 v1.0（S0 冻结版）

## D 组路面分割交付

本分支提供线裂、网裂、坑槽三类的分割与像素测宽实验。五通道输入由单张 RGB 图生成，主网络为 SegFormer-B0 与细节 CNN，可选独立的 YOLO 坑槽分支。135 张人工复核样本中 115 张用于训练，20 张用于验证。独立分割测试和实机物理标定尚未完成。

[实验报告与局限](docs/report/d_vision_results.md) · [运行与训练说明](src/vision/d_thin/README.md) · [产物登记](ARTIFACTS.md) · [指标表](artifacts/vision_release/scores.csv)

### 快速检查

在仓库根目录使用 Python 3.11。第一行只需标准库，生成临时演示批次并检查契约，不需要权重。以下为 Windows PowerShell 示例。

```powershell
python tools/vision_release.py smoke
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m pip install -r requirements.txt
& $py -m unittest discover -s tests -v
& $py src/vision/d_thin/benchmark_geometry.py
```

Linux 可使用 `.venv/bin/python`。GPU 训练环境先安装与设备匹配的 PyTorch 和 torchvision，再安装其余依赖。合成实验使用本仓库生成的直条和弧段，结果在 `artifacts/d_thin_20261217/geometry.json`。

### 已有本地交付包时复评

请先按 [ARTIFACTS.md](ARTIFACTS.md) 校验和解压。模型、复核标签和原图未公开上传。demo 使用合成输入和真实权重，只检查运行与尺寸。evaluate 使用复核数据，额外输出逐类 IoU。每条命令指定新的输出目录。

```powershell
& $py tools/vision_release.py demo --profile A --out artifacts/vision_demo_a
& $py tools/vision_release.py evaluate --profile A --out artifacts/vision_eval_a
& $py tools/vision_release.py evaluate --profile B-combo --out artifacts/vision_eval_b
```

自有批次的输入、权重路径和翻转选项见 [D 组说明](src/vision/d_thin/README.md)。线裂诊断 `width_px.json` 仅用像素，保持 `physical_valid=false`。下方为全组原有的接口和分工约定。

## 这是什么

这是本项目从第 1 天起所有人共用的工作仓库骨架。它把《项目执行手册》第二章
"技术架构与接口契约"从文字落成可运行的文件：目录结构、字段定义、校验工具。

**先读 `CONTRACT.md`，再动任何代码。** 契约红线和字段名一旦冻结，改动必须走变更流程。

## 五分钟上手

```bash
# 1) 生成一份端到端联调样例（无需任何第三方库）
python tools/make_demo.py

# 2) 校验样例是否满足全部接口契约
python tools/validate_contract.py --batch data/sim/20261202_demo
```

两条命令都通过，说明你的环境可以跑本项目，且你读得懂契约。

## 目录结构（冻结）

| 路径 | 用途与约定 |
| --- | --- |
| `data/raw/` | 原始数据，**只读**。公开数据集与实拍原图。任何人不得原地修改。 |
| `data/processed/` | 可训练数据集。由 E 的脚本从 raw 生成，可随时重建，**不纳入版本管理**。 |
| `data/sim/` | 仿真采集输出。每批次一个以日期命名的子目录，内含 frames/ 与 frames_meta.csv。 |
| `src/dataset/` | 数据管道脚本（E）。 |
| `src/vision/` | 模型训练、推理与评估脚本（D）。 |
| `src/calib/` | 像素—物理标定（E 实现，B 校验）。 |
| `src/risk/` | 规则引擎与判据表加载（C）。 |
| `src/sim/` | 仿真环境配置与采集脚本（A）。 |
| `src/app/` | 展示层与离线 Demo（C）。 |
| `artifacts/` | 权重、评估结果、量化输出、风险输出。小文件入库；大权重用外部链接并在 `ARTIFACTS.md` 登记。 |
| `docs/` | 报告草稿、图表源文件、PPT。按章节分文件，避免多人同时改一个文档。 |
| `contracts/` | **接口契约本体**：JSON Schema、类别空间、变更记录。 |

## 层与人的对应

| 层 | 名称 | 主责 | 产出 |
| --- | --- | --- | --- |
| L1 | 模拟巡检采集层 | A | `frames/*.jpg`、`frames_meta.csv` |
| L2 | 视觉感知层 | D（E 供数据） | `pred.json`、`masks/*.png` |
| L3 | 几何量化模块 | E（B 校验） | `quant.json` |
| L4 | 多源规则风险评估模块 | C（A、B 供判据） | `risk.json` |
| L5 | 输出展示层 | C | `ledger.xlsx`、`risk_map.png`、`demo/` |

## 命名规范

- 文件与目录一律**小写英文加下划线**，不用中文名、空格、驼峰。
  例外：`docs/` 下报告章节文件允许中文名，便于对照模板。
- 数据集切分固定 `train` / `val` / `test`，切分脚本固定随机种子（`src/dataset/split.py`），
  任何人重跑必须得到完全一致的切分。
- 模型权重命名 `[任务]_[骨干]_[日期].pt`，例如 `seg_yolov8s_20261213.pt`。
- 实验记录统一写 `artifacts/exp_log.csv`，字段见该文件表头。
