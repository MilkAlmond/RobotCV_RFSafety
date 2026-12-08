# src/dataset

- 主责：E
- 数据流：输入 `data/raw/` → 输出 `data/processed/`
- 契约：见 `CONTRACT.md`（统一 6 类见 `contracts/classes.json`）

## 文件

| 文件 | 作用 |
| --- | --- |
| `build.py` | 主管道：类别映射 → 清洗 → 固定种子切分 → 统计报告 |
| `split.py` | 固定种子切分模块（`DEFAULT_SEED=20261206`，比例 8:1:1），可被独立调用 |
| `run_dataset.py` | 便捷入口（兼容骨架约定的 `--batch` 参数） |

## 用法

```bash
# 完整重建（手册附录 C 约定命令）
python src/dataset/build.py --raw data/raw --out data/processed

# 便捷入口
python src/dataset/run_dataset.py
```

仅标准库，Windows / Linux 均可运行，**不修改原始数据**，重复运行结果完全一致。

## 管道四步（对应 W1-2）

1. **类别映射**：`DATA/raw` 的 YOLO 标签（RDD2022 4 类）→ 统一 6 类。
   `0(纵裂)+1(横裂)→0 线裂`，`2(网裂)→1`，`3(坑槽)→2`。
2. **清洗**：过滤损坏 JPEG（文件头/大小/截断）与空标注；
   归一化坐标越界的框裁剪到 [0,1]，退化框丢弃。所有丢弃与修正写入 `filter_log.csv`。
3. **切分**：`split.py` 固定种子 `20261206`，train/val/test = 8:1:1，
   清单写入 `split_manifest.json`。
4. **统计**：`stats_report.md`（各类别三子集样本数）、`data.yaml`（Ultralytics 配置）。

## 当前结果（2026-12-08 实测）

- 原始 1000 张 → 保留 983 张（丢弃 17 张空标注，159 条坐标修正记录）
- 切分：train 786 / val 98 / test 99
- 标注框：线裂 1153、网裂 118、坑槽 316；护栏锈蚀/变形/其他 = 0（R-2 用实拍补）
- 可复现性：独立重算切分与 manifest 完全一致（已验证）

## 给 D 的说明

- 训练读取数据：`data/processed/data.yaml`（6 类，输出层保留 6 类）
- 图片与标签在 `data/processed/{images,labels}/{train,val,test}/`，标准 YOLO 目录结构
- 类别 3/4/5 无监督样本，训练时指标会偏低，属预期现象；护栏类按 R-2 用实拍定性展示
