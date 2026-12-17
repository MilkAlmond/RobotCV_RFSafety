# 产出物登记表

大文件（模型权重、数据集压缩包）不入 Git，在此登记外部链接与校验值。

| 日期 | 名称 | 类型 | 大小 | 链接 | 校验值(MD5) | 登记人 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-17 | d_offline_viewer.zip | 本地可视化与复核候选 | 5,439,859 B | 仅本地交付 | 1a1e0b1f27638387820773330864687d | D |
| 2026-12-17 | d_reviewed_135.zip | 人工复核数据与划分 | 9,139,061 B | 仅本地交付 | f54851e6c4739f200d521f0f34973209 | D |
| 2026-12-17 | d_weights.zip | 六组模型权重 | 75,548,577 B | 仅本地交付 | 68bdb5cfd98b17f58ec8c853f470bbc0 | D |

## D 组交付包

公开仓库仅提供代码、报告和校验信息。三个 ZIP 均由 D 组本地保管，尚无公开下载链接。请在新检出的目录解压，保留相对路径，已有同名文件时不要覆盖。权重只从可信渠道获取，并核对下方摘要。

- 单次推理需要 d_weights.zip。主模型 A 用 thin_a_best。A-combo 额外使用 pit，B-combo 使用 thin_b_last 和 pit。[权重相对路径与 MD5、SHA-256](artifacts/vision_release/weights.csv)。
- 20 帧复评还需要 d_reviewed_135.zip。它包含 115 张训练图和 20 张验证图及其标签、划分和校验清单。RDD2022 来源见 [数据说明](data/README.md)。
- d_offline_viewer.zip 包含原图，解压后打开 artifacts/d_thin_20261217/index.html。60 张候选不计入复核训练集。独立复评不需要这个包。

在仓库根目录可用 `Get-FileHash -Algorithm SHA256 -LiteralPath .\d_weights.zip` 计算摘要。

| 文件 | SHA-256 |
|---|---|
| d_offline_viewer.zip | `6c61cd61ca4cd99f5376ea480c291448d577a31ce59e7d2a189f411577d1697b` |
| d_reviewed_135.zip | `0a54025ff514ec4c3dfe5e6d8cd8e04d113c45e452ac7fa4cfc670b5e826ac57` |
| d_weights.zip | `153615b7b907c48c95b856b0ff95bc7c55a4a12990cbda5ca8eeecab27c7cd3e` |
