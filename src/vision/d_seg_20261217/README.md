# D 人工复核后分割训练 · 2026-12-17

打开 report.html 切换 20 张验证图与 6 种输出。summary.csv 是统一复评指标。exp_log.csv 记录本轮 4 次独立训练。基线为 base，推荐单次推理用 clean。detail 表示全分辨率训练，hires 表示 768 输入实验，flip 复用 clean 权重，previous 表示上一轮第 79 轮。训练器原始指标位于 metrics.json。eval.json 的 instances 每行按类别顺序给出标注数、预测数、匹配数。val_batch 含验证原图、标签图、掩膜、预测及帧号映射，不含实际采集元数据或风险量化结果。

## 桌面项目

- D_review/human_20261217 下的 original.json 与下载文件逐字节一致。audit.csv 列出 144 张图的状态、变动及导出决定。review_aligned.json 为基线副本，boundary.json 记录第 47 张调整。review_detail.json 为标签调整副本，experiment_changes.json 保留排除的 5 个轮廓和原因。导出时原 V2 脚本按摘要自动跳过 8 张跨组重叠图。
- data/processed_seg_human_20261217/data.yaml 为基线数据。子目录 detail/data.yaml 为标签调整版，等同于上层 detail.yaml。压缩包附两种训练数据，迁移后更新 YAML 的 path。两组均含 115 张训练图、20 张验证图。原始 99 张测试图保持封存。
- runs/d_seg_20261217/clean/weights/best.pt 为推荐权重，其他训练的 best.pt 和 last.pt 均在各自目录中。artifacts/d_seg_20261217 保存日志、复评指标、逐图预测及报告。
- src/vision/d_seg_20261217 下有 train.py、evaluate.py、predict_flip.py，依赖现有 src/vision 模块。压缩包的 code 为脚本副本。训练与评估脚本按本机目录配置，复跑时请使用新的 runs 和 art 位置，保留本次结果。
- Python 3.11.15、Ultralytics 8.4.126、PyTorch 2.13.0+cu126。初始权重为 artifacts/weights/yolov8n-seg.pt。基线与 clean 训练 60 轮，batch 8、512、mask_ratio 4。detail 训练 60 轮，AdamW、cosine、mask_ratio 1、独立掩膜、翻转增强、缩放幅度 0.18。hires 训练 90 轮，batch 6、768、mask_ratio 2、翻转及缩放增强。均用原生训练器选择 best.pt。各组 args.yaml 保存详细配置。

## 联调

在仓库根目录的 yolo 环境使用含 frames 子目录的新批次。将下面的 BATCH_DIR 换成实际批次路径。每种模式使用单独批次目录，以免覆盖其他模式的输出。

```powershell
python src/vision/run_vision.py --batch BATCH_DIR --weights runs/d_seg_20261217/clean/weights/best.pt --imgsz 512 --conf 0.25 --iou 0.5 --device 0 --name d_seg_clean --backbone yolov8n-seg
python src/vision/d_seg_20261217/predict_flip.py --batch BATCH_DIR --weights runs/d_seg_20261217/clean/weights/best.pt --device 0
```

当前只完成分割模块开发验证。小样本多轮选模结果不代表独立路段表现。尤其要复核线裂漏检、井盖附近疑似坑槽与修补面。不能直接用于风险判级。
