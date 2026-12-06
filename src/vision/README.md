# src/vision

- 主责：D
- 数据流：输入 frames/*.jpg → 输出 pred.json、masks/*.png
- 契约：见 `CONTRACT.md`

入口脚本命名 `run_vision.py`，用法：

```bash
python src/vision/run_vision.py --batch data/sim/<批次目录>
```
