# src/calib

- 主责：E（B 校验）
- 数据流：输入 masks/*.png → 输出 quant.json
- 契约：见 `CONTRACT.md`

入口脚本命名 `run_calib.py`，用法：

```bash
python src/calib/run_calib.py --batch data/sim/<批次目录>
```
