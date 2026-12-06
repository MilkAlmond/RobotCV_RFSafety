# src/sim

- 主责：A
- 数据流：输入场景资产 → 输出 frames/*.jpg、frames_meta.csv
- 契约：见 `CONTRACT.md`

入口脚本命名 `run_sim.py`，用法：

```bash
python src/sim/run_sim.py --batch data/sim/<批次目录>
```
