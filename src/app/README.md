# src/app

- 主责：C
- 数据流：输入 risk.json → 输出 ledger.xlsx、risk_map.png、demo/
- 契约：见 `CONTRACT.md`

入口脚本命名 `run_app.py`，用法：

```bash
python src/app/run_app.py --batch data/sim/<批次目录>
```
