# src/app — 集成与展示

- 主责：集成脚本 E，展示层 C
- 数据流：批次目录 → pred.json → quant.json → risk.json → 台账/风险图
- 契约：见 `CONTRACT.md`

## 一键集成脚本（E，12/17）

入口 `run_pipeline.py`，把附录 C 的五个模块串成一条命令，**每步检查产物、失败给人话报错**：

```bash
python src/app/run_pipeline.py --batch data/sim/20261202_demo
```

Windows 用户直接双击仓库根目录的 `run_demo.bat`。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--batch` | `data/sim/20261202_demo` | 输入批次目录 |
| `--out` | `artifacts/demo_run` | 产物输出目录 |
| `--config` | `configs/calib.yaml` | 标定配置 |
| `--strict` | 关 | 严格模式：禁止复用批次自带产物，缺模块直接失败 |
| `--with-build` | 关 | 附带运行数据管道 build.py |

### 演示模式 vs 严格模式

- **演示模式（默认）**：D 的 `infer.py`、C 的 `assess.py` 若还没交付，脚本自动复用 demo 批次自带的 `pred.json`/`risk.json`，并打印 `[REUSE]`；C 的 `render.py` 缺失时打印 `[SKIP]`（不算失败）。这样**在模块没齐时也能先把链路跑通、现场演示**。
- **严格模式（`--strict`）**：禁止任何复用，缺哪个模块就明确报出"谁的模块没交付 + 修正建议"，用于验收前自查。

### 实测结果（demo 批次，本机）

```
5 步全 PASS，耗时约 1 秒
产物目录 artifacts/demo_run 独立跑 validate_contract.py：53/53 PASS
```

产物目录包含完整契约批次：`frames/`、`masks/`、`frames_meta.csv`、`pred.json`、`quant.json`、`risk.json`，可直接喂给下游展示层。

### 现场演示（手册 6.3）

无 WiFi 环境：双击 `run_demo.bat`，连续跑三次不崩。验收标准见手册表 6-3。
兜底：提前录屏，脚本失败也不慌。

## 展示层（C，待交付）

`render.py`：输入 `risk.json` → 输出 `ledger.xlsx`、`risk_map.png`、`demo/`。
交付后 pipeline 会自动调用，无需改集成脚本。
