# src/calib

- 主责：E（B 校验）
- 数据流：输入 `pred.json` + `masks/*.png` + `frames_meta.csv` → 输出 `quant.json`
- 契约：见 `CONTRACT.md` 第六节、`contracts/quant.schema.json`
- 单位红线：长度/宽度/偏移用 **mm**，面积用 **cm²**，禁止混用

## 文件

| 文件 | 作用 |
| --- | --- |
| `quantify.py` | 核心：像素→毫米换算，读 pred + mask 输出 quant.json（纯标准库） |
| `run_calib.py` | 入口（骨架约定用法） |
| `verify_error.py` | 参照物反算误差验证，输出报告 4.4 的三线表 |

## 用法

```bash
# 对一个批次做量化（推荐）
python src/calib/run_calib.py --batch data/sim/20261202_demo

# 或指定输出路径
python src/calib/quantify.py --batch data/sim/20261202_demo --config configs/calib.yaml --out artifacts/quant.json

# 参照物误差验证（B 实测像素后）
python src/calib/verify_error.py --refs artifacts/ref_measurements.csv --out artifacts/calib_error_table.md
```

## 数学原理（报告 2.3 节用）

1. **比例因子**：`scale_mm_per_px = ref_true_mm / ref_measured_px`
   用已知尺寸参照物（标尺/圆片）反算，单位为 mm/px。
2. **面积**：`area_cm² = mask_px × scale² / 100`（px²→mm²→cm²）
3. **俯仰角补偿**：地面纵向尺寸受俯仰角影响，
   `length_mm = length_px × scale × 1/cos(|pitch|)`；
   横向宽度不补偿。逐帧比例因子见 `per_frame_scale`。
4. **可信度**：掩膜宽度 < `min_width_px`（默认 3）时置 `quality.width_lt_3px=true`、
   `valid=false`，L4 风险引擎须降权或记 `none`。

## 配置（configs/calib.yaml）

- `scale_mm_per_px`：全局比例因子（demo 值 0.62，实测后更新）
- `ref_true_mm` / `ref_measured_px`：参照物真值与实测像素（B 填后者，留空则不报假误差）
- `enable_pitch_compensation` / `default_pitch_deg`：俯仰补偿开关与缺省角
- `per_frame_scale`：逐帧覆盖，缺省回落全局值

## 实测验证（12/12）

- demo 批次跑通：4 个实例，契约校验 **53/53 PASS**
- 误差验证脚本跑通：平均/最大相对误差与三线表正常输出
- 待办：B 实测参照物像素后填 `ref_measurements.csv`，更新 `scale_mm_per_px`

## 降级（R-4）

若参照物反算误差超标，改为「相对尺度」结论，报告中如实说明局限，
不硬报毫米级精度。手册 G3 允许此路线。
