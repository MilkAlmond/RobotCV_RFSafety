# 接口契约 v1.0（S0 冻结）

- 冻结日期：**2026-12-03 24:00**
- 责任人：C（组长）　复核：A、B、D、E
- 适用范围：`inspection-vision/` 全仓库

本文件是《项目执行手册》第二章 2.2—2.5 节的文件级落实。手册冻结的是**文件形态**，
本文件冻结的是**字段与单位**。两者冲突时，以本文件为准并走变更流程。

---

## 一、三条不可触碰的红线

1. `frames_meta.csv` 的**字段名与单位**不得改动。下游标定与风险模块都依赖它。
2. `quant.json` 中所有物理量统一使用**毫米（mm）与平方厘米（cm²）**。
   禁止混用厘米、米、像素。
3. `risk.json` 的风险等级只允许五个取值：`I`、`II`、`III`、`IV`、`none`。
   禁止自由发挥写"轻微""较严重"。

## 二、冻结的产出文件清单

| 层 | 产出文件 | 生产者 | 消费者 |
| --- | --- | --- | --- |
| L1 | `frames/*.jpg`、`frames_meta.csv` | A | D、E、C |
| L2 | `pred.json`、`masks/*.png` | D | E、C |
| L3 | `quant.json` | E | C |
| L4 | `risk.json` | C | C（L5） |
| L5 | `ledger.xlsx`、`risk_map.png`、`demo/` | C | 验收 |

同一批次（batch）目录下，上述文件必须**同名共存**，便于一键串联。

## 三、统一类别空间（6 类）

定义见 `contracts/classes.json`，`class_id` 固定为：

| class_id | class_key | 中文名 | 归属层 | 主要物理量 |
| --- | --- | --- | --- | --- |
| 0 | `pavement_linear_crack` | 路面线裂 | 路面 | 长度 mm、宽度 mm、面积 cm² |
| 1 | `pavement_alligator_crack` | 路面网裂 | 路面 | 面积 cm²、最大宽度 mm |
| 2 | `pavement_pothole` | 路面坑槽 | 路面 | 面积 cm²、深度 mm（可空） |
| 3 | `guardrail_corrosion` | 护栏锈蚀 | 护栏 | 面积 cm² |
| 4 | `guardrail_deformation` | 护栏变形 | 护栏 | 偏移 mm |
| 5 | `other` | 其他 | — | 面积 cm² |

类别空间只增不改。确需新增类别时**追加到末尾**并升版本号，禁止重排既有 `class_id`。

## 四、`frames_meta.csv` 字段（冻结）

编码 UTF-8，含表头，一行一帧，按 `station_m` 升序排列。

| 字段 | 类型 | 单位 | 说明 |
| --- | --- | --- | --- |
| `frame_id` | string | — | 帧唯一编号，位数固定（如 `000123`） |
| `timestamp_ms` | int | ms | 采集时刻，相对批次起点 |
| `station_m` | float | m | 路线桩号 |
| `pos_x_m` | float | m | 机器人位姿 x |
| `pos_y_m` | float | m | 机器人位姿 y |
| `pos_z_m` | float | m | 机器人位姿 z（相机高度） |
| `pitch_deg` | float | ° | 俯仰角 |
| `yaw_deg` | float | ° | 偏航角 |
| `roll_deg` | float | ° | 横滚角 |
| `illum_lux` | float | lx | 光照强度 |
| `speed_mps` | float | m/s | 行驶速度 |
| `lateral_offset_m` | float | m | 侧向偏移 |
| `image_path` | string | — | 相对批次目录的图像路径，如 `frames/000123.jpg` |

字段顺序即上表顺序，**顺序也算冻结项**（CSV 无键名保护，顺序错位最隐蔽）。

## 五、`pred.json` 结构

顶层：`schema_version`、`model`、`thresholds`、`frames[]`。完整约束见 `contracts/pred.schema.json`。

```json
{
  "schema_version": "1.0",
  "model": { "name": "seg_yolov8s", "backbone": "yolov8s",
             "weights": "seg_yolov8s_20261213.pt", "date": "2026-12-13" },
  "thresholds": { "conf": 0.25, "iou": 0.5 },
  "frames": [
    { "frame_id": "000123", "image_path": "frames/000123.jpg",
      "predictions": [
        { "inst_id": "f000123_i00", "class_id": 0,
          "class_key": "pavement_linear_crack", "conf": 0.91,
          "bbox_xyxy": [120, 210, 402, 268],
          "mask_path": "masks/000123_00.png" }
      ] }
  ]
}
```

要点：
- `inst_id` = `f<frame_id>_i<两位序号>`，全局唯一，是贯穿 L2→L3→L4 的**主键**。
- 掩膜为 8 位灰度 PNG，前景 `255`、背景 `0`，尺寸与对应原图一致。
- `conf` 保留三位小数；低于 `thresholds.conf` 的预测不得写入。

## 六、`quant.json` 结构（单位红线所在）

```json
{
  "schema_version": "1.0",
  "calibration": {
    "method": "reference_object", "scale_mm_per_px": 0.62,
    "reference": "guardrail_beam_height", "ref_true_mm": 110.0,
    "ref_meas_mm": 110.2, "err_pct": 0.18,
    "per_frame_scale": { "000123": 0.62 }
  },
  "instances": [
    { "inst_id": "f000123_i00", "frame_id": "000123", "class_id": 0,
      "class_key": "pavement_linear_crack",
      "length_mm": 412.0, "width_mm": 3.4, "max_width_mm": 5.1,
      "area_cm2": 14.0, "offset_mm": null, "orientation_deg": 12.0,
      "station_m": 1032.0,
      "quality": { "mask_px": 3620, "width_lt_3px": false,
                   "valid": true, "notes": "" } }
  ]
}
```

要点：
- **长度/宽度/偏移用 mm，面积用 cm²。** 其余量纲不得出现在本文件。
- `offset_mm` 仅护栏类（`class_id` 3、4）填写，路面类为 `null`。
- `quality.width_lt_3px`：掩膜宽度不足 3 像素时置 `true`，宽度值不可信，
  L4 必须据此降权或标记 `none`。
- `calibration.per_frame_scale` 允许逐帧比例因子；缺省时回落到全局 `scale_mm_per_px`。

## 七、`risk.json` 结构

```json
{
  "schema_version": "1.0",
  "ruleset": { "name": "civil+traffic+coupling", "version": "1.0",
               "source_doc": "docs/rules/rules_v1.0.md" },
  "instances": [
    { "inst_id": "f000123_i00", "frame_id": "000123",
      "class_key": "pavement_linear_crack",
      "rules_hit": [
        { "rule_id": "R-CIV-01", "rule_text": "线裂宽度>3mm 判 II",
          "param": "width_mm", "value": 3.4, "threshold": 3.0, "grade": "II" },
        { "rule_id": "R-TRA-02", "rule_text": "位于行车道且宽度超限 → 提升一级",
          "param": "lane", "value": "driving", "threshold": null, "grade": "II" }
      ],
      "civil_grade": "II", "traffic_grade": "II", "final_level": "II",
      "action": "列入修复计划，建议 30 天内处治",
      "station_m": 1032.0, "evidence_img": "overlays/000123_i00.png" }
  ],
  "summary": { "I": 1, "II": 3, "III": 0, "IV": 0, "none": 1 }
}
```

要点：
- **每条结论必须可追溯**：`rules_hit` 里每条都带 `rule_id` 与触发它的 `value`/`threshold`。
  人工复核时能逐条指回判据表。
- `final_level` 取值仅 `I`/`II`/`III`/`IV`/`none`，与 `summary` 的键一致。
- `summary` 的五项计数必须等于 `instances` 中 `final_level` 的实际分布（校验工具会核对）。

## 八、变更流程（手册 2.5 节）

冻结点之后修改字段或单位，必须同时满足：

1. 在群里**发起**，说明动机；
2. 列出**受影响的下游模块**；
3. 给出改完之后的**验证方式**（例如 `validate_contract.py` 的期望输出）；
4. 由 **C 确认调度可行**。

改完在 `contracts/CHANGELOG.md` 追加一行，并升级 `schema_version` 次版本号。
冻结不等于不许改，而是把"悄悄改格式"挡在门外。

---

## 九、确认签字

本契约在 12/2 启动会上宣讲，12/3 24:00 起生效。

| 代号 | 角色 | 确认内容 | 确认日期 |
| --- | --- | --- | --- |
| A | 交通 · L1 | 已读并接受第三节、第四节 | |
| B | 土木 · L3 校验 / 判据 | 已读并接受第六节、第七节 | |
| C | 商院 · L4 / L5 | 已读并接受全部条款（责任人） | |
| D | AI · L2 | 已读并接受第五节、第三节 | |
| E | 软件 · 数据管道 / L3 代码 | 已读并接受第四节、第六节 | |
