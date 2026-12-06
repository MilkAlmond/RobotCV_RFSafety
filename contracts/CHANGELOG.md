# 接口契约变更记录

格式：`日期 | 版本 | 变更内容 | 受影响下游 | 验证方式 | 提出人 | 确认人(C)`

| 日期 | 版本 | 变更内容 | 受影响下游 | 验证方式 | 提出人 | 确认人 |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | 1.0 | 首次冻结：目录结构、frames_meta 字段、pred/quant/risk 结构、6 类类别空间 | 全部 | `python tools/validate_contract.py --batch data/sim/20261202_demo` 全项 PASS | C | C |
