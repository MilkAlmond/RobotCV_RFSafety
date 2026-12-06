# data/sim —— 仿真采集输出

每批次一个以日期命名的子目录：

```
data/sim/20261202_demo/
├── frames/              # 图像序列（生产环境为 .jpg）
├── frames_meta.csv      # L1 元数据，字段见 CONTRACT.md 第四节
├── pred.json            # L2 输出
├── masks/               # L2 掩膜 PNG
├── quant.json           # L3 输出
└── risk.json            # L4 输出
```

一模一样的目录形态，既用于仿真批次，也用于实拍批次 —— 这样 L2 之后的代码
不需要区分数据来源，只认契约。
