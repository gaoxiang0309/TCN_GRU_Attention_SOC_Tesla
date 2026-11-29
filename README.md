# TCN–GRU–Attention SOC：Tesla Model 3 2170 行车 SOC（未知初始 SOC 冷启动，C 方案）

本项目是主线二「A/B/C 模型筛选」的 **C 方案**：复现论文 *Yang et al., "A temporal convolution and gated recurrent unit network with attention for state of charge estimation of lithium-ion batteries", J. Energy Storage 72 (2023) 108774* 的 **TGAN（TCN–GRU–Attention）** 模型结构，在 Tesla Model 3 2170 数据上按**未知初始 SOC 冷启动**边界训练与评价，作为 A（协作模型两级）/B（Transformer 一级）的独立因果时序模型对照。论文精读与选型依据见 `../TCN_GRU_Attention_论文精读与C任务适配.md`。

```text
接入点归零的局部Ah：Ah[t] = ∫(接入点→t) I dτ / 4.5 Ah（梯形积分，接入前历史禁止）
窗口[V,I,T,Ah] → TCN(空洞因果残差块, k=3, d=[1,2,4], 10 通道) → GRU(单向)
              → 全局注意力 → tanh → FC + LeakyReLU/linear → 当前 SOC
```

## 1. 任务边界（与 A/B 完全一致）

| 决策 | 本项目的做法 |
|---|---|
| 序列边界 | **access_episode**：每行驶文件 × 3 接入比例（0.2/0.5/0.8，`roster_seed=20261118`），**接入前数据禁止**，与 A/B 同一批接入点 |
| 局部 Ah | 从**接入点归零**、真实时间差梯形积分（`Ah=∫I dt/4.5Ah`），只由电流得到 |
| 信息边界 | 不输入真实 SOC/初值、满充起点累计 Ah/Wh、文件行号、绝对时间戳、Cycle_Label/Test_Cell（身份字段仅用于分组） |
| 划分 | m80 训练 / m448-N 验证 / m1000 测试（跨电芯，不共享文件） |
| 行车 only | CC-CV 充电文件整体排除；行车内部放电/回馈/短停车保留 |
| 时间清洗 | 0.5 s 最小间隔重采样压亚秒突发、>60 s 缺口切分、>1800 s 长驻车切分 |
| 归一化 | V/I/T 只在 m80 训练集拟合 `robust_minmax`（p0.01–p99.99）；Ah 固定范围 [-1.2, 0.2] |
| 评价网格 | `eval_stride=20`；误差单位百分点（pp）；`first_valid_local_target = window−1 = 44` s |

## 2. 模型（论文 §3 结构；当前基线的取值见 §3 注）

- **TCN**：空洞因果残差块（基线 `dilations=[1,2,4]`、`kernel=3`、`filters=10`）；每块 `DilatedCausalConv → BN → ReLU → Dropout` ×2 + 1×1 捷径（通道变化时）+ 块尾 ReLU；因果左填充 `(k−1)·d`，不读未来。
- **GRU**：单向、单层、`hidden=64`，输入为 TCN 输出（10 通道）。
- **全局注意力**：query = 末位隐状态 `h_T`（`attention_query=avg` 时取末 8 帧平均，选项4），`S(q,h_s)=qᵀ·Wa·h_s`，softmax 加权求和得上下文 `C`，`S̃=tanh(Wb·[C;q])`；`Wa/Wb` 无偏置（对齐论文参数表 4096/8192）。
- **输出**：`y = leakyrelu(Wc·S̃ + b)`（论文式 (8)；**当前基线用 linear**）。
- **参数量**：vit 输入下约 28,755（论文记 28,675，差 80 = 4 个 BN 仿射，见 docs/复现假设.md）。
- **训练**：Adam、MSE（论文表述为 RMSE 反传，同一最优解）、batch 128、epoch 上限 200、`patience=20`（0 关闭）。**当前基线**：lr 3e-4、dropout 0.1、weight_decay 1e-4（论文口径版为 lr 1e-3、dropout 0.05）。

## 3. 与论文的不同（适配，非结构改动）

| 项 | 论文 | 本项目 |
|---|---|---|
| 数据 | 自采 NCR18650B / Panasonic PF / CALCE | Tesla 2170（与 A/B 同数据） |
| SOC 前提 | 已知 100 % 起始、整段放电 | **未知初始 SOC、任意位置接入** |
| 输入 | V/I/T（k=3） | 默认 **V/I/T + 局部 Ah**（vit_ah，与 A/B 对齐）；`feature_set=vit` 可切论文口径 |
| 窗口 | 45（1 Hz） | 45 s（首出 44 s）；P1 变体 120 s（首出 119 s，对标 B）；**当前改进基线 w45_reg（45s/linear/新正则）** |
| 输出激活 | leakyrelu | 论文口径 leakyrelu；**当前基线 linear**（单因素归因选定） |
| 学习率/正则 | 未给 lr；dropout 0.05 | 论文口径 lr 1e-3/dropout 0.05；**当前基线 lr 3e-4/dropout 0.1/wd 1e-4** |
| 标签口径 | SOC 百分数 | 小数 0–1（与 A/B 一致），误差按 pp 报告 |
| 早停 | 固定 200 轮 | patience=20（可置 0 关闭；选项1 试 30/epochs 300） |

> **当前改进基线（2026-11-26）**：`configs/tesla_unknown_soc_tgan_w45_regonly.json`（45s 窗口、linear、lr 3e-4、dropout 0.1、wd 1e-4）——同时间域 MAE 1.041、首出 44s，**精度与首出均优于 B**（1.066 / 119s）。归因结论：激活/正则贡献 +0.190 为收益主体、窗口边际仅 +0.080 且单独加长有害，故后续改进在 45s 窗口内进行；选项 1–4 并行分支（`exp/w45-opt*`）均基于此配置。实验记录与归因报告见 docs/运行检查记录.md 与 `run/train/P1拆解对比/`。

## 4. 文件结构

```text
TCN_GRU_Attention_SOC_Tesla/
├── config.py                      配置（窗口、接入点比例、TCN/GRU/注意力、训练）
├── configs/tesla_unknown_soc_tgan.json        45s 窗口版配置（论文口径，首出 44s）
├── configs/tesla_unknown_soc_tgan_w120.json   P1 改进版（120s 首出 119s、linear、新正则）
├── configs/tesla_unknown_soc_tgan_w120_only.json   P1 拆解①：仅窗口 45→120
├── configs/tesla_unknown_soc_tgan_w45_regonly.json ★当前改进基线（45s/linear/新正则，1.041/44s）
├── configs/tesla_unknown_soc_tgan_w45_opt1_budget.json  选项1：patience 30、epochs 300
├── configs/tesla_unknown_soc_tgan_w45_opt2_rf31.json     选项2：dilations [1,2,4,8]（感受野 15→31）
├── configs/tesla_unknown_soc_tgan_w45_opt3_gru128.json   选项3：GRU 128 + dropout 0.15
├── configs/tesla_unknown_soc_tgan_w45_opt4_qavg.json     选项4：attention query 末 8 帧平均
├── prepare_unknown_soc.py        access_episode + 局部 Ah（与 A/B 同一口径）
├── main.py                       训练入口（单阶段）
├── test.py                       独立测试入口（含覆盖率统计）
├── plot_results.py               测试曲线与训练 loss 绘图
├── model/                        tgan_model.py（TCN/GRU/注意力）、train_utils.py
├── tools/                        数据加载、实验目录、评估、按状态汇总、收益归因对比
├── data/unknown_soc_vit_ah/      接入点 episode NPZ 与 manifest（已内置，540 episodes）
├── docs/                         复现假设、窗口与数据说明、运行检查记录、代码复用
├── tests/test_pipeline.py        因果性、窗口对齐、形状与 checkpoint 检查
├── command.txt                   服务器命令
└── run/train/exp*/               训练产物（服务器训练后生成）
```

## 5. 环境

- 训练/测试：PyTorch（`torch>=2.0`）；数据准备另需 SciPy，绘图需 matplotlib。
- 服务器上可使用现成的 conda 环境（例如 `Transformer_LSTM_SOC`）。

## 6. 数据准备（已内置，一般无需重跑）

仓库已带 `data/unknown_soc_vit_ah/`：540 个冷启动 episode（train/val/test 各 180，共 5,628,996 点），manifest 已生成，可直接训练。口径：`source_mode=raw_mat`、`boundary_status=access_episode`、局部 Ah 从接入点归零；**test 分片 1,663,501 点与 A/B（E10）完全一致，即三方站在同一批接入点上**。

只有需要重新切分/改窗口/改接入比例时才需重跑（已有 manifest 会拒绝覆盖，需先移走旧目录或用 `--output`）：

```bash
python prepare_unknown_soc.py --config configs/tesla_unknown_soc_tgan.json
```

无 SciPy 环境时会回退到协作模型项目的 `data/processed`（旧 source_file 数据）重新构造 episode。

## 7. 小规模检查

```bash
python -m unittest discover -s tests -v
python main.py --smoke --config configs/tesla_unknown_soc_tgan.json
python test.py --run run/train/exp
```

`--smoke` 用 2 条截短序列、1 轮，只验证链路，不能作为精度结果。

## 8. 正式训练、测试、绘图

```bash
# 当前改进基线 w45_reg（45s/linear/lr 3e-4/dropout 0.1/wd 1e-4；同时间域 1.041、首出 44s）
python main.py --config configs/tesla_unknown_soc_tgan_w45_regonly.json --device cuda:0
# 45s 论文口径版（首出 44s，leakyrelu/原正则）
python main.py --config configs/tesla_unknown_soc_tgan.json --device cuda:0
# P1 改进版（120s 首出 119s 对标 B；linear、新正则）
python main.py --config configs/tesla_unknown_soc_tgan_w120.json --device cuda:0
# 选项 1–4（并行分支 exp/w45-opt*，均基于 w45_reg；各分支命令见 command.txt）
python test.py --run <RUN_DIR> --device cuda:0
python plot_results.py --test-dir <RUN_DIR>/test
python tools/summarize_predictions.py --test-dir <RUN_DIR>/test
```

`RUN_DIR` 以 `main.py` 打印的为准（例如 `run/train/exp`）。

## 9. 主要输出

- `config.json`、`environment.json`：参数、环境、数据校验值、`information_boundary`、`feature_set`、窗口秒数。
- `weights/best.pt`、`last.pt`：按验证 MSE 选择；`history.csv`：逐轮训练/验证 MSE。
- `test*/predictions.csv`：逐点 `case/source/temperature/kind/access_start_row/access_soc/source_row/elapsed_s/reference_soc/predicted_soc`，可直接与 A/B 做共同点对照（首次出值/早期误差）。
- `test*/metrics.json`（含 `first_valid_local_target=44`、`coverage_ratio`）、`metrics_by_case.csv`、`metrics_by_time.csv`、`summary_by_kind.csv`、`*.png`。
- 指标单位为百分点（pp），原始预测不裁剪。

## 10. 已知限制

1. **单种子**：seed 42 单次结果；选项验证后对最终配置补 3 seeds（42/7/2026）再下结论。
2. **局部 Ah 与标签同源**：参考 SOC 与库仑计量相关，局部 Ah 是其从接入点起的积分；收益部分来自对标签口径的复现，不等于超过标定良好的 BMS。
3. **窗口**：45 s 为改进基线——归因显示 120s 边际仅 +0.08pp 且单独加长有害（过拟合 train/val 差 8 倍），改进在 45s 窗口内进行；P1_w120（0.961、首出 119s）留作「只看 MAE」场景的备选。
4. **论文缺项已按假设处理**：lr、归一化、注意力 query、BN/捷径参数口径等，见 docs/复现假设.md。
5. **跨电芯划分**不等于独立车辆/批次验证；公开循环（UDDS/HWFET/LA92/US06）不在本包。
6. **共同点表待出**：C 的网格（44+20k / 118+20k s）与 A/B（177+20k s）错位、交集为 0，现有对比均为同时间域（elapsed≥178）近似；官方 K 表需 `eval_first_seconds` 网格对齐后重跑 test（见 docs/运行检查记录.md）。

## 11. 服务器命令

见 `command.txt`。
