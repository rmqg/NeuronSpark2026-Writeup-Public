# NS-2026-06 标注净化师 Writeup

## 1. 基本信息

- 队长用户名：rmqg
- 队伍名：老婆太多了
- 题号：NS-2026-06
- 提交者/执行环境：rmqg 本机
- 平台最终提交时间：2026/5/25 17:41:27
- 最终有效得分：1046.49 / 1200
- 平台最终提交文件：NS-2026-06-answer.zip
- 答案 ZIP SHA256：`0d766be00981c23a19e8a3e3a72b7944db935689dd38660aa4c088b78dbac14e`
- 包内 `results.csv` SHA256：`9ea1c8b8fc558fc234bf86dc47c0b11cbbeae1eb84e1cfecc7a96446e486d501`

## 2. 解题概述

本题是带噪弱标签的 6 类文本特征分类任务。`train.csv` 提供弱标签，`trusted_valid.csv` 提供可信标签，测试集要求输出每条样本的类别。评分为 `900 * macro_f1 + 200 * priority_recall + 100`，其中 `computer_hardware`、`medical_health`、`space_science` 是高优先级类别。

最终方案是轻量 GLC 风格 baseline：先用弱标签训练模型估计样本可信度，过滤最可疑 4% 样本；再把可信集以较低权重加入最终训练；最终使用 LogisticRegression + ExtraTrees 概率平均，并在可信集交叉验证中调类别偏置。

## 3. 关键改进与实验依据

1. 降低样本过滤比例：默认 `drop_ratio=0.16` 本地 score_like 约 1015.93；最终用 `drop_ratio=0.04`，seed=260606 的 OOF score_like=1048.06，更接近隐藏得分。
2. 降低可信集训练权重：`trusted_weight=5.0` 容易过拟合小可信集；`trusted_weight=0.25` 在本地搜索中更稳定。
3. 正则化调优：最终使用 `weak_c=0.75, final_c=1.0`，比默认更强正则化，降低弱标签噪声放大。
4. 样本权重下限：`conf_weight_min=0.20, consistency_weight_min=0.10` 对低置信/不一致样本更激进降权，seed mean 中提升明显。
5. 类别偏置搜索：`--tune-bias` 专门照顾评分公式中的高优先级类别召回。

## 4. 验证与复现

### 4.1 环境

- 执行者/环境归属：rmqg 本机；不同于 air_3912 的 Windows/RTX 4060 环境，也不同于 Chenyu_Liu 的 Linux Xeon 服务器环境。
- 操作系统：Linux (Arch Linux)
- Python：3.10+；复核环境 Python 3.13.12
- CPU：AMD Ryzen 9 7940HX with Radeon Graphics
- 训练设备：CPU
- 关键依赖：numpy、pandas、scikit-learn

### 4.2 复现命令

```bash
pip install -r requirements.txt

python -B src/baseline_beginner.py \
  --data-dir data \
  --mode cv \
  --seed 260606 \
  --folds 5 \
  --tune-bias \
  --drop-ratio 0.04 \
  --trusted-weight 0.25 \
  --weak-c 0.75 \
  --final-c 1.0 \
  --conf-weight-min 0.20 \
  --consistency-weight-min 0.10

python -B src/baseline_beginner.py \
  --data-dir data \
  --mode predict \
  --out submission/results.csv \
  --seed 260606 \
  --tune-bias \
  --drop-ratio 0.04 \
  --trusted-weight 0.25 \
  --weak-c 0.75 \
  --final-c 1.0 \
  --conf-weight-min 0.20 \
  --consistency-weight-min 0.10

python data/check_format.py \
  submission/results.csv \
  --test-csv data/test.csv \
  --label-map data/label_map.json

cd submission
zip -j NS-2026-06-answer.zip results.csv
```

### 4.3 本地验证

最终复现参数的 5 折 OOF：

| 指标 | 值 |
| --- | ---: |
| macro_f1 | 0.86119 |
| priority_recall | 0.86493 |
| score_like | 1048.06 |

隐藏测试得分 1046.49，与本地 OOF 接近。`src/glc_adjusted.py` 是赛后实验代码，未用于最终提交。

## 5. AI 使用声明

- 官方等级：A1
- 实际使用：资料查询 / 算法概念解释 / 指导文稿整理
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：否（解题和最终提交生成阶段；赛后本地复现脚本读取公开 test 文件做格式和 SHA256 复核，未用于生成新的平台提交）
- AI 是否接触提交反馈或排行榜反馈：解题阶段否；赛后整理时接触最终分数、SHA256 和提交截图用于一致性核对
- AI 是否生成或修改最终提交：否
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：否
- 详细记录：见 `docs/A1_compliance_log.md`

### Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：是
- 使用工具：Codex；赛后整理阶段使用 Claude CLI / `mimo-v2.5-pro`
- 使用范围：Markdown 排版、根据本队实验记录整理段落、检查缺项
- AI 接触材料：草稿、代码片段、运行日志、提交截图、SHA256 信息
- AI 是否生成新的实验结果、验证分数或复现命令：否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）
- 人工核对方式：rmqg 核对代码、日志、分数、hash 和复现命令

## 6. 证据材料

- 平台提交记录：`evidence/platform_submission_06_09.png`
- 运行环境：`evidence/environment_lscpu.png`
- 训练/验证日志：`evidence/runtime_1.png`、`evidence/runtime_2.png`
- SHA256：`evidence/sha256.png`

## 7. 目录结构

```text
rmqg-NS-06/
├── README.md
├── requirements.txt
├── src/
├── data/
├── evidence/
├── docs/
└── submission/
```
