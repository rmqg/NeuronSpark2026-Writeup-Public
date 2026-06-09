# NS-2026-09 观测之环 Writeup

## 1. 基本信息

- 队长用户名：rmqg
- 队伍名：老婆太多了
- 题号：NS-2026-09
- 提交者/执行环境：rmqg 本机
- 平台最终提交时间：2026/5/26 01:30:31
- 最终有效得分：1312.01 / 1500
- 平台最终提交文件：NS-2026-09-answer.zip
- 答案 ZIP SHA256：`46f16e1e736ed268c56e6e398e7fe5a7c65ef53366dff418366b971e52c672b8`
- 包内 `results.json` SHA256：`eabe06b2ceb20de2cc5c448ac875fe576450da11bf8d411273302e6b04916ddc`

## 2. 解题概述

本题是网格世界隐变量动力学的反事实预测任务。每个 context 给出完整初始地图、若干 probe 轨迹和多个共享隐藏 profile 的 query，要求预测 query 执行后的终局网格、实体位置、事件向量、时序、顺序和 terminal。

最终方案是 `规则枚举 + Probe Profile 选择 + 校准后处理`。程序把地图拆成静态层和动态实体层，枚举门、钥匙、箱子、传送门、冰面、强制移动等隐藏规则参数；用 probe 终局给候选 profile 打分，为每个 context 选最高分 profile，再对 query rollout。最后用 probe 聚合得到 O 位置众数、稳定事件和 terminal 归一化。

## 3. 关键改进与实验依据

1. Profile 搜索框架：枚举 `wall_blocks`、`door_requires_key`、`push_box`、`portal_enabled`、`ice_mode`、`forced_move_limit` 等 12 个参数，用 probe 终局选择同一 context 的隐藏规则。
2. 冰面/强制移动规则：`--experimental-ice` 和 `--experimental-chain` 让 valid exact-grid 从约 1000 提升到 1022.27。
3. 同分偏好：`--candidate-order prefer_chain_any` 在 train/valid 均优，valid exact-grid 提升到 1050.16。
4. Probe 校准后处理：O 位置众数和稳定事件补全减少系统性错误；去掉事件校准或 terminal 归一化都会在 valid 上掉约 50 分。
5. 剪枝掉分规则：箭头规则、collision 校准等在 train/valid 上掉分，因此未进入最终 test 配置。

## 4. 验证与复现

### 4.1 环境

- 执行者/环境归属：rmqg 本机；不同于 air_3912 的 Windows/RTX 4060 环境，也不同于 Chenyu_Liu 的 Linux Xeon 服务器环境。
- 操作系统：Linux (Arch Linux)
- Python：3.10+；复核环境 Python 3.13.12
- CPU：AMD Ryzen 9 7940HX with Radeon Graphics
- 依赖：仅 Python 标准库
- 并行：默认 16 workers

### 4.2 复现命令

```bash
python -B src/ns09_starter.py --data-dir data make-profile-baseline \
  --split valid \
  --out submission/valid_results.json \
  --workers 16 \
  --experimental-ice \
  --experimental-chain \
  --candidate-order prefer_chain_any

python -B src/ns09_score.py \
  --data-dir data \
  --split valid \
  --pred submission/valid_results.json

python -B src/ns09_starter.py --data-dir data make-profile-baseline \
  --out submission/results.json \
  --workers 16 \
  --experimental-ice \
  --experimental-chain \
  --candidate-order prefer_chain_any

python data/check_format.py \
  submission/results.json \
  --tasks data/test.jsonl

cd submission
zip -j NS-2026-09-answer.zip results.json
```

### 4.3 本地验证

| 数据集 | exact-grid local | official-like local | A 位置命中 |
| --- | ---: | ---: | ---: |
| train | 1096.09 | 1329.40 | 1136/1440 |
| valid | 1050.16 | 1281.55 | 237/320 |
| hidden test | - | 1312.01 | - |

valid 每项指标：dynamic grid 85.6%，entity 89.1%，event vector 86.9%，timeline 77.5%，event order 77.5%，terminal 91.9%。

## 5. AI 使用声明

- 官方等级：A1
- 实际使用：资料查询 / 代码辅助 / 规则迭代记录整理 / 指导文稿整理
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
- 验证日志：`evidence/runtime.png`
- SHA256：`evidence/sha256.png`

## 7. 目录结构

```text
rmqg-NS-09/
├── README.md
├── requirements.txt
├── src/
├── data/
├── evidence/
├── docs/
└── submission/
```
