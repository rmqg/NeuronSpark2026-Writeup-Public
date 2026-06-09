# NS-2026-07 Writeup

## 1. 基本信息

- 题号：`NS-2026-07`
- 题目：`触觉调度者：灵巧手接触丰富闭环仿真控制`
- 比赛：`NeuronSpark2026`
- 队长用户名：`rmqg`
- 队伍名：`老婆太多了`
- 提交者：`Chenyu_Liu`
- 评测节点：`zxdmatrix-standalone`
- 平台最终提交时间：`2026/5/27 21:47:44`
- 平台评测时间：`2026/5/28 01:33:05`
- 平台最终分数：`703.16`
- 平台原始评测分：`253.37`
- 平台最终截图：`evidence/7.png`

### 最终提交与 SHA256

- 最终提交版本：`v001`
- 平台最终提交文件：`submission/v001.zip`
- 提交 zip SHA256：`148fd436594555b9102121199cd96eff8e85d1527db09f2c391637bbfcd501ca`
- 包内 `agent.py` SHA256：`1390e1fd49685b07c2f165f7b56f3864706dd373135780977be7712a4e27ec1c`

说明：

- 最终哈希以 `submission/v001.zip` 和其内部 `agent.py` 为准
- 其他工作副本不是最终提交文件，不应在 writeup 中作为最终提交依据

## 2. 解题概述：任务理解与 v001 定位

本题要求提交一个以 `agent.py` 为入口的闭环控制包，在隐藏对象、隐藏环境和隐藏物理扰动下完成三类任务：

- `nonprehensile_relocation`
- `tool_use`
- `resource_sequence`

评测时，系统会调用：

- `Agent.reset(task_info)`
- `Agent.act(observation)`

如果实现了：

- `reset_batch(task_infos)`
- `act_batch(observations)`

则官方评测可以对多个 rollout 做 batched 调用，以更高效利用 GPU 资源。

`v001` 的定位不是冲榜版本，而是第一版严格合规、能完整打通
`check_format -> public_eval(valid) -> zip -> hash -> 平台提交`
整条链路的规则基线。

## 3. v001 方法概述

最终提交文件 `submission/agent.py` 是一个纯规则闭环控制器，不依赖任何模型权重或外部资产。

核心思路：

1. 用 `low_dim_state` 中的位置误差和角度误差作为主驱动
2. 用 `contact_summary` 的 `coverage / slip_risk / damage_risk` 做风险感知控制
3. 针对 `tool_use` 和 `resource_sequence` 先执行预算内 `tap`
4. 姿态偏差大时先 `pivot`
5. 否则按目标方向 `push`
6. 接近目标时 `finish`

## 4. 本地验证与线上结果

### 4.1 本地 public valid 结果

- `score`: `267.853424681 / 1500`
- `mean_score01`: `0.178568950`
- `mean_success_rate`: `0.067361111`
- `task_count`: `360`
- `action_error_count`: `0`

按任务类型拆分：

- `nonprehensile_relocation`: `0.160510`
- `tool_use`: `0.266952`
- `resource_sequence`: `0.175797`

### 4.2 线上最终结果

- 竞赛分 / 榜单分：`703.16`
- 原始评测分：`253.37`

### 4.3 线上线下差异分析

本地 public valid 为 `267.85`，线上原始评测分为 `253.37`。线上略低是合理的，因为本地 valid 只是公开 sanity split，隐藏评测包含更强的对象、环境和物理扰动分布偏移。

## 5. 关键改进与实验依据

### 5.1 建立第一版严格合规的大提交结构

- `v001.zip` 根目录只包含 `agent.py`
- 本地 `check_format` 通过

### 5.2 打通本地评测闭环

- 成功完成 `check_format -> public_eval(valid) -> zip -> sha256`

### 5.3 保留 batch 接口但不引入模型依赖

- 已实现 `reset_batch / act_batch`
- 不依赖任何模型资产

### 5.4 加入风险感知规则

- 接触不足或风险过高时先 `brace`
- 脆弱物体自动限力
- 障碍物场景做简单避障

## 6. 状态表示、控制方式与学习边界

- 使用的观测：`low_dim_state`、`contact_summary`、`scene_context`、`task_info.object`、`tool_goal`、`resource_constraint`
- 控制策略：`rule-based`
- 学习：`无`
- 搜索：`无`
- world model：`无`
- 模型文件：`无`

## 7. 训练数据边界与合规性

- `train_tasks`: `否`
- `weak demonstrations`: `否`
- `tactile probes`: `否`
- 外部公开数据：`否`
- 外部开源模型 / 预训练模型：`否`

## 8. 验证与复现：运行环境与复现

### 8.1 官方运行契约

- OS: `Ubuntu 24.04.2 LTS`
- Python: `CPython 3.12.3`
- GPU: `1 x NVIDIA GeForce RTX 4090 D`
- PyTorch: `2.11.0+cu128`
- MuJoCo: `3.3.7`
- NumPy: `2.4.6`
- SciPy: `1.17.1`
- 网络策略：`none`
- max batched rollouts: `64`

### 8.2 环境归属说明

- 本题提交者：`Chenyu_Liu`
- 本地准备环境：`conda` 环境 `ns2026`
- 线上隐藏评测环境：平台官方 Ubuntu 24.04.2 / RTX 4090 D 环境
- 该环境不同于 `rmqg` 本机 Linux/RTX 4070 环境，也不同于 `air_3912` 的 Windows/RTX 4060 环境
- 写入 README 的复现步骤按相对路径描述，不依赖选手本机绝对路径

### 8.3 复现命令

以下命令用于核对 `v001` 的公开流程闭环，即 `check_format -> public_eval(valid) -> zip`。  
隐藏评测由平台私有环境执行，无法在本地完整复现。

```bash
# 假设官方公开随题包解压为 ns2026_07/
# 本 writeup 压缩包中的最终提交副本位于 submission/agent.py
mkdir -p ns2026_07/v001
cp submission/agent.py ns2026_07/v001/agent.py

cd ns2026_07

# 1. 检查提交格式
python tools/check_format.py v001

# 2. 跑公开 valid 评测
python tools/run_public_eval.py v001 --tasks tasks/valid_tasks.jsonl

# 3. 重新打包最终提交副本
cd v001
zip -r ../v001.zip agent.py
```

## 9. 模型资产、容量与导出

- 模型容量：`0 MB`
- 是否包含 `model/` 或 `models/`：`否`
- 是否包含 `model_manifest.json`：`否`
- 是否有 checkpoint / export：`无`
- zip 大小：约 `1.6 KB`
- `agent.py` 大小：约 `4.4 KB`

## 10. AI 使用声明

- 官方等级：`A1`
- AI 工具：`Codex`
- 实际使用：`资料查询 / 接口约束整理 / 流程脚手架 / 规则基线讨论 / 文稿整理`
- AI 是否接触完整公开题面：`否（解题和最终提交生成阶段）`
- AI 是否接触正式隐藏评测输入：`否`
- AI 是否接触公开 valid/test 原始任务文件：`否（解题和最终提交生成阶段；赛后整理仅依据截图、日志和 hash 做文档核对）`
- AI 是否接触提交反馈或排行榜反馈：`解题阶段不依赖；赛后 writeup 整理阶段仅接触最终分数、SHA256 与提交截图用于一致性核对`
- AI 是否接触最终平台截图与 SHA256：`是（赛后 writeup 整理阶段）`
- AI 是否生成或修改最终提交：`否。AI 仅用于接口约束整理、流程脚手架和报错讨论；规则控制逻辑、最终 agent.py 与 v001.zip 由队员人工确认并本地打包`
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：`否`

### Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：`是`
- 使用工具：`Codex`；赛后整理阶段使用 `Claude CLI / mimo-v2.5-pro`
- 使用范围：语言润色、Markdown 排版、根据本队真实日志和截图整理段落、检查缺项
- AI 接触材料：草稿、代码片段、本地验证日志、提交记录截图、SHA256 信息
- AI 是否生成新的实验结果、验证分数或复现命令：`否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）`
- 人工核对方式：由队伍成员核对事实、代码、日志、分数、hash 和复现步骤

## 11. 最终提交信息小结

- 平台提交文件名称：`v001.zip`
- 平台提交时间：`2026/5/27 21:47:44`
- 最终竞赛分：`703.16`
- 原始评测分：`253.37`
- 答案 ZIP SHA256：`148fd436594555b9102121199cd96eff8e85d1527db09f2c391637bbfcd501ca`
- 包内 `agent.py` SHA256：`1390e1fd49685b07c2f165f7b56f3864706dd373135780977be7712a4e27ec1c`

## 12. 证据材料

- 平台最终提交截图：`evidence/7.png`
- 官方运行环境契约：`runtime/RUNTIME_ENVIRONMENT.md`、`evidence/environment_terminal.svg`
- 格式检查日志：`logs/v001_check_format.log`
- public valid 日志：`logs/v001_public_eval_valid.log`、`evidence/v001_valid_terminal.svg`
- 打包与 hash 日志：`logs/v001_zip.log`、`evidence/v001_sha256_terminal.svg`
