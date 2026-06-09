# NS-2026-08 Writeup

## 1. 基本信息

- **队长用户名**：rmqg
- **队伍名**：老婆太多了
- **题号**：NS-2026-08
- **提交者**：air_3912
- **平台提交编号**：6a146733b4688a18a1af3437
- **平台提交时间**：2026/5/25 23:13:55
- **平台评测时间**：2026/5/25 23:14:07
- **最终有效得分**：1154.19 / 1500

## 2. 解题概述

本题是黑箱遥测闭环处置任务。评测器逐分钟调用 `Agent.act(observation)`，要求根据缺失、延迟、丢包的 bucket 化 telemetry 选择一个运维动作，目标是在降低 SLO 损失的同时控制资源成本、动作成本、冷却阻断、副作用和错误干预。

最终方案是一个单文件规则 agent，不依赖外部模型、权重、缓存或网络。核心思路是维护每个服务的异常 belief 分数，结合服务角色、拓扑信息、动作冷却和诊断探针返回的 `action_hint`，在低风险兜底动作与高收益根因动作之间做分层决策。本地 proxy 上官方示例分数为 public 392.9409、valid 477.2683；最终版本为 public 1224.5013、valid 1151.2472。

## 3. 关键改进与实验依据

1. 服务级异常 belief：对 `latency_bucket`、`error_bucket`、`saturation_bucket`、`queue_bucket` 加权求分，并对历史分数做衰减保留，用于抵抗 telemetry 缺失和 stale。相对官方示例只取当前最差服务，该策略能更稳定地选择 probe 和兜底动作。

2. 诊断探针驱动动作：当 `global_health_bucket >= 3` 且存在高异常服务时发起 `DIAGNOSTIC_PROBE`，之后根据 `action_hint` 映射到 `ROLLBACK_RELEASE`、`ROLLBACK_CONFIG`、`RESTART`、`REBUILD_INDEX`、`DRAIN_QUEUE`、`WARM_CACHE`、`CIRCUIT_BREAK`、`SET_TIMEOUT` 等动作。该改动是主要提升来源，valid 从示例 477.2683 提升到 1151.2472。

3. 角色化兜底策略：队列高时优先 `DRAIN_QUEUE svc_08` 和扩 worker，缓存异常时 `WARM_CACHE svc_07`，存储延迟高时 `REBUILD_INDEX`，全局或流量压力高时优先扩 `svc_00`。这些规则来自公开 checker、public/valid proxy 和轨迹观察。

4. 冷却和去重控制：在 agent 内维护 `(action_type, target)` 的最近执行时间和一次性动作集合，避免同目标同动作在冷却期内重复提交，减少 cooldown penalty 和无效动作成本。

5. 风险消融：尝试过收紧高风险动作和限制 probe 数量，public 从 1224.5013 降到 1047.2611，valid 从 1151.2472 降到 1072.7668，因此保留当前更积极的探针与角色动作组合。

## 4. 验证与复现

### 4.1 运行环境

- 执行者/环境归属：队友 `air_3912` 的 Windows 笔记本环境；不同于 `rmqg` 本机 Linux/RTX 4070 环境，也不同于 `Chenyu_Liu` 的 Linux 服务器环境。
- OS：Windows 11，本地 PowerShell
- Python：3.12
- 关键依赖：最终 `agent.py` 只使用 Python 标准库；本地验证使用题目提供的 checker
- 硬件：本地 CPU 验证；机器上有 NVIDIA GeForce RTX 4060 Laptop GPU（截图中可见），但本题未使用 GPU 训练
- 随机种子：无随机过程，策略确定性执行

### 4.2 复现命令

从公开数据目录（包含 `data/`、`tools/`、`checker/` 的题目根目录）执行，不依赖选手本机绝对路径：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python tools/check_format.py ..\submission
python tools/run_public_eval.py ..\submission --tasks public_tasks.jsonl
python checker/checker.py --tasks valid_tasks.jsonl --submission ..\submission
```

### 4.3 本地验证结果

```txt
check_format: OK
public score: 1224.501283308
valid score: 1151.247161622
```

### 4.4 最终提交文件

```txt
submission/agent.py
SHA256: 1757D85163B044121E53BD1E9B64C26548078D0902B115941EDC551D53380E81
```

从公开数据复现提交：无需训练。使用 `submission/agent.py` 作为最终单文件提交即可。正式 zip 根目录只包含 `agent.py`。

### 4.5 数据版本

- 公开数据版本：`NS-2026-08-r20260525-07-score-calibrated`
- 使用文件：`public_tasks.jsonl`、`valid_tasks.jsonl`、`train_traces.jsonl`、`test_tasks.jsonl`、`checker/aiops_world.py`
- 未使用额外外部数据、预训练模型权重或第三方标注

### 4.6 预计运行时间与资源消耗

无需训练。本地 public/valid proxy 验证约数分钟。最终 agent 为确定性规则策略，无 GPU 需求。

## 5. AI 使用声明

### 5.1 全局说明

- 本队使用的 AI 工具：ChatGPT/Codex 类代码辅助工具；赛后 writeup 整理阶段使用 Claude CLI / `mimo-v2.5-pro`
- 主要用途：分析官方 checker、讨论规则实现脚手架、运行本地验证命令、整理 Writeup

### 5.2 逐题声明

#### NS-2026-08

- 官方等级：A1
- 实际使用：代码辅助、规则策略设计辅助、本地实验辅助、Writeup 整理
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：否（解题和最终提交生成阶段；赛后整理仅依据截图、日志和 hash 做文档核对）
- AI 是否接触提交反馈或排行榜反馈：解题阶段否；赛后 writeup 整理时仅接触最终分数、提交截图和 SHA256，用于一致性核对
- AI 是否生成或修改最终提交：否。AI 仅用于接口约束整理、通用实现讨论和报错分析；最终策略、参数、格式校验和 `agent.py` 提交文件由队伍成员本地确认。
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题、最终提交生成或正式评测运行：否；正式提交文件不联网、不调用外部 API、不依赖远程模型
- 详细说明：AI 只基于公开数据、公开 checker 和本地验证结果辅助实现。最终提交为单文件确定性规则策略，无模型权重、checkpoint、预计算 rollout、外部数据或在线调用。

AI 使用边界：

- 未使用正式隐藏 judge 的私有状态、隐藏 root cause、隐藏 telemetry replay 或平台内部网络。
- 未根据排行榜反馈或正式提交反馈自动调参。
- 未使用外部预训练模型、外部数据集或第三方开源项目代码。

### 5.3 Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：是
- 使用工具：ChatGPT/Codex 类代码辅助工具、Claude CLI / `mimo-v2.5-pro`
- 使用范围：语言润色、Markdown 排版、根据本队实验记录整理段落
- AI 接触材料：草稿、代码片段、本地验证日志、提交记录截图
- AI 是否生成新的实验结果、验证分数或复现命令：否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）
- 人工核对方式：由队伍成员逐项核对事实、代码、日志、分数和复现命令，确认与本地实验结果一致
- 其他说明：无

## 6. 最终提交与 SHA256

- **平台提交文件名称**：agent.zip（平台内为 NS-2026-08 提交包）
- **平台提交编号**：6a146733b4688a18a1af3437
- **平台提交时间**：2026/5/25 23:13:55
- **最终有效得分**：1154.19 / 1500
- **答案 ZIP SHA256**（平台提交文件 — 公告要求必须写明的主 hash）：

```text
f47f88e64452b65438f2a9c8c26504c60185bfb5984ba7ca6d13d4d3d465a972
```

- **agent.py SHA256**（提交包内部关键文件 — 公告建议写明）：

```text
1757D85163B044121E53BD1E9B64C26548078D0902B115941EDC551D53380E81
```

## 7. 证据截图

证据截图位于 `evidence/` 目录（公告第六节推荐结构使用 `evidence/` 存放提交记录、分数、环境、hash 等截图）。截图保留系统时间、命令、分数和输出文件名。AI 原始回答截图不能替代选手自己的实验日志、复现命令和结果验证。

### 必交截图（4 类）

| 序号 | 截图内容 | 文件路径 | 要求 |
|---|---|---|---|
| 1 | 平台最终提交记录 | `evidence/01_platform_submission.png` | 显示队伍名、题号、提交时间、分数 |
| 2 | 运行环境与提交包 hash | `evidence/02_environment_and_hash.png` | 显示 nvidia-smi 环境和 `agent.zip` SHA256 |
| 3 | public proxy 验证日志 | `evidence/03_public_eval_log.png` | 显示 public score=1224.501283308 |
| 4 | valid proxy 验证日志 | `evidence/04_valid_eval_log.png` | 显示 valid score=1151.247161622 |

### 选交截图

| 序号 | 截图内容 | 文件路径 | 说明 |
|---|---|---|---|
| 5 | 完整验证日志 | `evidence/05_full_log.png` | check_format + public/valid 完整终端输出（可选） |

## 8. 代码包

代码位于 `src/` 目录，最终提交副本位于 `submission/` 目录。

- `src/agent.py`：最终 agent 源码（也是训练/推理/生成提交脚本，本题三者合一）
- `src/README.md`：复现步骤说明
- `src/requirements.txt`：依赖清单（仅 Python 标准库）
- `submission/agent.py`：最终平台提交文件副本

最终提交 `agent.py` 不依赖第三方包，不需要模型权重、checkpoint、缓存表、预计算动作表或外部网络。

**本题不适用的目录说明**（公告第九节要求：若不需要应在 README 中说明，不可提交空目录）：

- `configs/`：不适用。本题为单文件确定性规则 agent，无配置文件。
- `logs/`：不适用。本题无训练过程，验证日志已在 `evidence/` 截图和 4.3 节中体现。
- `models/`：不适用。本题不使用模型权重，无需提交模型文件。

---

## 附录 A：目录结构

```text
rmqg-NS-08/
├── README.md              # 本题 Writeup 主文档
├── src/                   # 本题可复现代码
│   ├── agent.py            # 最终 agent 源码
│   ├── README.md           # 复现步骤说明
│   └── requirements.txt   # 依赖清单
├── evidence/              # 平台提交记录、环境、hash 等截图
│   ├── 01_platform_submission.png
│   ├── 02_environment_and_hash.png
│   ├── 03_public_eval_log.png
│   ├── 04_valid_eval_log.png
│   └── 05_full_log.png     # 选交
└── submission/            # 本题最终提交文件副本
    └── agent.py
```

压缩包命名为 `rmqg-NS-08.zip`，压缩包内顶层目录为 `rmqg-NS-08/`。

## 附录 B：NS-2026-08 专项披露

### 状态表示和 belief 更新

- `task_info` 中使用 `services` 的 alias、role、base/max replicas、dependencies，构建服务表、角色表和父子依赖表。
- `observation` 中使用 `time`、`traffic_bucket`、`global_health_bucket`、`health`、`probe_results`。
- 服务异常分数使用 `latency_bucket`、`error_bucket`、`saturation_bucket`、`queue_bucket` 加权，`stale_steps` 和 `missing_fields` 降权。
- belief 更新公式为当前分数和历史分数的衰减融合，并取较大值保留事故持续性信号。

### 轨迹建模、世界模型和调参

- 没有训练统计模型或拟合神经网络 surrogate。
- 使用公开 `checker/aiops_world.py`、`public_tasks.jsonl`、`valid_tasks.jsonl` 和 `train_traces.jsonl` 理解动作收益、冷却、probe 字段、服务角色和 proxy 行为。
- 参数通过本地 public/valid proxy 手工调参和消融选择。

### 诊断探针策略

- 当全局健康桶较高且存在异常服务时，对异常分数靠前服务发起 probe。
- probe 结果要求 `confidence_bucket >= 2` 且 `pressure_bucket >= 1` 才采用。
- `action_hint` 映射为具体动作：`rollback_release`、`rollback_config`、`restart_scale`、`storage_index`、`queue_drain`、`cache_warm`、`timeout_circuit`、`scale_throttle`。
- 失败样例：在 valid 低分任务中，probe 或角色启发式可能触发错误队列、缓存或索引动作，带来 wrong_action_penalty；收紧后虽然误伤下降，但恢复效率损失更大。

### 动作搜索、规则控制和风险权衡

- 未做在线搜索或 rollout，采用固定优先级规则。
- 优先级为：probe hint 动作、队列处置、缓存/存储角色处置、探针、全局扩容、饱和扩容、超时/重启兜底、后期限流、NOOP。
- 高风险动作使用 once 标记，避免重复回滚、重启、索引维护。
- `SCALE` 按 base replicas 加固定 extra，限制到 max replicas，避免非法动作。
- 冷却表按题目 checker 中动作冷却近似配置，避免提交被 cooldown blocked。

### 训练/调参预算

- 无模型训练。
- 调参时间约 1 小时，主要为阅读 checker、实现规则、跑 public/valid 和一次消融。
- 预算-分数曲线：
  - 官方示例：public 392.9409，valid 477.2683
  - 第一版 probe+角色规则：public 1224.5013，valid 1151.2472
  - 收紧高风险动作消融：public 1047.2611，valid 1072.7668
  - 最终选择：public 1224.5013，valid 1151.2472

### 依赖与资源

- 最终 agent 只使用 Python 标准库。
- 本地验证依赖题目官方 checker。
- 未使用 GPU、深度学习框架、外部服务或网络。

### 数据与泄漏排查

- 只使用题目公开数据和公开 checker。
- 未使用隐藏标签、正式 hidden world、平台私有 replay 或外部数据。
- `test_tasks.jsonl` 只包含 public view；策略没有硬编码 test task id 或预计算动作表。
