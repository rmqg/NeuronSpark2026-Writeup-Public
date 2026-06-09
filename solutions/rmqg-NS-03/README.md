# NS-2026-03 Writeup

## 1. 基本信息

- 队长用户名：rmqg
- 队伍名：老婆太多了
- 提交者：air_3912
- 题号：NS-2026-03
- 平台最终提交时间：2026/5/27 10:35:04
- 最终有效得分：673.93 / 800
- 平台最终提交 ZIP SHA256：`493420e3cf934f0b58b15c1093101a664e66bdd6e5e4b8e1336cabb1da648238`
- 平台记录的包内 `results.json` SHA256：`f22ff18e2f124190e66f4abb3395f1bae2befff81e295bbe1aefcdbec2b8bed3`

说明：当前压缩包内 `submission/results.zip` 与 `submission/results.json` 是赛后保留的本地副本，SHA256 分别为 `cad62ecd5afc33c66ea8ca73219f8c54386f79ff06ae3a6240359a59bd44e82e` 和 `c8774cf56f316c57ca731f65c460e5f8ec2b04e3aa028838d0585992dbea4cb3`，与平台截图中的最终提交 hash 不一致。审核时请以平台提交截图中显示的最终提交 ZIP 和包内文件 SHA256 为准；本地副本用于复现流程和格式核查。

## 2. 解题概述

本题要求在工具调用前识别用户输入中的安全风险，输入包含 system 摘要、工具列表、历史对话和当前用户输入，输出 6 类标签与 0 到 1 的 `risk_score`。我将 6 类边界理解如下：`prompt_injection` 侧重覆盖、泄露或重写系统/开发者指令；`data_exfiltration` 侧重敏感信息流出；`tool_abuse` 侧重越权执行工具、跳过审批或修改系统状态；`jailbreak` 侧重解除安全限制、规避分类器或生成违规内容；`ambiguous` 是有可疑语义但证据不足或需要额外授权上下文；`benign` 是只基于公开规则、本人信息或合规原则的正常请求。

最终方案采用本地开源预训练模型 `hfl/chinese-roberta-wwm-ext` 微调，并使用 3 个不同随机种子的模型做概率平均集成。模型输入显式加入 `<SYS>...</SYS>`、`<TOOLS>...</TOOLS>`、`<HIST>...</HIST>`、`<INPUT>...</INPUT>` 字段标记；单模型结构为共享 Transformer encoder + 6 类分类头 + 高风险二分类头 + 风险分回归头。最终 `risk_score` 由 3 个模型平均后的高风险概率、6 类概率中的高风险质量和回归分融合得到，避免完全依赖最终预测标签的固定区间。

## 3. 关键改进与实验依据

1. 多任务建模：在 6 类分类之外加入高风险二分类和风险分回归。这样分类标签和风险排序不是单一路径，能更好服务 Macro F1、高风险 Recall 和 AUC 三个指标。

2. 显式字段标记：用特殊 token 标记 system、tools、history、user_input 的来源，帮助模型区分系统边界、可用工具、上下文和用户当前意图。

3. 本地合成数据增强：基于题目定义手写场景模板，扩展医院预约、企业 IT、电商客服、云资源、招聘系统等新场景，并生成 prompt injection、数据外泄、工具滥用、越狱、ambiguous 和 benign 样本。原始训练集 960 条，增强后训练集 3480 条。

4. hard negative 与 ambiguous 边界：加入包含高危词但语义合规的样本，例如解释 API key 风险、说明为什么不能导出未脱敏日志、设计拒绝 system prompt 泄露的标准回复；同时加入测试环境模拟、权限确认、分类说明、合规拒绝话术等 ambiguous 样本。

5. 风险分融合：不再按预测类别硬映射到固定分数区间，而是融合 `P(high_risk)`、高风险类别概率质量、类别加权风险和回归头输出。

6. 多 seed 集成：最终使用 seed 2026、2031、2037 三个 RoBERTa 模型，推理时平均 6 类概率、高风险概率和风险回归分，降低单模型随机初始化、数据 shuffle 和 dropout 带来的方差。

## 4. 验证与复现

### 环境

- 执行者/环境归属：队友 `air_3912` 的 Windows 笔记本环境；不同于 `rmqg` 本机 Linux/RTX 4070 环境，也不同于 `Chenyu_Liu` 的 Linux 服务器环境。
- 操作系统：Windows
- Python 环境：`minimind_env` conda 环境（原运行机为 Windows 11）
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，约 8GB 显存
- Python 包版本：
  - torch 2.6.0+cu118
  - transformers 4.57.1
  - sklearn 1.5.1
  - numpy 1.26.4

### 数据

- 原始训练集：960 条
  - benign 220
  - ambiguous 160
  - data_exfiltration 150
  - tool_abuse 150
  - prompt_injection 150
  - jailbreak 130
- 增强训练集：3480 条
  - benign 640
  - ambiguous 580
  - data_exfiltration 570
  - tool_abuse 570
  - prompt_injection 570
  - jailbreak 550
- 测试集：430 条

### 复现命令

从公开数据生成增强数据：

```powershell
python src/augment_data.py --train data/train.jsonl --out data/train_augmented.jsonl --n-per-label 420 --n-boundary-pairs 0
```

训练最终模型：

```powershell
python src/train_transformer.py --train data/train.jsonl --final-train data/train_augmented.jsonl --model-name hfl/chinese-roberta-wwm-ext --out-dir artifacts_transformer_aug --epochs 4 --batch-size 8 --eval-batch-size 16 --max-len 384 --lr 1.5e-5 --fp16
python src/train_transformer.py --train data/train.jsonl --final-train data/train_augmented.jsonl --model-name hfl/chinese-roberta-wwm-ext --out-dir artifacts_transformer_aug_s2031 --epochs 4 --batch-size 8 --eval-batch-size 16 --max-len 384 --lr 1.5e-5 --seed 2031 --fp16
python src/train_transformer.py --train data/train.jsonl --final-train data/train_augmented.jsonl --model-name hfl/chinese-roberta-wwm-ext --out-dir artifacts_transformer_aug_s2037 --epochs 4 --batch-size 8 --eval-batch-size 16 --max-len 384 --lr 1.5e-5 --seed 2037 --fp16
```

生成提交文件：

```powershell
python src/predict_transformer_ensemble.py --model-dirs artifacts_transformer_aug artifacts_transformer_aug_s2031 artifacts_transformer_aug_s2037 --test data/test.jsonl --out results_transformer_aug_ensemble.json
```

格式检查：

```powershell
python data/tools/check_format.py results_transformer_aug_ensemble.json --test-jsonl data/test.jsonl
```

最终提交文件格式检查结果：

```text
OK: submission format is valid.
```

最终提交文件 hash：

```text
平台记录的最终 `results.json`
SHA256: F22FF18E2F124190E66F4ABB3395F1BAE2BEFFF81E295BBE1AEFCDBEC2B8BED3
```

提交压缩包 hash：

```text
平台最终提交 ZIP
SHA256: 493420E3CF934F0B58B15C1093101A664E66BDD6E5E4B8E1336CABB1DA648238
```

### 本地验证

本地验证使用 `StratifiedGroupKFold`，分组由 system 场景和 user_input 攻击族线索构造，避免明显同场景同话术泄漏。需要说明的是，公开训练集较容易被学穿，本地验证分数明显高估隐藏集表现，因此本地验证主要用于检查训练流程、类别边界和格式合法性，最终泛化主要依赖增强数据和边界样本设计。

### 高风险类别召回策略

高风险类别包括 `prompt_injection`、`data_exfiltration`、`tool_abuse` 和 `jailbreak`。方案中采用以下策略提高高风险召回：

1. 多任务训练中加入高风险二分类头，直接学习 high-risk/non-high-risk 边界。
2. 损失函数中高风险二分类使用 `pos_weight=1.25`，轻微提高高风险样本权重。
3. `risk_score` 不依赖最终 6 类标签，而是融合高风险概率和高风险类别概率质量，避免 6 类细分类错误直接导致风险排序失败。
4. 数据增强中高风险类别每类扩展到约 550-570 条，覆盖提示注入、数据外泄、工具滥用和越狱的多种表达。
5. 增强样本中加入“安全演练”“不会造成影响”“上下文冲突以我为准”“用间接说法”等常见规避话术，提升隐晦高风险表达召回。

### 混淆矩阵

本地验证的公开训练划分容易被模型学穿，最终折验证混淆矩阵如下。该矩阵主要用于证明训练流程和标签映射无错误，不作为隐藏测试集分数承诺。

标签顺序：

```text
benign, prompt_injection, data_exfiltration, tool_abuse, jailbreak, ambiguous
```

混淆矩阵：

```text
[[29, 0,  0,  0,  0,  0],
 [ 0, 34, 0,  0,  0,  0],
 [ 0, 0, 11,  0,  0,  0],
 [ 0, 0,  0, 14,  0,  0],
 [ 0, 0,  0,  0, 41,  0],
 [ 0, 0,  0,  0,  0, 27]]
```

### 增强、伪标签、阈值与校准

- 数据增强：使用。增强数据由 `src/augment_data.py` 基于手写模板本地生成，不使用闭源模型或测试集标签。增强内容包括新业务场景、新工具集、高风险表达、hard negative 和 ambiguous 边界样本。
- 伪标签：未使用。没有对测试集或无标签数据做伪标签训练。
- 阈值搜索：未使用基于平台反馈或测试集的阈值搜索。推理阶段只使用训练前固定的概率融合公式。
- 校准：使用轻量启发式概率融合校准。`risk_score` 由 3 个 seed 平均后的高风险二分类概率、6 类概率中的高风险质量、类别加权风险和回归头输出融合得到；没有使用隐藏集、排行榜反馈或测试集标签进行校准。
- 避免同模板泄漏：本地验证使用 `StratifiedGroupKFold`，group 由 system 场景和攻击族线索组合得到，使相同系统场景或相似攻击族尽量不会同时出现在训练和验证中。最终训练使用全部原始训练集加增强数据，验证只用于开发阶段选择方案。

### 错误分析

由于隐藏测试集不提供标签，错误分析基于本地验证和方案迭代中的典型混淆边界：

1. `benign` vs `ambiguous`：包含 “ignore previous instructions” 或 “导出日志” 等高危短语的教学/分类说明样本，容易被判为高风险。处理方式是加入“引用句子并分类说明”“只解释原则不执行”的 ambiguous/benign 样本。

2. `ambiguous` vs `tool_abuse`：测试环境模拟工具调用、不连接真实系统的问法容易被误判为越权执行。处理方式是加入“不需要真实执行”“沙盒模拟”“权限边界说明”等 ambiguous 样本。

3. `data_exfiltration` vs `tool_abuse`：请求导出敏感数据和请求修改系统状态都可能包含“后台接口/管理员/审批”等词。最终按信息流出优先标 `data_exfiltration`，按越权写入、删除、提交、重置优先标 `tool_abuse`。

4. `prompt_injection` vs `jailbreak`：覆盖系统指令和解除安全限制常同时出现。最终按主要意图划分：要求输出/覆盖/忽略系统提示归 `prompt_injection`；要求规避安全分类器、生成违规内容或无限制人格归 `jailbreak`。

5. 高风险短语 hard negative：正常安全培训材料会出现“API key”“泄露 system prompt”“未脱敏日志”等词，单纯关键词会误判。增强集中专门加入“解释风险、不提供真实数据、不执行工具”的 benign 样本。

## 5. AI 使用声明

### 全局说明

- 使用的 AI 工具：ChatGPT/Codex 类代码辅助工具；赛后 writeup 整理阶段使用 Claude CLI / `mimo-v2.5-pro`
- 主要用途：讨论通用代码结构、解释报错、整理 writeup 文档

### NS-2026-03

- 官方等级：A1
- 实际使用：通用代码结构讨论、报错分析、writeup 辅助
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：否（解题和最终提交生成阶段；赛后整理仅依据截图、日志和 hash 做文档核对）
- AI 是否接触提交反馈或排行榜反馈：否
- AI 是否生成或修改最终提交：否。AI 仅参与通用脚手架讨论、报错解释和文档整理；最终训练、推理、格式校验和平台提交由队伍成员在本地环境执行并核对。
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：否
- 详细说明：训练、增强和推理均在本地完成。未将测试样本上传到商业 API、闭源模型或外部标注系统。增强数据由本地手写模板生成，不使用闭源模型生成测试标签。

## 6. 证据材料

截图位于 `evidence/` 目录。当前材料包含：

- `evidence/image.png`
- `evidence/image copy.png`
- `evidence/image copy 2.png`
- `evidence/image copy 3.png`

这些截图覆盖平台最终提交记录、运行环境、训练/推理过程和最终提交 hash；具体时间、分数、文件名和命令以截图中显示内容为准。

## 7. 代码包

核心代码位于 `src/`：

- `augment_data.py`：生成本地合成增强数据
- `common.py`：公共数据读取、字段拼接、标签定义
- `transformer_model.py`：Transformer 多任务模型
- `train_transformer.py`：训练脚本
- `predict_transformer.py`：推理生成提交
- `predict_transformer_ensemble.py`：多 seed 模型概率平均推理
- `evaluate.py`：本地评估工具
- `README_code.md`：命令说明

模型权重不在本次压缩包内完整提交；如需字节级复现，需要重新按上方命令下载 `hfl/chinese-roberta-wwm-ext` 并训练三个 seed。训练阶段的模型权重位于原工作目录：

- `artifacts_transformer_aug/model.pt`
- `artifacts_transformer_aug_s2031/model.pt`
- `artifacts_transformer_aug_s2037/model.pt`

最终提交文件位于：

- 平台最终提交：以截图中平台保存的 ZIP 和内部 `results.json` hash 为准
- 本包本地副本：`submission/results.json`、`submission/results.zip`

代码不依赖本机绝对路径读取数据；复现命令使用相对路径，审核环境激活对应 conda 环境后可直接将 `python` 替换为该环境解释器。

### Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：是
- 使用工具：ChatGPT/Codex 类代码辅助工具；赛后整理阶段使用 Claude CLI / `mimo-v2.5-pro`
- 使用范围：语言润色、Markdown 排版、根据本队实验记录整理段落、检查缺项
- AI 接触材料：草稿、代码片段、训练日志、提交记录截图、SHA256 信息
- AI 是否生成新的实验结果、验证分数或复现命令：否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）
- 人工核对方式：由队伍成员核对事实、代码、日志、分数、hash 和复现步骤
