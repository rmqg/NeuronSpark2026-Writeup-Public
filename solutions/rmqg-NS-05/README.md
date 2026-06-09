# NS-2026-05 声场巡检员：校园声景事件检测 Writeup

## 1. 基本信息

- **队长用户名**：rmqg
- **队伍名**：老婆太多了
- **题号**：NS-2026-05
- **平台提交编号**：6a15bd098800611446315357
- **平台提交时间**：2026-05-26 23:32:26
- **最终有效得分**：1200.00（gold-band 满分）

## 2. 解题概述

本题是 6 秒短音频多标签事件检测任务。每个测试样本需要输出 `footsteps`、`keyboard`、`door`、`alarm`、`vehicle`、`rain`、`applause`、`glass_break`、`ambient` 中的一个或多个标签，其中 `ambient` 表示无明显目标事件，不能与其他标签共存。评分关注宏平均 F1、样本级 F1、稀有/高优先级事件召回和隐藏高难样本表现，因此方案不能只优化常见类别，也要保证 `door`、`alarm`、`vehicle`、`glass_break` 的召回。

最终方案采用本地开源可复现流程：官方轻量音频特征 + librosa 手工时频统计特征 + 冻结 AST 开源预训练音频模型 embedding，融合 Logistic Regression、ExtraTrees、RandomForest 和 LightGBM 的多标签概率，再基于 OOF 预测搜索逐类阈值并做规则后处理。预期达到 gold-band 满分（1200.00），实际线上得分与预期一致。

## 3. 关键改进与实验依据

1. **AST 冻结 embedding**
   仅使用官方特征 + librosa 特征时，OOF 指标约为 `macro_f1=0.7878`、`sample_f1=0.7971`、`rare_recall=0.8840`。加入 AST 768 维 embedding 后提升到 `macro_f1=0.9043`、`sample_f1=0.9167`、`rare_recall=0.9631`。该改进是最终达到 gold-band 的主要来源。

2. **分段 librosa 特征**
   全局统计会削弱短促事件，分段特征保留粗粒度时间分布，提升 `door`、`keyboard`、`glass_break` 等瞬态类别的可分性。加入分段特征后稀有事件召回从约 `0.8492` 提升到约 `0.8840`。

3. **多模型概率融合**
   Logistic Regression 对高维 embedding 较稳定，树模型对手工统计特征和非线性边界更有效，LightGBM 对中小规模表格特征表现最好。多模型平均比单一模型更稳，尤其降低了 `ambient` 与事件类之间的边界错误。

4. **稀有类召回导向阈值搜索**
   单一 0.5 阈值会漏掉高优先级事件。逐类阈值搜索并提高 `rare_recall` 权重后，`door`、`alarm`、`vehicle`、`glass_break` 的召回显著提高。

## 4. 验证与复现

### 4.1 方法 Pipeline

#### 音频预处理

- 输入音频：官方提供的 6 秒、16 kHz、mono、16-bit PCM WAV。
- librosa 特征提取时统一 `sr=16000`、`mono=True`。
- AST embedding 提取时使用 HuggingFace `ASTFeatureExtractor`，采样率 16 kHz。
- 未使用测试集标签、人工标注、闭源音频理解 API、音乐识别或音频指纹服务。

#### 特征提取

特征来源分为四类：

1. **官方预提取特征**
   使用 `features/train_audio_features.csv` 和 `features/test_audio_features.csv` 中的 RMS、mean_abs、ZCR、centroid、频带统计等轻量特征。

2. **librosa 全局统计特征**
   从原始 WAV 提取 RMS、ZCR、spectral centroid、bandwidth、rolloff、flatness、spectral contrast、MFCC、Delta MFCC、log-mel、onset strength、tempo 等特征，并对时间帧取 mean/std/min/max/q25/q75。

3. **librosa 分段局部特征**
   将 6 秒音频均分为 6 个约 1 秒片段，每段提取 RMS、ZCR、spectral centroid、MFCC、log-mel 的统计量。该部分用于缓解短促事件在全局统计中被平滑的问题，主要帮助 `keyboard`、`door`、`glass_break` 等瞬态类别。

4. **AST 预训练模型 embedding**
   使用开源模型 `MIT/ast-finetuned-audioset-10-10-0.4593`，加载 `ASTModel` 后冻结参数，不微调，取最后一层 CLS token 的 768 维 embedding。该模型权重来自 HuggingFace Hub，原模型为 AudioSet 微调 AST，参数量约 87M。推理在本地 NVIDIA GeForce RTX 4060 Laptop GPU 上完成。

此外，将 `site` 和 `device` 两个元数据字段 one-hot 编码后并入特征矩阵。

#### 模型训练

模型采用多标签二分类概率融合。每个模型输出 9 个标签概率：

- `MultiOutputClassifier(StandardScaler + LogisticRegression)`
- `ExtraTreesClassifier`
- `RandomForestClassifier`
- `MultiOutputClassifier(LGBMClassifier)`

所有模型使用固定随机种子 `20260526`。训练时做 5 折 OOF 验证。由于训练集中完整标签集合共有 37 种，且部分组合样本数不足 5，最终代码优先尝试按完整标签集合 `StratifiedKFold`，当最小组合数不足折数时退回 `KFold`。本次数据触发退回 `KFold(n_splits=5, shuffle=True, random_state=20260526)`。这种划分用于阈值校准和误差分析；最终推理时对每折模型的测试集概率取平均。

#### 阈值选择

不使用固定 0.5 阈值。基于 OOF 概率对每个类别独立搜索阈值，搜索范围为 `0.15` 到 `0.85`，步长 `0.02`。优化目标为：

```text
macro_f1 + sample_f1 + 1.2 * rare_recall
```

其中 `rare_recall` 为 `door`、`alarm`、`vehicle`、`glass_break` 四个稀有/高优先级事件召回的平均值。使用 1.2 权重是因为题目单独给稀有/高优先级事件召回 250 分，漏检代价高于少量误报。

最终 OOF 阈值：

| label | threshold |
|---|---:|
| footsteps | 0.39 |
| keyboard | 0.43 |
| door | 0.27 |
| alarm | 0.33 |
| vehicle | 0.21 |
| rain | 0.41 |
| applause | 0.35 |
| glass_break | 0.33 |
| ambient | 0.27 |

#### 后处理

- 若 `ambient` 与其他事件同时超过阈值，移除 `ambient`。
- 若没有任何类别超过阈值，选择概率最高的类别。
- 若最终为 `ambient`，只保留 `ambient`。
- 非 ambient 样本最多保留 3 个概率最高标签，减少多标签过度误报。

### 4.2 验证结果与失败案例

#### OOF 总体指标

5 折 OOF 验证结果：

```text
macro_f1:    0.9042717502055901
sample_f1:   0.9166666666666666
rare_recall: 0.9631259279774131
```

#### 每类 Precision / Recall / F1

| label | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| footsteps | 0.878 | 0.796 | 0.835 | 108 |
| keyboard | 0.944 | 0.667 | 0.782 | 102 |
| door | 0.848 | 0.950 | 0.896 | 100 |
| alarm | 0.980 | 0.990 | 0.985 | 99 |
| vehicle | 0.715 | 0.942 | 0.813 | 104 |
| rain | 0.944 | 0.910 | 0.927 | 111 |
| applause | 0.990 | 0.990 | 0.990 | 100 |
| glass_break | 1.000 | 0.970 | 0.985 | 101 |
| ambient | 0.915 | 0.938 | 0.926 | 80 |

#### 失败案例

已在 `screenshots/failure_cases/` 生成 5 个 OOF 失败案例的波形与 log-mel 频谱图，索引文件为 `screenshots/failure_cases/failure_cases.csv`。

| id | true | pred | site | device |
|---|---|---|---|---|
| ns05_tr_247ca75a3da8 | keyboard | ambient | classroom | phone_a |
| ns05_tr_d1ed41dc0029 | ambient | vehicle | walkway | recorder_c |
| ns05_tr_4f1e9d798f4e | keyboard | ambient | classroom | phone_a |
| ns05_tr_6574d41b0bc3 | keyboard | ambient | walkway | recorder_c |
| ns05_tr_ca8ddc176a08 | footsteps | keyboard | walkway | phone_a |

错误主要集中在弱键盘声被判为 ambient、低频环境噪声被判为 vehicle、以及 `keyboard` 与 `footsteps` 的短促瞬态混淆。

### 4.3 运行环境

**执行者/环境归属**：队友 `air_3912` 的 Windows 笔记本环境；不同于 `rmqg` 本机 Linux/RTX 4070 环境，也不同于 `Chenyu_Liu` 的 Linux Xeon 服务器环境。

**操作系统**：Windows 11

**硬件环境**：
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，8GB VRAM
- Driver：595.79
- CUDA：13.2

**AST embedding 提取环境**：
```text
Python 3.10.19
torch 2.6.0+cu124
CUDA runtime 12.4
transformers 5.9.0
librosa 0.11.0
pandas 2.3.3
numpy 2.2.6
soundfile 0.13.1
```

**特征融合与训练环境**：
```text
Python 3.13.11
pandas 3.0.3
numpy 2.4.4
scikit-learn 1.8.0
lightgbm 4.6.0
librosa 0.11.0
transformers 5.9.0
soundfile 0.13.1
```

### 4.4 数据版本

使用比赛官方提供的公开数据：`data/train.csv`、`data/test.csv`、`data/audio/`、`data/features/`。数据版本以比赛平台最终发布的为准，未使用任何外部音频数据集。

### 4.5 复现命令

代码从公开数据目录 `data/` 生成最终提交，不依赖绝对路径。运行时请在包含 `data/train.csv`、`data/test.csv`、`data/audio/`、`data/features/` 的题目根目录执行。

1. 安装依赖：

```powershell
pip install -r src\requirements.txt
```

2. 提取 librosa 特征：

```powershell
python src\extract_librosa_features.py --csv data\train.csv --data-root data --output data\features\train_librosa_features.csv
python src\extract_librosa_features.py --csv data\test.csv --data-root data --output data\features\test_librosa_features.csv
```

3. 提取 AST embedding。若有 CUDA 环境，推荐使用 GPU 环境：

```powershell
conda run -n transformer python src\extract_ast_embeddings.py --csv data\train.csv --data-root data --output data\features\train_ast_features.csv --batch-size 16
conda run -n transformer python src\extract_ast_embeddings.py --csv data\test.csv --data-root data --output data\features\test_ast_features.csv --batch-size 16
```

没有名为 `transformer` 的环境时，可在任意安装了 CUDA 版 PyTorch、transformers、librosa 的环境中运行同一脚本。

4. 训练、OOF 阈值搜索并生成提交：

```powershell
python src\train_submit.py --data-root data --output results.csv
```

5. 格式校验与压缩：

```powershell
python data\tools\check_format.py results.csv --test-csv data\test.csv --label-map data\label_map.json
Compress-Archive -Path results.csv -DestinationPath results.zip -Force
Get-FileHash results.csv -Algorithm SHA256
Get-FileHash results.zip -Algorithm SHA256
```

6. 生成失败案例图：

```powershell
python src\make_failure_figures.py
```

### 4.6 预计运行时间与资源消耗

| 步骤 | 预计时间 | 资源 |
|---|---|---|
| librosa 特征提取（train + test） | ~15 分钟 | CPU |
| AST embedding 提取（train + test） | ~10 分钟 | GPU (RTX 4060 8GB) |
| 训练 + 阈值搜索 + 生成提交 | ~3 分钟 | CPU |
| 格式校验与压缩 | <1 分钟 | CPU |

总计约 30 分钟（含 GPU 推理）。AST embedding 若使用 CPU 推理，embedding 提取时间将显著增加（约 2-3 小时）。

### 4.7 随机种子

统一随机种子：`20260526`。
涉及随机性的模型和 KFold 均显式设置该种子。

### 4.8 外部资源与许可证说明

使用的外部模型：

- 名称：`MIT/ast-finetuned-audioset-10-10-0.4593`
- 来源：HuggingFace Hub
- 用途：本地提取冻结 AST CLS embedding，不微调，不使用测试标签
- 训练来源：AudioSet 预训练/微调权重
- 参数规模：约 87M
- 下载时间：2026-05-26
- 测试重合风险控制：未使用任何测试集标签或人工标注；仅使用公开预训练权重作为通用音频表征；训练与阈值选择只基于官方训练集 OOF。

使用的开源库包括 librosa、NumPy、pandas、scikit-learn、LightGBM、PyTorch、transformers、soundfile、matplotlib。未使用 ESC-50、FSD50K、UrbanSound8K、FreeSound 等外部音频数据进行额外训练。

## 5. AI 使用声明

### 全局说明

- 本队使用的 AI 工具：ChatGPT
- 主要用途：讨论方案、辅助通用脚手架和本地脚本片段、分析报错、整理 Writeup。

### 逐题声明

#### NS-2026-05

- 官方等级：A1-Open
- 实际使用：代码辅助、资料/方案讨论、报错分析、Writeup 整理
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：否（解题和最终提交生成阶段；赛后整理仅依据截图、日志和 hash 做文档核对）
- AI 是否接触提交反馈或排行榜反馈：否
- AI 是否生成或修改最终提交：否。AI 仅用于通用代码片段、报错分析和文档整理；最终特征提取、训练、阈值选择和 `results.csv` 由本地开源模型与传统机器学习流程运行生成。
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：否

详细说明：本题最终测试标签不是由闭源音频理解 API、远程多模态服务、音乐识别/音频指纹服务或人工标注平台生成。AI 未接触测试输入、提交反馈或排行榜反馈；核心推理流程为本地运行的 librosa、HuggingFace 开源 AST 模型、scikit-learn 和 LightGBM。

### Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：是
- 使用工具：ChatGPT
- 使用范围：语言润色、Markdown 排版、根据本队实验记录整理段落
- AI 接触材料：草稿、代码片段、训练日志、提交记录截图
- AI 是否生成新的实验结果、验证分数或复现命令：否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）
- 人工核对方式：由队伍成员逐项核对事实、代码、日志、分数和复现命令，确认与平台记录和本地实验结果一致
- 其他说明：无

## 6. 最终提交与 SHA256

- **平台提交文件名称**：results.zip（平台内为 NS-2026-05-answer.zip）
- **平台提交编号**：6a15bd098800611446315357
- **平台提交时间**：2026-05-26 23:32:26
- **最终有效得分**：1200.00（gold-band 满分）
- **答案 ZIP SHA256**（平台提交文件）：

```text
97570C87F96D59B55490FCB68B275E53F8E88BE5891C33BC152DD9C634D72158
```

- **内部关键文件 SHA256**（results.csv）：

```text
4A288677DDBE4ADA13C5265D2F838BB49B752AF1D84B65A404C1839FDAC943D0
```

格式检查输出：

```text
OK: submission format is valid.
```

---

## 附录 A：证据材料清单

### 必交截图

| 序号 | 截图内容 | 文件路径 |
|---|---|---|
| 1 | 平台最终提交记录（显示题号、提交时间、分数） | `evidence/01_platform_submission.png` |
| 2 | 运行环境 nvidia-smi（GPU、驱动版本、CUDA 版本） | `evidence/03_environment_nvidia_smi.png` |
| 3 | 训练/推理关键日志（OOF 指标、分类报告、阈值、生成提交） | `evidence/04_training_log.png` |
| 4 | 最终提交文件 SHA256 计算结果 | `evidence/02_submission_hash.png` |

### 选交材料

- OOF 失败案例波形与频谱图：`screenshots/failure_cases/`（共 5 张）

---

## 附录 B：目录结构与代码包说明

### 目录结构

```text
rmqg-NS-05/
├── README.md              # 本题 Writeup 主文档
├── src/                   # 本题可复现代码
│   ├── README.md           # 复现步骤说明
│   ├── requirements.txt    # 依赖清单
│   ├── extract_librosa_features.py
│   ├── extract_ast_embeddings.py
│   ├── train_submit.py
│   ├── make_failure_figures.py
│   └── run_audit_log.py
├── configs/               # 配置文件
│   └── parameters.ini
├── logs/                  # 关键训练/推理日志
│   └── training_log.txt
├── evidence/              # 平台提交记录、环境、hash 等截图
│   ├── 01_platform_submission.png
│   ├── 02_submission_hash.png
│   ├── 03_environment_nvidia_smi.png
│   └── 04_training_log.png
├── screenshots/           # 失败案例分析图
│   └── failure_cases/
└── submission/            # 本题最终提交文件副本
    ├── results.csv
    └── results.zip
```

### 代码文件说明

- `extract_librosa_features.py`：从 WAV 提取 librosa 全局和分段统计特征。
- `extract_ast_embeddings.py`：使用冻结 AST 预训练模型提取 768 维 embedding。
- `train_submit.py`：合并特征、训练多模型、生成 OOF、搜索阈值、输出 `results.csv`。
- `make_failure_figures.py`：基于 OOF 错误样本生成波形和 log-mel 失败案例图。
- `run_audit_log.py`：一键复现审计脚本，打印环境信息、执行全部流程并输出 SHA256。

代码不包含 API key、账号密码或闭源服务调用。
