# NS-2026-04 Writeup

## 1. 基本信息

- 题号：`NS-2026-04`
- 题目：`分子炼金术：小分子性质预测`
- 比赛：`NeuronSpark2026`
- 队长用户名：`rmqg`
- 队伍名：`老婆太多了`
- 提交者：`Chenyu_Liu`
- 平台最终提交时间：`2026/5/27 10:30:56`
- 平台最终分数：`617.66`
- 平台最终提交截图：`evidence/04.png`

### 最终提交与 SHA256

- 平台最终提交文件：`NS-2026-04-answer-v5-blend60_40.zip`
- 最终 ZIP SHA256：`bb83620c10fab1d61b9de4446448d2bef678bc9d481c888f7dcfd3fa24ffd291`
- 包内 `results.csv` SHA256：`510eb9e49c8ac646565937848dc9c2832a132ba959d04f02eff8955bcfd8bce2`
- 已解出的最终提交副本：`submission/results_v5_blend60_40_final.csv`

## 2. 解题概述：任务理解与最终方案

本题要求根据分子的 `SMILES` 表示预测单目标连续性质。题面和随附文件明确要求本地验证优先使用
`scaffold split`，不能只报告随机切分结果；同时还要求在 writeup 中说明分子表示方式、特征生成脚本/
特征版本、目标分布、异常 SMILES 处理，以及至少 3 个预测失败案例。

最终线上提交版本为 `v5-blend60_40`。基于当前仓库保留的候选结果、日志和最终文件命名，可以确定这是一个
`60/40` 的线性融合版本：主干来自多组 `hashed SMILES` 特征上的线性/树模型候选，辅路来自一个 `SMILES`
序列模型候选。这里关于 “60/40 的两路来源” 的表述是根据本地保留工件做的回溯总结；仓库中没有单独保留
与 `v5` 完全一一对应的最终导出脚本，但最终平台提交 zip 和其内部 `results.csv` 已完整保留，且哈希可核验。

## 3. 分子表示方式

最终方法涉及以下几类分子表示：

1. 官方公开的 `2048` 维 `hashed SMILES` 特征  
   路径：
   `2a9fa6fc-563a-43b9-b8bb-1301289bb22d/features/hashed_smiles_train.npz`
   和
   `2a9fa6fc-563a-43b9-b8bb-1301289bb22d/features/hashed_smiles_test.npz`
2. 额外生成的多组 `hashed SMILES` 特征  
   包括 `4096 / 8192 / 16384` 维、不同 seed 的哈希空间，用于增加表示容量并降低单一哈希冲突带来的信息损失
3. RDKit / Morgan 分子描述符候选  
   用于构造额外树模型与描述符分支候选
4. `SMILES` 序列 token 表示  
   由 `train_seq_cnn_submit.py` 中的正则 tokenizer 切分，再输入字符级 CNN 分支

从本地验证结果看，最稳定且最有效的主表示仍然是多组 `hashed SMILES` 的组合；Morgan 与小规模 descriptor
单独使用时效果明显更弱，但可以作为补充候选增加模型多样性。

## 4. 本地验证方式：优先使用 Scaffold Split

本题没有采用随机切分作为主验证方式，而是按题面要求优先使用
`2a9fa6fc-563a-43b9-b8bb-1301289bb22d/scaffold_split.json` 中给出的
`valid_ids` 做 `scaffold-aware` 验证。

- 训练集总样本数：`8500`
- 测试集样本数：`3000`
- `scaffold split` 验证集样本数：`1700`
- `scaffold split` 训练子集样本数：`6800`

题面附带的 `scaffold_split.json` 也明确说明：

- `valid_ids are a lightweight scaffold-aware validation hint`
- `participants may build their own scaffold split`

因此，我在调参和方法选择上，把 scaffold 验证结果放在随机切分结果之前。

## 5. 关键改进与实验依据

这里只保留对最终成绩真正有支撑的改动，并尽量只引用现有日志中能核验的数据。

### 5.1 从单一官方哈希特征扩展到多组哈希空间

在 `scaffold split` 上，单一官方 `2048` 维哈希特征的 ridge 基线为：

- `rmse=0.27956`
- `spearman=0.94687`

引入更大哈希空间后，单模型结果明显改善。例如：

- `hash4096_s604 alpha=30`：`rmse=0.27438`, `spearman=0.94905`
- `hash8192_s604 alpha=30`：`rmse=0.27193`, `spearman=0.94949`

证据来源：

- `logs/eval_models.log`
- `logs/eval_advanced2.log`

### 5.2 在 Scaffold Split 上做多哈希线性融合

单个哈希空间仍受随机碰撞和表示偏差影响，因此继续在 scaffold 验证上对多个哈希空间做线性融合。

现有日志中的最好线性融合之一为：

- `OptBlend iso-base`: `rmse=0.26984`, `spearman=0.95021`

我在当前工作区用公开数据重放了一条不依赖 `sklearn` 的近似 scaffold 验证线，得到：

- `blend_metric: rmse=0.27052`, `spearman=0.95007`

与原日志非常接近，说明这部分结论稳定可信。

证据来源：

- `logs/eval_advanced2.log`
- `evidence/scaffold_val_summary.txt`
- `evidence/scaffold_validation_terminal.svg`

### 5.3 引入高容量候选分支作为最终融合主干

高容量候选 `aggressive_desc_lgb` 在 5 折 OOF 上得到：

- `rmse=0.25579`
- `spearman=0.95870`

这明显强于简单 ridge 基线，说明把更高容量的树模型 / 描述符分支纳入候选池是有意义的。

证据来源：

- `logs/train_aggressive_desc_lgb.log`

### 5.4 保留序列 CNN 分支作为互补候选

单独的序列 CNN 并不是最强候选，但它使用的是与哈希分支明显不同的输入路径和归纳偏置，因此对最终融合提供了多样性。
仓库中最终线上文件名 `v5-blend60_40` 也表明最后提交采用了两路模型的线性混合，而不是单模型直提。

证据来源：

- `src/train_seq_cnn_submit.py`
- `logs/train_seq_cnn.log`

## 6. 本地验证与线上 Public 结果

### 6.1 本地验证

当前可直接核验的本地指标主要有三组：

1. `aggressive_desc_lgb` 5 折 OOF  
   `rmse=0.25579`, `spearman=0.95870`
2. `OptBlend iso-base` scaffold 验证  
   `rmse=0.26984`, `spearman=0.95021`
3. 当前重放的 scaffold 验证近似线  
   `rmse=0.27052`, `spearman=0.95007`

说明：

- 第 1 组更接近“高容量候选模型”的潜力上界
- 第 2、3 组更接近题面明确要求的 `scaffold-aware` 选择标准

### 6.2 线上 Public

平台最终截图 `evidence/04.png` 中可直接读到：

- `raw_score: 617.664014680441`
- `rmse: 0.27341320718636447`
- `spearman: 0.9541890766876752`
- `gold_band_fullscore: False`

平台页面展示分数四舍五入后为 `617.66`。

### 6.3 线上线下差异分析

本地 scaffold blend 与线上 public 的对比大致表现为：

- 本地 scaffold：`rmse≈0.2705`, `spearman≈0.9501`
- 线上 public：`rmse≈0.2734`, `spearman≈0.9542`

我的理解是：

1. 本地 scaffold 验证方向是正确的，因为 RMSE 与 Spearman 的量级与线上相近
2. 线上 RMSE 略差但 rank correlation 更高，说明最终 `v5` 融合在排序稳定性上得到了更多收益
3. 本地只保留了候选日志与最终提交工件，缺少最终 `v5` 的独立导出脚本，因此当前能做的是“指标和工件一致性核对”，而不是字节级回放最终融合过程

## 7. 目标分布与异常 SMILES 处理

### 7.1 目标分布

训练目标的基础统计如下：

- 样本数：`8500`
- 最小值：`-1.589226`
- 最大值：`7.455781`
- 均值：`1.212798`

可以看到目标值存在明显右尾，最大值显著高于均值，这意味着模型既要拟合大多数中低值分子，也要覆盖少量高值稀有样本。

图像证据：

- `evidence/target_distribution.png`

### 7.2 异常 SMILES 处理

公开训练集上我做了最基本的数据一致性核查：

- `8500` 条训练样本中没有空 `SMILES`
- 没有重复 `SMILES`
- `SMILES` 长度范围为 `3` 到 `180`

处理策略如下：

1. `make_features.py` 中的 tokenizer 用正则优先识别  
   `Cl/Br/Si`、方括号、手性符号、环编号、键类型和电荷符号
2. 如果正则没有匹配到任何 token，则退化为逐字符切分  
   这保证了极端写法也不会直接报错丢样本
3. 对于 RDKit 描述符分支，`train_aggressive_boosters.py` 中若 `MolFromSmiles` 解析失败，则保留该样本，并将该行 descriptor 回退为零向量，而不是删除样本

因此，本题公开数据上我没有丢弃任何样本，也没有对异常分子做标签层面的特殊规则修补。

## 8. 至少 3 个预测失败案例

下面的失败案例来自本地 `scaffold split` 回放模型，不是隐藏测试集，因为隐藏测试没有公开标签。
详细表格保存在：

- `evidence/scaffold_failure_cases.csv`

这里列出 3 个最有代表性的失败样本：

| 样本 | 现象 | 可能原因 |
| --- | --- | --- |
| `mol_train_07165` | true=`7.4558`, pred=`5.2744`, 低估 `2.1814` | 这是一个超高目标值、超高氟化程度的稀有 scaffold，`SMILES` 长度 `88`，卤素计数 `24`，显著超出主流样本分布 |
| `mol_train_02205` | true=`1.3693`, pred=`2.2384`, 高估 `0.8691` | 长链多环、多个羧酸/酰胺位点叠加，结构复杂但目标值并不高，容易被“复杂结构=高性质值”的偏置误判 |
| `mol_train_06710` | true=`0.1167`, pred=`0.8569`, 高估 `0.7402` | 含显式电荷 `[O-][S+]` 和稠合含氮芳杂环，带电与芳香性同时出现，属于训练分布中较少见的极端模式 |

这几类失败样本共同说明：

1. 极端高值分子仍然是 RMSE 的主要来源
2. 稀有 scaffold 和强电荷模式容易被线性哈希表示误拟合
3. 结构复杂度与目标值并不是单调关系，单纯扩大特征容量并不能完全解决这一问题

## 9. 特征生成脚本、日志与特征版本哈希

### 9.1 生成脚本

公开特征生成脚本：

- `src/make_features.py`

这个脚本会：

- 对 `SMILES` 做 token 化
- 构造 `1-4 gram` token 片段
- 叠加长度、原子数、环、分支、双键、三键、电荷等简单统计
- 用 `blake2b(seed:feature)` 做 signed hashing，输出稀疏矩阵

### 9.2 相关生成日志

当前仓库中保留了多组特征生成日志，例如：

- 原始工作区曾保留 `make_feat_*.log`；本压缩包中保留最终使用特征的 SHA256 manifest 和候选训练/评估日志

### 9.3 预提取特征版本哈希

我把最终 writeup 里实际引用到的特征文件哈希整理到了：

- `evidence/feature_sha256_manifest.txt`

其中包括：

- 官方 `2048` 哈希 train/test
- `4096 seed202604` train/test
- `8192 seed202701` train/test
- `16384 seed202604` train/test

## 10. 验证与复现说明

### 10.1 当前可确认环境

- 执行者/环境归属：队友 `Chenyu_Liu` 使用的 Linux 服务器环境；不同于 `rmqg` 本机 Linux/RTX 4070 环境，也不同于 `air_3912` 的 Windows/RTX 4060 环境。
- Python：`3.8.10`
- CPU：`64` cores
- 内存：`187 GiB`
- 当前 writeup 环境中可确认的深度学习依赖：`torch 2.4.1+cu121`

说明：

- 当前工作区没有完整保留训练当时的 `pip freeze` / `conda env export`
- 但从脚本可知，训练阶段实际依赖包括：
  `numpy`、`scipy`、`lightgbm`、`xgboost`、`torch`、`rdkit`
- 当前 shell 仅用于赛后复现核对，不代表当时训练环境的逐包快照

### 10.2 主要代码与命令

可直接核验的主要脚本有：

```bash
# 1. 额外 hashed 特征生成
python src/make_features.py \
  data/train.csv \
  features_extra/hashed_train_nf16384_seed202604.npz \
  --n-features 16384 --seed 202604

# 2. 高容量描述符 + LightGBM 候选
python src/train_aggressive_desc_lgb.py

# 3. 序列 CNN 候选
python src/train_seq_cnn_submit.py
```

对于最终 `v5`：

- 最终线上提交文件和平台截图都已保留
- 但当前仓库没有单独保留 “生成 `v5-blend60_40` 的最终导出脚本”
- 因此可以做到的最可靠复现方式是：核验最终 zip、核验内部 `results.csv`、核验候选训练日志、核验本地 scaffold 回放结果

### 10.3 关键证据文件

- 平台最终截图：`evidence/04.png`
- 最终提交 zip：`submission/NS-2026-04-answer-v5-blend60_40.zip`
- 最终提交 csv：`submission/results_v5_blend60_40_final.csv`
- 哈希终端图：`evidence/sha256_terminal.svg`
- scaffold 验证摘要：`evidence/scaffold_val_summary.txt`
- scaffold 验证终端图：`evidence/scaffold_validation_terminal.svg`
- 目标分布图：`evidence/target_distribution.png`
- 失败案例表：`evidence/scaffold_failure_cases.csv`
- 环境终端图：`evidence/environment_terminal.svg`

## 11. 外部预训练模型 / 外部数据 / RDKit / 分子库合规披露

- 是否使用外部预训练模型：`否`
- 是否使用外部数据：`否`
- 是否使用 RDKit：`是`
- RDKit 用途：生成候选分支中的分子描述符和 Morgan 指纹
- RDKit 是否参与测试标签相关操作：`否`
- 是否存在测试标签泄漏风险：`否`

说明：

- 所有特征仅由公开 `SMILES` 字符串生成
- 没有引入外部分子数据库、外部伪标签或外部预训练权重
- RDKit 只作为公开开源分子工具链使用

## 12. AI 使用声明

### 12.1 逐题声明

- 官方等级：`A1`
- 实际使用：`资料查询 / 算法概念解释 / 指导文稿整理`
- AI 是否接触完整题面：`否（解题和最终提交生成阶段）`
- AI 是否接触测试输入：`否（做题阶段未向 AI 提供原始测试内容；赛后仅由本地复现脚本读取公开 test 文件做格式/复现校验）`
- AI 是否接触提交反馈或排行榜反馈：`解题和最终提交生成阶段否；赛后 writeup 整理时仅接触最终分数、SHA256 与提交截图，用于一致性核对`
- AI 是否生成或修改最终提交：`否`
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：`否`

### 12.2 详细说明

做题阶段的主线方案、特征生成、参数搜索、候选模型训练和最终提交由队伍成员独立完成。  
AI 工具主要用于：

- 查询 `scaffold split`、`SMILES hashing`、线性/树模型集成等公开算法概念
- 帮助整理实验记录和 writeup 结构
- 在赛后对最终分数、`SHA256`、提交截图和公开数据目录做一致性核对

赛后 writeup 整理阶段，Codex / Claude CLI 仅参与文稿表述、证据组织和复现说明整理；没有参与做题阶段的最终提交生成，也没有接触隐藏标签。

### 12.3 Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：`是`
- 使用工具：`Codex`；赛后整理阶段使用 `Claude CLI / mimo-v2.5-pro`
- 使用范围：语言润色、Markdown 排版、根据本队真实日志和截图整理段落、检查缺项
- AI 接触材料：草稿、代码片段、训练/验证日志、提交记录截图、SHA256 信息
- AI 是否生成新的实验结果、验证分数或复现命令：`否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）`
- 人工核对方式：由队伍成员核对事实、代码、日志、分数、hash 和复现步骤

## 13. 最终提交信息小结

- 平台提交文件名称：`NS-2026-04-answer-v5-blend60_40.zip`
- 平台提交时间：`2026/5/27 10:30:56`
- 最终有效得分：`617.66`
- 答案 ZIP SHA256：`bb83620c10fab1d61b9de4446448d2bef678bc9d481c888f7dcfd3fa24ffd291`
- 包内 `results.csv` SHA256：`510eb9e49c8ac646565937848dc9c2832a132ba959d04f02eff8955bcfd8bce2`
