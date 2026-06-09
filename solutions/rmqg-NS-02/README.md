# NS-2026-02 图书馆问答员 Writeup

## 1. 基本信息

- 队长用户名：rmqg
- 队伍名：老婆太多了
- 题号：NS-2026-02
- 提交者/执行环境：rmqg 本机
- 平台最终提交时间：2026/5/25 14:16:06
- 最终有效得分：772.03 / 800
- 平台最终提交文件：NS-2026-02-answer.zip
- 答案 ZIP SHA256：`22bec64d0c2cede817078b8c3bdfc6bd965cdbac0e903419bdbd29b2afeae490`
- 包内 `results.json` SHA256：`2dd7f99a6d962faba2b1aa2c30d331068c8870f5f4b2a1588ba584913d12b047`

## 2. 解题概述

本题是带引用的本地知识库 RAG 问答任务。输入为 90 个知识片段和测试问题，输出短答案与支撑 `chunk_id` 引用；无法回答的问题必须输出固定拒答文本。

最终方案是 `TF-IDF 字符 n-gram 检索 + 结构化规则抽取 + 本地 Qwen3-4B 生成兜底 + 后处理`。检索阶段使用 `TfidfVectorizer(analyzer="char", ngram_range=(2,4))`，取 top2 片段；答案阶段先由正则规则抽取常见字段、时限和布尔判断，规则未覆盖时调用本地 Ollama 模型 `qwen3:4b-instruct-2507-fp16` 生成短答案；最后做统一格式归一化和拒答/citation 校验。

公开训练集本地评测达到 800/800，隐藏测试最终得分 772.03/800。差距主要来自隐藏问题中的未见句式、多跳组合和拒答变体。

## 3. 关键改进与实验依据

1. TF-IDF 字符 n-gram 替代 BM25：公开训练集上 TF-IDF hit@1=0.9665、hit@2=1.0，优于 BM25 hit@1=0.9531。字符级 n-gram 对制度名称、编号和中文短语变体更稳。
2. 结构化规则优先：常见时限、材料、对象、取消后果、能否类问题直接从 top chunk 抽取，减少本地 LLM 幻觉。
3. top2 引用策略：top2 在训练集上覆盖全部 gold citation，同时比 top5 少引入相似制度片段干扰。
4. 本地 Qwen3-4B FP16 兜底：只在规则失败时生成短答案，不参与检索排序，不调用商业 API。
5. 后处理归一化：清理 markdown、解释句、前缀、冗余时态和布尔答案格式，使 train_qa 从约 794.61 提升到 800.00。

## 4. 验证与复现

### 4.1 环境

- 执行者/环境归属：rmqg 本机；不同于 air_3912 的 Windows/RTX 4060 环境，也不同于 Chenyu_Liu 的 Linux Xeon 服务器环境。
- 操作系统：Linux (Arch Linux)
- Python：3.9+；复核环境使用 Python 3.9.25 / 3.13.12
- CPU：AMD Ryzen 9 7940HX with Radeon Graphics
- GPU：NVIDIA GeForce RTX 4070 Laptop GPU
- 内存：16GB+
- 本地模型服务：Ollama 0.24.0
- 本地模型：`qwen3:4b-instruct-2507-fp16` / `Qwen/Qwen3-4B-Instruct-2507`，Apache-2.0

### 4.2 复现命令

```bash
pip install -r requirements.txt
ollama pull qwen3:4b-instruct-2507-fp16

python src/baseline.py \
  --out submission/results.json \
  --top-k 2

python data/check_format.py \
  submission/results.json \
  --questions-jsonl data/test_questions.jsonl

cd submission
zip -j NS-2026-02-answer.zip results.json
```

### 4.3 数据和随机性

- 数据：`data/corpus.jsonl`、`data/train_qa.jsonl`、`data/test_questions.jsonl`
- 检索和规则抽取为确定性流程。
- LLM 推理使用 `temperature=0.0`；不同 Ollama/驱动状态下不承诺逐字节一致，最终以保留的 `submission/results.json` 和平台提交 ZIP 为准。

## 5. AI 使用声明

- 官方等级：A1-Open
- 实际使用：资料查询 / 代码辅助 / 指导文稿整理 / 本地模型推理
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：是，仅本地开源 Qwen3-4B 推理组件接触测试问题；外部助手在解题和最终提交生成阶段未接触原始测试内容，赛后复核按 `docs/A1_compliance_log.md` 披露
- AI 是否接触提交反馈或排行榜反馈：解题阶段否；赛后整理时接触最终分数、SHA256 和提交截图用于一致性核对
- AI 是否生成或修改最终提交：是，本地 Qwen3-4B 在规则无法抽取时生成部分答案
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

- 平台提交记录：`evidence/platform_submission.png`
- 运行环境：`evidence/environment_nvidia_smi.png`、`evidence/environment_lscpu.png`
- Ollama 模型：`evidence/ollama_model.png`
- 运行日志：`evidence/runtime_1.png`、`evidence/runtime_2.png`
- SHA256：`evidence/sha256.png`

## 7. 目录结构

```text
rmqg-NS-02/
├── README.md
├── requirements.txt
├── src/
├── data/
├── evidence/
├── docs/
└── submission/
```
