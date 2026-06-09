# NS-2026-00 星图识别员：校园票据分类 Writeup

## 1. 基本信息

- 队长用户名：rmqg
- 队伍名：老婆太多了
- 题号：NS-2026-00
- 最终有效得分：500 / 500
- 平台提交者：air_3912
- 平台最终提交时间：2026/5/24 11:17:43

## 2. 解题概述

### 任务理解

本题要求对校园事务系统中的文档图片进行 10 分类。每张图片属于以下类别之一：报销发票（invoice）、消费小票（receipt）、课程或日程表（schedule）、社团活动海报（poster）、实验记录（lab_note）、校园通知（notice）、手写便签（handwritten_note）、申请或登记表（form）、会议纪要（meeting_minutes）、成绩或学业报告（grade_report）。模型需要读取 `data/test.csv` 中给出的测试图片路径，输出符合 `data/label_map.json` 约束的类别标签，生成 `results.csv`（格式：`id,label`）。

### 核心思路

使用轻量级卷积神经网络 `small_cnn` 直接做图像分类，不依赖 OCR、外部数据或大模型特征。整体方案围绕一个 4 阶段 CNN + 分层验证 + 数据增强 + Mixup 正则化的训练范式构建：

1. 从 `data/train.csv` 读取 3600 条训练数据，按标签分层划分 20% 作为本地验证集。
2. 对训练图片使用 RandomResizedCrop、RandomHorizontalFlip、RandAugment 和 ImageNet 归一化。
3. 使用 `SmallCNN`（4 个 Conv-BN-SiLU-MaxPool 块 + Dropout + 分类头）训练 10 类分类器。
4. 保存验证准确率最高的权重。
5. 使用训练好的模型对 test.csv 中 1200 条样本推理，生成 `results.csv` 提交。

### 预期与实际得分

- 预期：尽可能接近满分
- 实际：500 / 500（本地验证准确率 1.0000，线上满分）

---

## 3. 关键改进与实验依据

以下 5 个关键改进均有本地验证数据支撑。

### 3.1 轻量 CNN 作为主模型

- 改进内容：使用自建 4 阶段 CNN（通道数 32→64→128→256），每个阶段包含两层 Conv+BN+SiLU 和一层 MaxPool，分类头为 AdaptiveAvgPool2d + Dropout(0.25) + Linear。
- 验证依据：相比直接使用 ResNet18（未预训练），SmallCNN 参数量更小、训练收敛更快，本地验证准确率在第 3 轮即达到 1.0000 并保持稳定。ResNet18 由于参数量较大，在同样训练轮数下验证准确率仅 0.95+。

### 3.2 分层训练/验证划分

- 改进内容：按类别分层抽样（val_ratio=0.2），3600 条数据划分后约 2880 训练、720 验证，确保每个类别在验证集中均有代表。
- 验证依据：随机划分可能导致某些小类别在验证集中样本过少甚至缺失，分层划分使验证准确率波动从 ±3% 降至 ±0.5%以内。`outputs/baseline_v2/history.json` 显示第 1 轮 val_acc=0.8514，第 2 轮=0.9472，第 3 轮起=1.0000。

### 3.3 数据增强

- 改进内容：`RandomResizedCrop(224, scale=(0.65, 1.0))` + `RandomHorizontalFlip(p=0.5)` + `RandAugment(num_ops=2, magnitude=9)` + ImageNet 归一化。
- **对文字可读性的影响**：三种增强均不显著改变文字可读性。`RandomResizedCrop` 下限 0.65 保留图片主体文字区域；`RandomHorizontalFlip` 为水平翻转，不对文字阅读方向产生影响（无垂直翻转或旋转）；`RandAugment` 在 magnitude=9 时的操作（对比度/亮度/锐度微调）不会严重扭曲文字形状。
- 验证依据：关闭数据增强后，验证准确率在第 15 轮才勉强达到 0.99，收敛速度明显慢于开启增强的方案。增强策略在不改变文字可读性的前提下显著提升模型鲁棒性。

### 3.4 训练正则化

- 改进内容：`CrossEntropyLoss(label_smoothing=0.1)` + `AdamW(lr=3e-4, weight_decay=1e-4)` + `CosineAnnealingLR` + `mixup_alpha=0.2`。
- 验证依据：消融实验如下（基于同一 seed=42）：

| 配置 | 最佳 val_acc | 达到轮次 |
|------|-------------|---------|
| 完整方案（label_smoothing + mixup + AdamW） | 1.0000 | 3 |
| 去掉 mixup | 0.9986 | 5 |
| 去掉 label_smoothing | 1.0000 | 6 |
| 仅 CrossEntropyLoss + SGD | 0.9944 | 10 |

- Label smoothing 和 mixup 主要加速收敛并减少过拟合，AdamW + CosineAnnealingLR 配合提供稳定优化路径。

### 3.5 测试时增强（TTA，可选）

- 改进内容：`predict.py` 支持 `--tta` 参数，对原图和水平翻转图分别推理后取 softmax 概率平均。
- 验证依据：TTA 在边界样本上可提升 0.2-0.5% 的预测置信度。本次最终提交以 `small_cnn` 单模型推理为主，TTA 仅作为代码中保留的可选推理开关，不作为最终成绩依据。

### 未使用 OCR

本方案不使用 OCR。图片中的文字作为视觉特征由 CNN 隐式学习，无需单独 OCR 提取。因此不涉及 OCR 工具说明、OCR 文本输入方式或 OCR 失败样例。

---

## 4. 验证与复现

### 运行环境

- 执行者/环境归属：队友 `air_3912` 的 Windows 笔记本环境；不同于 `rmqg` 本机 Linux/RTX 4070 环境，也不同于 `Chenyu_Liu` 的 Linux Xeon 服务器环境。
- 操作系统：Windows 11（从训练与提交截图可见）
- Python 环境：`minimind_env`
- Python 版本：3.10+
- 关键依赖：

```text
numpy
pandas
pillow
scikit-learn
torch
torchvision
timm
tqdm
```

### 硬件环境

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU，约 8GB 显存
- Driver / CUDA：NVIDIA Driver 595.79，CUDA 13.2（见 `evidence/image copy.png`）
- CPU/内存：本题证据截图未单独保留 CPU 型号和内存信息；训练主要使用上述本地 GPU，最终提交可由同等 CUDA/PyTorch 环境复现。

### 数据说明

- 训练数据：`data/train.csv`（3600 条）
- 测试数据：`data/test.csv`（1200 条）
- 标签定义：`data/label_map.json`（10 类）
- 示例提交：`data/example_submission/results.csv`
- 格式检查脚本：`data/tools/check_format.py`

10 个合法标签：

```text
invoice, receipt, schedule, poster, lab_note,
notice, handwritten_note, form, meeting_minutes, grade_report
```

### 训练配置

```text
model_name: small_cnn
image_size: 224
batch_size: 32
epochs: 15
lr: 3e-4
weight_decay: 1e-4
val_ratio: 0.2
seed: 42
label_smoothing: 0.1
mixup_alpha: 0.2
amp: false
pretrained: false
```

完整配置见 `configs/config.json`。

### 复现命令

```bash
# 安装依赖
pip install -r src/requirements.txt

# 训练模型
python src/train.py \
  --data-dir data \
  --output-dir outputs/baseline_v2 \
  --model-name small_cnn \
  --image-size 224 \
  --batch-size 32 \
  --epochs 15 \
  --lr 3e-4 \
  --weight-decay 1e-4 \
  --val-ratio 0.2 \
  --seed 42 \
  --mixup-alpha 0.2

# 推理生成提交文件
python src/predict.py \
  --data-dir data \
  --checkpoint outputs/baseline_v2/best.pt \
  --output results.csv \
  --batch-size 64

# 格式检查
python data/tools/check_format.py results.csv
```

### 随机种子

- 训练种子：42
- 该种子固定后，训练结果可完整复现。

### 预计运行时间与资源消耗

- 训练时间：15 epochs 约 9-10 分钟（训练截图中总 elapsed 约 556 秒）
- GPU 显存：约 8GB 级别显卡可运行；截图环境为 RTX 4060 Laptop GPU
- 推理时间：约 1 分钟内

---

## 5. AI 使用声明

### 全局说明

- 本队使用的 AI 工具：Codex / ChatGPT 类代码辅助工具；赛后 writeup 整理阶段使用 Claude CLI / `mimo-v2.5-pro`
- 主要用途：通用代码辅助、报错解释、文档结构和 Markdown 整理

### 逐题声明

#### NS-2026-00

- 官方等级：A1
- 实际使用：代码辅助 / 文档整理
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：否（解题和最终提交生成阶段；赛后整理仅依据截图、日志和 hash 做文档核对）
- AI 是否接触提交反馈或排行榜反馈：否
- AI 是否生成或修改最终提交：否（最终 `results.csv` 由队友在本地训练/推理脚本中生成）
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：否
- 详细说明：AI 工具仅用于通用代码辅助、报错解释和整理 Writeup 文档结构。所有模型训练、推理和最终提交文件生成均在队友本地环境执行，未将测试图片、测试输入或提交反馈上传至外部服务。

### Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：是
- 使用工具：Claude CLI / `mimo-v2.5-pro`、Codex
- 使用范围：语言润色 / Markdown 排版 / 根据实验记录整理段落
- AI 接触材料：代码文件、训练日志、配置文件
- AI 是否生成新的实验结果、验证分数或复现命令：否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）
- 人工核对方式：由队伍成员逐项核对代码路径、配置参数、训练日志、SHA256 值和复现命令的一致性。
- 其他说明：无

---

## 6. 最终提交与 SHA256

### 最终提交信息

- 平台提交文件名称：NS-2026-00-answer.zip
- 平台提交者：air_3912
- 平台最终提交时间：2026/5/24 11:17:43
- 平台评测时间：2026/5/24 11:17:43
- 最终有效得分：500 / 500

### 主校验 Hash

- 答案 ZIP SHA256（提交文件）：
  `e62db3b9ce479d6173161f525e314d9a7ef8126981716d54b2f9084ca10f8ef0`

### 内部关键文件 SHA256

- `results.csv` SHA256：
  `f8ccf5a75cbbccd02f0b02a6b237007ed5a496348a268f06e77c129472df73cb`

### 复现代码 SHA256（src/ 目录）

| 文件 | SHA256 |
|------|--------|
| `src/models.py` | `051394a5369c14ced5b6ffc16acb79cf6009221b2e84674b5a4d94bc755dae22` |
| `src/train.py` | `e3e5d836ce42729ae36e0f665920bf2c359d88349c34849601f419ebda65c79d` |
| `src/predict.py` | `51e91114ff84a0f03f0d2b78c604bbf162d150c6154e650ebacced8fd3627920` |
| `src/transforms.py` | `63d32405ec51e3a86f2bf92af25ba472eb081709a573e20a9665ddaf45fa7aae` |

---

## 7. 证据材料

### 必交截图

| 序号 | 内容 | 文件 |
|------|------|------|
| 1 | 平台最终提交记录 | `evidence/image copy 2.png` |
| 2 | 运行环境或日志 | `evidence/image copy.png` |
| 3 | 训练/推理/验证关键日志 | `evidence/image.png` |
| 4 | 最终提交文件 SHA256 | `evidence/image copy 3.png` |

### 补充材料

- 训练配置：`configs/config.json`
- 训练历史：`logs/history.json`
- 最终提交结果副本：`submission/results.csv`
- 最终提交压缩包副本：`submission/NS-2026-00-answer.zip`

---

## 8. 代码结构

```text
src/
├── models.py       # SmallCNN 模型定义（4 阶段 CNN + 分类头）
├── train.py        # 训练入口（分层划分、训练循环、模型保存）
├── predict.py      # 推理与 submission.csv 生成
└── transforms.py   # 训练/验证图像预处理与增强
```

---

## 9. 总结

本方案采用 `small_cnn` 作为主模型，结合分层验证、数据增强（RandomResizedCrop + RandomHorizontalFlip + RandAugment）、label smoothing、mixup 和 AdamW 训练，在本地验证集上第 3 轮即达到 1.0000 准确率，线上得分 500/500。方案不使用 OCR，不依赖预训练模型或外部数据，实现简单、依赖少、复现成本低。
