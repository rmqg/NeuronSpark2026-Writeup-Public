# NS-2026-00 复现步骤

## 环境准备

```bash
pip install -r src/requirements.txt
```

## 训练

```bash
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
```

训练使用 `data/train.csv`（3600 条图片路径和标签），按类别分层划分 80% 训练 / 20% 验证。最佳模型保存为 `outputs/baseline_v2/best.pt`。

## 推理

```bash
python src/predict.py \
  --data-dir data \
  --checkpoint outputs/baseline_v2/best.pt \
  --output results.csv \
  --batch-size 64
```

## 格式检查

```bash
python data/tools/check_format.py results.csv
```

## 关键配置

| 参数 | 值 |
|------|-----|
| 模型 | small_cnn |
| 输入尺寸 | 224×224 |
| Batch size | 32 |
| Epochs | 15 |
| 学习率 | 3e-4 |
| 优化器 | AdamW (weight_decay=1e-4) |
| 调度器 | CosineAnnealingLR |
| Label smoothing | 0.1 |
| Mixup alpha | 0.2 |
| 随机种子 | 42 |

## 预期结果

- 验证准确率：1.0000（第 3 轮起）
- 线上得分：500 / 500
