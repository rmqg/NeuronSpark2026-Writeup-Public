# NS-2026-05 复现步骤说明

## 环境要求

### AST embedding 提取环境
- Python 3.10+
- PyTorch (CUDA 版) >= 2.0
- transformers >= 5.0
- librosa, soundfile, pandas, numpy

### 特征融合与训练环境
- Python 3.10+
- scikit-learn >= 1.5
- lightgbm >= 4.0
- librosa, pandas, numpy

快速安装：

```powershell
pip install -r requirements.txt
```

## 前置条件

确保题目根目录下存在以下公开数据：
- `data/train.csv`
- `data/test.csv`
- `data/audio/` (train + test WAV 文件)
- `data/features/train_audio_features.csv`
- `data/features/test_audio_features.csv`
- `data/tools/check_format.py`
- `data/label_map.json`

## 复现步骤

所有命令在题目根目录（包含 `data/` 的目录）执行。

### 1. 提取 librosa 特征

```powershell
python src\extract_librosa_features.py --csv data\train.csv --data-root data --output data\features\train_librosa_features.csv
python src\extract_librosa_features.py --csv data\test.csv --data-root data --output data\features\test_librosa_features.csv
```

### 2. 提取 AST embedding（推荐 GPU 环境）

```powershell
python src\extract_ast_embeddings.py --csv data\train.csv --data-root data --output data\features\train_ast_features.csv --batch-size 16
python src\extract_ast_embeddings.py --csv data\test.csv --data-root data --output data\features\test_ast_features.csv --batch-size 16
```

### 3. 训练并生成提交

```powershell
python src\train_submit.py --data-root data --output results.csv
```

预期输出（OOF 验证结果）：
```text
cv {
  "macro_f1": 0.9042717502055901,
  "sample_f1": 0.9166666666666666,
  "rare_recall": 0.9631259279774131
}
```

### 4. 格式校验

```powershell
python data\tools\check_format.py results.csv --test-csv data\test.csv --label-map data\label_map.json
```

预期输出：`OK: submission format is valid.`

### 5. 打包与校验 SHA256

```powershell
Compress-Archive -Path results.csv -DestinationPath results.zip -Force
Get-FileHash results.csv -Algorithm SHA256
Get-FileHash results.zip -Algorithm SHA256
```

## 预计运行时间

| 步骤 | 预计时间 | 资源 |
|---|---|---|
| librosa 特征提取 | ~15 分钟 | CPU |
| AST embedding 提取 | ~10 分钟 | GPU |
| 训练 + 阈值搜索 | ~3 分钟 | CPU |
| 校验与打包 | <1 分钟 | CPU |

## 关键配置参数

所有参数通过 `train_submit.py` 的 argparse 传入，默认值即最终提交所用值：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--seed` | 20260526 | 全局随机种子 |
| `--folds` | 5 | KFold 折数 |
| `--data-root` | data | 数据根目录 |

模型超参定义在 `train_submit.py` 的 `model_factories()` 函数中：
- LogisticRegression: C=1.0, max_iter=2000, solver=liblinear, class_weight=balanced
- ExtraTrees: n_estimators=900, max_features=sqrt, min_samples_leaf=2
- RandomForest: n_estimators=700, max_features=sqrt, min_samples_leaf=2
- LightGBM: n_estimators=350, lr=0.025, num_leaves=15, max_depth=5

阈值搜索范围：0.15–0.85，步长 0.02。后处理 max_labels=3。
