# NS-2026-01 Writeup

## 1. 基本信息

- 队长用户名：`rmqg`
- 队伍名：`老婆太多了`
- 题号：`NS-2026-01`
- 线上 Public 分数：`471.38`
- 提交者：`Chenyu_Liu`
- 平台提交时间：`2026/5/23 13:50:31`
- 平台提交截图：`evidence/platform_submission.png`

### 最终提交文件与 SHA256

- 平台最终上传 ZIP：`NS-2026-01-answer.zip`
- 平台最终上传 ZIP SHA256：`a966916134a8794006581f7e25c68325cdc0b7f47782d46bb7aa1b8bec6f6550`
- 最终 `results.csv` SHA256：`1a091f0839ec00a627bdf17a78bf64322901427a239fec2f699529f36bb33f95`

> 说明  
> 当前工作区里的 `submission/NS-2026-01-answer.zip` SHA256 为
> `1005c27b6111d61dc4557e1cc96785f4b1dc057ae9af5f8dfba71c4bacd81f52`，
> 与平台最终 ZIP 不同。原始平台 ZIP 字节已无法补回，当前文件是赛后用同一份
> `results.csv` 重新打包的副本；其内部 `submission/results.csv` 的 SHA256 与最终提交记录一致，
> 因此这里以 `results.csv` 的内容哈希作为内容级校验锚点。

## 2. 解题概述：题目理解与最终方案

本题需要对未来 `90` 天的食堂人流量进行预测，预测单位为
`(date, meal, canteen_area)` 三元组。官方评分由 `MAE`、`RMSE`、`MAPE`
三部分组成，总分满分 `500`。

最终方案是一个单模型 `LightGBM` 回归器，只使用题目公开提供的数据：

- `dataset/calendar.csv` 的日历特征
- `dataset/weather.csv` 的天气与 `demand_index`
- `dataset/menu.csv` 的菜单特征
- 只在训练折上统计得到的历史聚合特征

完整流水线在 `src/data.py` 和 `src/run.py` 中实现，最终提交内容为
`submission/results.csv`。平台最终提交 ZIP 未在当前工作区中按原始字节完整保留；
本包保留了可复现重新压缩文件 `submission/NS-2026-01-answer.zip`，并以平台截图中的
最终 ZIP SHA256 与包内 `results.csv` SHA256 做一致性说明。

## 3. 验证集切分：按时间切分，不做随机切分

这题额外要求验证集必须按时间切分，因此我**没有**使用随机切分。

- 训练折：`2024-09-02` 到 `2025-12-15`，共 `470` 天、`8460` 行
- 本地验证折：`2025-12-16` 到 `2026-03-15`，共 `90` 天、`1620` 行
- 隐藏测试窗口：`2026-03-16` 到 `2026-06-13`，共 `90` 天、`1620` 行

实际实现见 `src/data.py` 中的 `time_split()`：直接取最后 `90` 个唯一日期作为
validation，并保持时间顺序。

之所以必须这样切：

- 随机切分会把未来时序结构泄漏到训练集
- 线上测试本身就是连续未来窗口
- 时间切分可以更真实地暴露分布漂移风险

### 本地验证窗口与隐藏测试窗口的分布差异

| 窗口 | 节假日天数 | 考试周天数 | 周末天数 | `campus_event_level > 0` 的天数 |
| --- | ---: | ---: | ---: | ---: |
| 本地验证 | 4 | 0 | 26 | 4 |
| 隐藏测试 | 7 | 28 | 25 | 8 |

这个差异非常关键：本地 validation 窗口里 **没有任何**
`is_exam_week = 1` 的日期，而隐藏测试里有 `28` 天考试周。因此本地与线上分数不可能
完全一致，这也是后面要做线上线下差异分析的核心原因。

## 4. 特征工程，以及异常日期 / 节假日 / 考试周 / 菜单特征处理方式

最终模型共使用 `23` 个特征，定义在 `src/data.py` 的 `FEATURES` 中。

### 4.1 日历与异常日期相关特征

- `weekday`
- `is_weekend`
- `semester_week`
- `is_holiday`
- `is_exam_week`
- `is_makeup_day`
- `campus_event_level`
- `days_since_start`

这些特征就是我处理异常日期、节假日、考试周、校内活动日的主要方式。  
我**没有**手工删除、平滑或截断这些日期，因为这些天本身就是题目需要预测的真实分布。

训练集上的统计现象：

- 节假日平均人流：`435.6`
- 非节假日平均人流：`937.5`
- 节假日相对下降：`-53.5%`
- 考试周平均人流：`1019.7`
- 非考试周平均人流：`888.2`
- 考试周相对提升：`+14.8%`

### 4.2 天气与需求相关特征

- `weather`
- `temperature`
- `feels_like`
- `humidity`
- `wind_speed`
- `rain_level`
- `demand_index`

其中 `demand_index` 是最强的单特征。它与 `volume` 的相关性分别为：

- breakfast：`0.591`
- lunch：`0.687`
- dinner：`0.771`

天气对人流也有明显影响，训练集平均值如下：

- `clear`：`973.3`
- `cloudy`：`828.6`
- `rain`：`629.0`

### 4.3 菜单相关特征

- `menu_type`
- `menu_popularity`
- `is_promotion`

这里没有引入任何外部菜单知识库，也没有手工写规则，只直接使用官方菜单字段。  
训练集上不同 `menu_type` 的平均人流如下：

- `porridge`：`737.9`
- `light`：`796.4`
- `noodle`：`848.3`
- `rice_set`：`988.0`
- `western`：`1019.0`
- `spicy`：`1061.0`
- `special`：`1200.0`

`is_promotion` 的影响相对较弱，但仍保留：

- `is_promotion = 1` 时平均人流：`932.3`
- `is_promotion = 0` 时平均人流：`906.1`

### 4.4 历史聚合特征

- `area_meal_global_mean`
- `area_meal_exam_mean`
- `area_meal_holiday_mean`

这些聚合特征都是**只在当前训练折**上统计，然后再 merge 到 validation/test，避免目标泄漏。

## 5. 模型与关键训练设定

最终模型配置如下：

- 模型：`lightgbm.LGBMRegressor`
- `objective = regression_l1`
- `metric = mae`
- `num_leaves = 63`
- `learning_rate = 0.05`
- `n_estimators = 6000`
- `min_child_samples = 20`
- `subsample = 0.8`
- `colsample_bytree = 0.8`
- `reg_lambda = 0.1`
- 随机种子：`42`

在本地 validation 上训练完成后，最终提交时会用全量公开训练集重新拟合，再对
`dataset/test.csv` 的全部 `1620` 行做推理生成 `submission/results.csv`。

## 6. 关键改进与实验依据

我没有对每一个小特征都做完整逐项消融，因此这里只写有日志和验证结果支撑的改进，
不虚构实验。

| 改进 | 依据 |
| --- | --- |
| 用 `LightGBM + 已知未来协变量` 替代简单均值基线 | `B1` 本地 validation `301.7`，最终模型本地 validation `469.8`，提升 `+168.1` |
| 使用最后 `90` 天的时间切分，而不是随机切分 | 本地 `469.8` 与线上 `471.38` 非常接近，说明这个切分方向上是合理的 |
| 保留节假日 / 考试周 / 校园活动 / 菜单特征，不把这些日期当异常值删掉 | 从特征重要性和误差日期分析看，剩余误差集中在结构性高峰日，而不是纯随机噪声 |

## 7. 本地 Validation 分数

最终本地验证摘要保存在 `evidence/val_scores.txt`，对应训练日志为
`logs/run_r2.log`。

```text
train: mae=5.33 score=495.6/500
val:   mae=48.75 score=469.8/500
B1:    mae=348.57 score=301.7/500
lift:  +168.1 pts vs B1
best_iter: 6000
```

## 8. 线上 Public 分数与差异分析

- 本地 validation 分数：`469.8`
- 线上 Public 分数：`471.38`
- 差值：`+1.58`

这个差值很小，说明本地时间切分总体是有效的。但两者仍有分布差异：

1. 本地 validation 窗口节假日更集中在年末与寒假节点。
2. 本地 validation 没有考试周日期，而隐藏测试有 `28` 天考试周。
3. 线上窗口包含更多 `campus_event_level > 0` 的活动日。

因此，线上略高于本地并不奇怪。这个解释来自
`dataset/calendar.csv` 的窗口统计和赛后保留的 validation 残差分析，
属于基于公开数据的推断，而不是对隐藏标签的直接观察。

## 9. 预测曲线 / 残差图，以及模型在哪些日期失误

题目要求至少展示一张预测曲线或残差分布图。这里两张都给出，并说明失误日期。

### 9.1 Validation 预测曲线

![Validation curve by area](evidence/curve_by_area.png)

来源：`evidence/curve_by_area.png`

### 9.2 Validation 残差分布

![Validation residual distribution](evidence/residuals.png)

来源：`evidence/residuals.png`

### 9.3 模型失误最明显的日期

本地 validation 中，误差主要集中在少数结构性特殊日期：

| 日期 | 误差表现 | 证据 | 可能原因 |
| --- | --- | --- | --- |
| `2026-01-14` | 明显低估 | daily MAE `97.45`，总 gap `+1724.7` | `campus_event_level = 2`，晴天，高于常态的早餐和晚餐需求 |
| `2026-01-15` | 强烈低估 | daily MAE `132.74`，总 gap `+2103.8` | `campus_event_level = 2`，午餐爆发，尤其 `A01` 和 `A04` |
| `2026-02-23` | 低估 | daily MAE `111.60`，总 gap `+1769.6` | 周一晚餐多个区域同时冲高 |
| `2026-03-09` | 低估 | daily MAE `113.02`，总 gap `+1768.7` | 又一个周一晚餐高峰 |
| `2025-12-31` 到 `2026-01-02` | 高估 | 每天 gap 约 `-1141` 到 `-1205` | 节假日抑制效应比模型学到的更强 |
| `2026-02-07` | 高估 | 总 gap `-1236.0` | 节假日整体塌缩，尤其晚餐和低基数早餐区域 |

来自本地 validation 误差分析的几个具体样例：

- `2026-01-15`, `lunch`, `A01`：true `3609.8`，pred `2941.8`，error `+668.1`
- `2026-02-23`, `dinner`, `A01`：true `2663.7`，pred `2148.9`，error `+514.8`
- `2026-03-09`, `dinner`, `A01`：true `2446.1`，pred `2053.0`，error `+393.1`
- `2026-01-01`, `lunch`, `A01`：true `1164.3`，pred `1377.1`，error `-212.7`

残差统计也能说明这一点：

- 非节假日平均残差：`+10.17`
- 节假日平均残差：`-65.65`

也就是说，模型在普通日期基本围绕 `0` 波动，但在节假日仍存在一定高估倾向。

## 10. 生成 `results.csv` 的推理截图

题目要求展示生成 `results.csv` 的推理截图。这里使用真实终端日志生成了一张可直接放进
writeup 的截图图像：

![Inference terminal screenshot](evidence/inference_terminal.svg)

对应来源文件：

- 截图：`evidence/inference_terminal.svg`
- 原始日志：`logs/run_r2.log`

其中关键证据为：

- 用全量 `10080` 行公开训练集重新拟合，`n_estimators = 6000`
- 成功写出 `submission/results.csv`，行数 `1620`
- `results.csv` SHA256 =
  `1a091f0839ec00a627bdf17a78bf64322901427a239fec2f699529f36bb33f95`
- 格式校验通过

## 11. 验证与复现说明

### 11.1 运行环境

- 执行者/环境归属：队友 `Chenyu_Liu` 使用的 Linux 服务器环境；不同于 `rmqg` 本机 Arch Linux/RTX 4070 环境，也不同于 `air_3912` 的 Windows/RTX 4060 环境。
- OS：`Linux 5.15.0-139-generic x86_64 GNU/Linux`
- Python：`3.8.10`
- CPU：`64` cores
- CPU 型号：`Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz`
- 机器内存：`187 GiB` total
- 依赖：`numpy`、`pandas`、`matplotlib`、`lightgbm`

### 11.2 复现命令

```bash
python -u src/run.py --mode all
```

这条命令会完成：

1. 按 `470/90` 的时间切分训练 validation 模型
2. 输出本地 validation 预测与图表
3. 用全量训练集重新拟合
4. 生成 `submission/results.csv`
5. 调用 `dataset/tools/check_format.py` 做格式校验
6. 打包 `submission/NS-2026-01-answer.zip`

### 11.3 关键文件

- 代码：`src/data.py`、`src/run.py`
- validation 分数摘要：`evidence/val_scores.txt`
- 预测曲线与残差图：`evidence/curve_by_area.png`、`evidence/residuals.png`
- 训练 / 推理日志：`logs/run_r2.log`
- 最终结果文件：`submission/results.csv`

## 12. 公开公式 / 外部数据 / AI 工具边界说明

### 12.1 公开公式

只使用了题目公开的官方评分公式。本地 scorer 实现在 `src/data.py` 的 `score()` 中，
按 `MAE`、`RMSE`、`MAPE` 三项拆分计算。

### 12.2 外部数据

**未使用外部数据。**

只使用了以下官方公开文件：

- `dataset/train.csv`
- `dataset/test.csv`
- `dataset/calendar.csv`
- `dataset/weather.csv`
- `dataset/menu.csv`

### 12.3 AI 工具

AI 工具主要用于：

- 代码整理与补全
- 日志总结
- Markdown writeup 排版

边界说明：

- AI 没有提供隐藏测试标签。
- AI 没有引入任何外部私有数据。
- 最终 `results.csv` 是由本地 `src/run.py` 脚本生成。

### 12.4 AI 使用声明

- 官方等级：A1
- 实际使用：代码辅助 / 报错解释 / Writeup 排版
- AI 是否接触完整题面：否（解题和最终提交生成阶段）
- AI 是否接触测试输入：否；最终 `results.csv` 由队友在本地服务器运行脚本生成，赛后 writeup 整理阶段只用包内日志和截图核对 hash 与分数
- AI 是否接触提交反馈或排行榜反馈：解题阶段否；赛后整理时接触最终分数、提交截图和 SHA256，用于写明提交信息
- AI 是否生成或修改最终提交：否；最终预测由 `src/run.py` 在本地执行
- 是否使用商业 API、闭源远程模型或托管式 Agent 参与解题或最终提交生成：否
- 人工核对方式：所有分数、哈希、命令、文件路径均已根据本地日志、平台截图和输出文件核对

### 12.5 Writeup 写作辅助声明

- 是否使用 AI 辅助撰写或润色：是
- 使用工具：Claude CLI / `mimo-v2.5-pro`、Codex
- 使用范围：语言润色、Markdown 排版、根据本队实验记录整理段落、检查缺项
- AI 接触材料：草稿、代码片段、训练日志、提交记录截图、SHA256 输出
- AI 是否生成新的实验结果、验证分数或复现命令：否（未生成新的实验结果或验证分数；复现说明仅按既有代码、日志和包内路径整理/校对，不生成新的平台提交）
- 人工核对方式：由队伍成员核对事实、代码、日志、分数、hash 和复现步骤

## 13. 证据材料

- 平台最终提交记录：`evidence/platform_submission.png`
- 运行环境：`evidence/environment_terminal.svg`
- 训练与验证日志：`evidence/train_val_terminal.svg`
- 推理与格式检查日志：`evidence/inference_terminal.svg`
- 最终文件 SHA256：`evidence/sha256_terminal.svg`
- Validation 分数摘要：`evidence/val_scores.txt`
