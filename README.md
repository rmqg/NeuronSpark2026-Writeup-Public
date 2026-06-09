# NeuronSpark 2026 Writeup 公开版

这是 NeuronSpark 2026 参赛 writeup 与解法代码的公开脱敏副本。原始私有仓库中包含仅供审核使用的证据、日志、最终提交压缩包、平台截图和打包产物；这些内容不适合公开，因此没有包含在本仓库中。

## 队伍信息

- 队伍名：`老婆太多了`
- 奖项：NeuronSpark 2026 三等奖
- 公开仓库维护者：`rmqg`

## 目录内容

| 题目 | 目录 | 公开内容 |
| --- | --- | --- |
| NS-2026-00 | `solutions/rmqg-NS-00/` | writeup、源码、配置 |
| NS-2026-01 | `solutions/rmqg-NS-01/` | writeup、源码 |
| NS-2026-02 | `solutions/rmqg-NS-02/` | writeup、源码 |
| NS-2026-03 | `solutions/rmqg-NS-03/` | writeup、源码 |
| NS-2026-04 | `solutions/rmqg-NS-04/` | writeup、源码 |
| NS-2026-05 | `solutions/rmqg-NS-05/` | writeup、源码、配置 |
| NS-2026-06 | `solutions/rmqg-NS-06/` | writeup、源码 |
| NS-2026-07 | `solutions/rmqg-NS-07/` | writeup、公开 `agent.py` |
| NS-2026-08 | `solutions/rmqg-NS-08/` | writeup、源码 |
| NS-2026-09 | `solutions/rmqg-NS-09/` | writeup、源码 |

## 公开范围

包含：

- 各题 writeup 与复现说明；
- 解法源码、小型配置文件和依赖文件；
- AI 使用合规说明：`docs/A1_compliance_log.md`。

不包含：

- 官方公告、比赛要求文档和要求文本提取文件；
- 官方题目数据和比赛提供的工具；
- 平台提交截图及其他审核证据图片；
- 本地日志、运行截图、私有审核记录和服务器路径证据；
- 最终提交的 `results.*` 文件和答案压缩包；
- 模型 checkpoint、生成特征、缓存文件和原私有仓库 git 历史。

部分逐题 README 仍会提到已省略的证据材料或最终提交文件，因为这些 README 最初面向比赛审核撰写。在本公开副本中，这些引用仅作为历史上下文保留。

## 复现说明

每题目录按独立工作目录组织：

```bash
cd solutions/rmqg-NS-XX
```

进入对应目录后，按该题 `README.md` 的说明运行。部分题目需要官方公开数据、生成特征、本地模型或比赛工具；这些内容不在本仓库中重新分发。

## 许可证

除非另有说明，本队原创的 writeup 文本和解法源码按 GNU General Public License v3.0 发布，详见 `LICENSE`。

比赛官方数据、第三方模型权重、第三方数据集和外部工具保留其原始许可证与使用条款，本仓库不对这些内容重新授权。
