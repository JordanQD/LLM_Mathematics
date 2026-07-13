# Gemma 3 270M SVG Logo LoRA

本仓库使用 ms-swift 对 Gemma 3 270M 进行 LoRA 微调，使模型根据详细描述生成 SVG 徽标。正式自评比较完整 `valid.jsonl` 上的基座模型和最终 adapter，使用同一 Raw 解码设置及本仓库的 `reward.py`。

## 目录

```text
adapter/                    最终 checkpoint-351 的 LoRA 推理文件
reward.py                   冻结的程序化 SVG reward v1.0.0
train_config.yaml           最终复杂度受限 SFT 的真实配置
svg_loss_scale_plugin.py    train_config 所需的结束标记加权插件
results.json                基座与微调模型的完整验证集自评
report.md                   方法、实验、案例与局限性分析
eval_self.py                复现 results.json
repair_svg.py               确定性 XML 结构修复（工程后处理）
requirements.txt            主要 Python 依赖
```

## 准备模型和数据

安装依赖，并根据运行平台另行安装适合的 PyTorch：

```bash
pip install -r requirements.txt
```

从 ModelScope 下载基座模型，不要将权重提交到 GitHub：

```bash
modelscope download --model google/gemma-3-270m --local_dir ./gemma-3-270m
```

下载作业数据，将原始完整验证集复制到仓库根目录：

```bash
git clone https://github.com/roboticcam/logo-detailed-prompt.git
copy logo-detailed-prompt\valid.jsonl valid.jsonl
```

Linux/macOS 可将最后一行替换为 `cp logo-detailed-prompt/valid.jsonl valid.jsonl`。

## 加载与自评

`eval_self.py` 使用 ms-swift 的 `gemma3_text` 模板加载基座和 `adapter/`，然后依次对同一 17 条验证样本执行 Raw 推理：

```bash
python eval_self.py
```

固定参数为 greedy、`temperature=0`、`repetition_penalty=1.0`、`max_new_tokens=2048`、seed 42；不启用 `</svg>` stop word，不做 XML repair。脚本会重写根目录的 `results.json`。

## 正式 Raw 结果与工程后处理

| 结果 | mean reward | 有效 SVG | 跑满 2048 token（条数） | 平均输出 token |
|---|---:|---:|---:|---:|
| Gemma 3 270M 基座 | 0.000 | 0/17 | 16/17 | 1948.765 |
| checkpoint-351 Raw | 24.559 | 4/17 | 11/17 | 1565.765 |
| 提升 | +24.559 | +4 | -5 | -383.000 |
| checkpoint-351 + XML repair（后处理） | 97.051 | 17/17 | 11/17（继承 Raw） | 1565.765（继承 Raw） |

前三行是正式基座 vs 微调 Raw 核心指标。XML repair 对13/17条输出执行确定性结构收尾，使有效率达到17/17；该行属于工程系统指标，不代表模型原始能力，也不参与正式提升量。

## 已知限制

- Gemma 3 270M 容量很小，11/17 最终输出仍达到长度上限。
- 自定义 reward 是代理指标，无法完整衡量审美和语义保真度，存在 Goodhart 效应。
- 验证集只有 17 条，数字不代表更广泛提示分布。
- adapter 依赖 Gemma 3 270M 基座；仓库不包含基座权重。
