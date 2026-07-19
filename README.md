# Gemma 3 270M SVG Logo LoRA

本仓库使用 ms-swift 对 Gemma 3 270M 进行 LoRA 微调，使模型根据详细描述生成 SVG 徽标。`eval_self.py` 可从完整 `valid.jsonl` 复现基座、最终 LoRA Raw，以及独立的 XML repair 工程指标。

## 1. 仓库内容

```text
adapter/                    最终 checkpoint-351 的 LoRA 推理文件
reward.py                   冻结的程序化 SVG reward v1.0.0
train_config.yaml           最终复杂度受限 SFT 的真实配置记录
svg_loss_scale_plugin.py    最终训练阶段使用的结束标记加权插件
results.json                完整验证集自评及逐样本 Raw 输出
report.md                   方法、实验、案例与局限性分析
eval_self.py                基座、LoRA Raw 与 repair 的统一复现入口
repair_svg.py               确定性 XML 结构修复
requirements.txt            主要 Python 依赖
```

基座模型权重和数据集不提交到 GitHub，需要按下面步骤准备。

## 2. 创建环境

以下命令在仓库根目录执行。推荐 Python 3.12 和独立 Conda 环境。

```powershell
conda create -n gemma-svg python=3.12 -y
conda activate gemma-svg
python -m pip install -U uv
python -m uv pip install -r requirements.txt --torch-backend=auto
```

`--torch-backend=auto` 会根据运行平台选择 PyTorch 后端。若自动选择失败，可按机器类型改为 `cpu` 或相应 CUDA 后端。正式报告结果使用 ms-swift 4.4.0、PyTorch 2.13.0+xpu、BF16 Intel XPU；其他硬件应能大致复现，但浮点细节和耗时可能不同。

安装后可检查：

```powershell
python -c "import importlib.metadata as m; print('ms-swift', m.version('ms-swift'))"
python -c "import torch; print(torch.__version__, 'cuda=', torch.cuda.is_available(), 'xpu=', hasattr(torch, 'xpu') and torch.xpu.is_available())"
```

注意：ms-swift 4.4.0 的 `swift --version` 不是有效命令，不能用它判断安装失败。

## 3. 准备基座模型

从 ModelScope 下载 `google/gemma-3-270m` 到仓库根目录：

```powershell
modelscope download --model google/gemma-3-270m --local_dir ./gemma-3-270m
```

完成后至少应存在：

```text
gemma-3-270m/
├── config.json
├── tokenizer.json
└── model.safetensors（或同模型的分片权重）
```

## 4. 准备完整验证集

下载作业数据：

```powershell
git clone https://github.com/roboticcam/logo-detailed-prompt.git
Copy-Item -LiteralPath logo-detailed-prompt\valid.jsonl -Destination .\valid.jsonl
```

Linux/macOS 对应命令：

```bash
git clone https://github.com/roboticcam/logo-detailed-prompt.git
cp logo-detailed-prompt/valid.jsonl ./valid.jsonl
```

正式结果使用完整17条，文件 SHA256 为：

```text
dd6bb6998d1b473b6c54805f5339a0e4bfc9e1667a2ac958af1148f3d6889b5a
```

运行前目录应类似：

```text
LLM_Mathematics/
├── adapter/
├── gemma-3-270m/
├── valid.jsonl
├── eval_self.py
├── repair_svg.py
└── reward.py
```

## 5. 一次运行完整自评

在仓库根目录运行：

```powershell
python eval_self.py
```

脚本按以下顺序执行：

1. 加载 Gemma 3 270M 基座，在完整17条 `valid.jsonl` 上生成 Raw；
2. 卸载基座推理实例，加载 `adapter/`，对同一批 prompt 生成微调 Raw；
3. 用 `reward.py` 分别评分基座和微调 Raw；
4. 保留微调 Raw 不变，仅对它的内存副本执行 `repair_svg.py`；
5. 将正式 Raw 对比和独立 repair 汇总写入根目录 `results.json`。

两个模型共享以下解码设置：

```text
template: gemma3_text
do_sample: false（greedy）
temperature: 0
top_p: 1
repetition_penalty: 1.0
max_input_length: 2048
max_new_tokens: 2048
seed: 42
stop_sequences: []
```

默认 `BATCH_SIZE=17`，与提交数字一致。若设备显存不足，可修改 `eval_self.py` 顶部的 `BATCH_SIZE`，但批处理差异可能导致少量生成差异。CPU也能运行，但会明显更慢。

## 6. XML repair 如何使用

### 自动方式：随完整自评执行

无需额外命令。`python eval_self.py` 在完成微调 Raw 后会自动调用：

```python
repair_finetuned_rows(finetuned_rows)
```

`results.json` 中字段含义为：

- `base_model`：基座 Raw 正式指标；
- `finetuned_model`：checkpoint-351 Raw 正式指标；
- `delta`：只比较上面两组 Raw；
- `samples[].finetuned.output`：模型原始输出，repair不会覆盖它；
- `engineering_postprocess`：XML repair 后的独立汇总；
- `engineering_postprocess.counts_as_model_capability=false`：明确禁止把repair结果当作模型原始能力。

查看核心数字：

```powershell
python -c "import json; r=json.load(open('results.json', encoding='utf-8')); print(json.dumps({k:r[k] for k in ['base_model','finetuned_model','delta','engineering_postprocess']}, ensure_ascii=False, indent=2))"
```

### 单独修复自己的 JSONL

`repair_svg.py` 接受每行包含 `generation` 或 `raw_generation` 字段的 JSONL：

```json
{"id": 0, "generation": "<svg xmlns=\"http://www.w3.org/2000/svg\" ..."}
```

运行：

```powershell
python repair_svg.py --input raw_generations.jsonl --output repaired_generations.jsonl
```

输出会同时保留：

- `raw_generation`：原始文本；
- `generation`：修复后的文本；
- `svg_repair.applied`：是否修改；
- `svg_repair.closed_tags`：补充的闭合标签；
- `svg_repair.discarded_trailing_characters`：丢弃的残缺尾部字符数。

repair只删除残缺尾部、处理不匹配闭合标签并补齐已经打开的标签；不会重画图案，也不会新增图形元素。

## 7. 提交结果

| 结果 | mean reward | 有效 SVG | 跑满 2048 token（条数） | 平均输出 token |
|---|---:|---:|---:|---:|
| Gemma 3 270M 基座 Raw | 0.000 | 0/17 | 16/17 | 1948.765 |
| checkpoint-351 Raw | 24.559 | 4/17 | 11/17 | 1565.765 |
| Raw 提升 | +24.559 | +4 | -5 | -383.000 |
| checkpoint-351 + XML repair | 97.051 | 17/17 | 11/17（继承Raw） | 1565.765（继承Raw） |

前三行是正式基座 vs 微调 Raw 核心指标。XML repair 对13/17条输出执行确定性结构收尾，使有效率达到17/17；它属于工程后处理，不代表模型原始能力，也不参与正式提升量。

## 8. 关于训练配置

`train_config.yaml` 记录产生 checkpoint-351 的最后一个复杂度受限 SFT 阶段，依赖 `svg_loss_scale_plugin.py`，并从实验D checkpoint-203继续训练。仓库已经提供最终可加载adapter，但没有提交全部历史checkpoint和训练数据副本，因此该YAML用于准确记录最终超参数，而不是声称只凭本仓库即可从零重放全部四阶段训练。

## 9. 常见问题

- **提示缺少模型或数据**：确认 `gemma-3-270m/`、`adapter/`、`valid.jsonl` 与 `eval_self.py` 位于同一仓库根目录。
- **显存不足**：降低 `eval_self.py` 顶部 `BATCH_SIZE`；正式提交使用17。
- **运行时间较长**：脚本会先跑基座、再跑LoRA，共生成34条、每条最多2048 token。
- **repair数字很高是否代表模型很好**：不代表。正式模型能力只看Raw的24.559和4/17；97.051和17/17是结构后处理。
- **能否从其他工作目录启动**：可以。脚本路径已相对 `eval_self.py` 自身解析，不依赖当前终端目录。

## 10. 已知限制

- Gemma 3 270M容量很小，11/17最终Raw输出仍达到长度上限。
- 自定义reward是代理指标，无法完整衡量审美和语义保真度，存在Goodhart效应。
- 验证集只有17条，数字不代表更广泛提示分布。
- adapter依赖Gemma 3 270M基座；仓库不包含基座权重。
