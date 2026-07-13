# Gemma 3 270M SVG 徽标 LoRA 微调报告

## 1. 任务与方法

任务是让 Gemma 3 270M 根据详细提示词输出单个完整 SVG 徽标。训练使用 ms-swift 和 LoRA；程序化 `reward.py` 作为训练与分析代理指标。老师的私有冻结指标和视觉评审才是真实评分标准，本项目 reward 不等同于真实视觉质量。

最终模型为复杂度受限 SFT 的 checkpoint-351。正式自评使用作业仓库完整 `valid.jsonl` 的 17 条样本，分别运行基座和最终 adapter。老师已说明不要求保留原始 `student_kit`，因此本仓库的 `eval_self.py` 实现等价的完整验证集生成与 reward 自评流程。

## 2. Reward 设计

冻结 reward v1.0.0 总分为 100，主要分项如下：

| 分项 | 满分 | 理由 |
|---|---:|---|
| 单一完整 SVG | 10 | 排除说明文字、Markdown、多个根节点和未闭合输出 |
| XML 可解析 | 15 | 保证结果能被标准 XML/SVG 工具读取 |
| SVG 根元素 | 8 | 防止普通 XML 片段被误认为徽标 |
| xmlns 与 viewBox | 10 | 保证命名空间及统一 256×256 画布 |
| 安全性 | 12 | 禁止脚本、外部图片、事件属性和危险引用 |
| 可见内容 | 12 | 要求至少一个真实矢量图元，避免空 SVG |
| 元素复杂度 | 8 | 惩罚过空或异常庞大的结构 |
| 配色 | 5 | 鼓励有限、可解释的调色板 |
| 几何边界 | 8 | 检查非有限值、负尺寸和明显越界坐标 |
| 非退化 | 5 | 检查极短文本、长字符循环及高度重复元素 |
| 提示词覆盖 | 7 | 对可可靠匹配的颜色代码与基础形状词做轻量检查 |

`is_valid` 要求单一完整 SVG、XML 可解析、根元素正确、无危险内容且存在可见图元。reward 只依赖 Python 标准库，可独立运行；正式结果只评分 Raw 输出，不调用 XML repair。

这一指标仍可能出现 Goodhart 效应：模型可以通过正确标签、viewBox 和简单图元获得高分，但图案未必美观，也未必完整表达复杂语义。关键词覆盖也只能检查颜色代码和基础形状，不能替代视觉模型。

## 3. 训练与关键实验

训练链路为：

1. 基础 LoRA SFT：rank 8、alpha 16、学习率 2e-4、3 epoch；
2. 结束标记加权 SFT：强化 `</svg>` 和 `<end_of_turn>`；
3. DPO：使用完整闭合输出优于重复/未闭合输出的偏好对；
4. 复杂度受限 SFT：从实验 D checkpoint-203 继续，用 117 条复杂度合格目标训练 351 step，`</svg>` 权重 2、`<end_of_turn>` 权重 4。

最终阶段平均训练 loss 为 0.596162，最终 token accuracy 为 0.835883，耗时 295.39 秒，无 NaN。第一次启用 teacher-forced eval 时在 step 117 进入 eval 后异常结束且没有保存 checkpoint；正式运行关闭训练内 eval，保存 checkpoint-117、234、351，并依据固定验证集真实自回归生成选择 351，而不是依据 teacher-forced loss。

## 4. 基座与微调正式对比

两个模型严格使用相同条件：完整原始 `valid.jsonl`、相同 17 条顺序、ms-swift `gemma3_text` 模板、greedy、temperature 0、repetition penalty 1.0、2048 输出上限、seed 42、无 stop word、无 XML repair。

| 指标 | 基座 Gemma 3 270M | checkpoint-351 | Δ |
|---|---:|---:|---:|
| mean reward | 0.000 | 24.559 | +24.559 |
| 有效 SVG | 0/17 | 4/17 | +4 |
| 跑满 2048 token（条数） | 16/17 | 11/17 | -5 |
| 平均输出 token | 1948.765 | 1565.765 | -383.000 |

基座 17 条均没有形成可解析 SVG，主要是在复述 system 指令或 prompt。微调模型 4 条达到 `is_valid`，6 条由正常结束条件停止，其余 11 条仍跑满上限。所有 reward 分项均从基座的 0 获得正向提升；详细均值和逐样本输出见 `results.json`。

## 5. 微调模型内部实验分析

在此前预算 prompt 的内部对照中，统一重复口径下实验 C Raw 高度重复为 15/17，实验 D Raw 为 12/17，说明 DPO 对部分重复退化有改善。

公平的 2048 上限对照中，实验 D 与复杂度受限 SFT 使用相同预算 prompt：

- 平均输出：1924.82 → 1729.12 token；
- 平均完整图形元素：24.24 → 17.24；
- 自然出现 `</svg>`：3/17 → 5/17；
- Raw XML 可解析：两者均为 3/17。

因此复杂度受限 SFT 的主要作用是缩短输出和减少元素，并带来两条额外闭合；但它没有超过实验 D 在历史 4096 上限下的最佳 5/17。不同 max_new_tokens 下的平均长度不能直接公平比较。

## 6. Stop word 与 XML repair

预算 prompt 的 checkpoint-351 Raw 中，5/17 直接生成 `<end_of_turn>` ID 106，12/17 跑满 2048，ID 1 `<eos>` 为 0/17。`</svg>` stop word 只能在模型已经生成闭合标签后停止，不能提高闭合标签出现概率；独立 Stop-controlled 推理只有 4/17 闭合。

对正式原始 `valid.jsonl` 的 checkpoint-351 Raw 输出执行同一确定性 repair 后，13/17条发生修改，有效 SVG 从4/17提高到17/17，mean reward从24.559提高到97.051。跑满数量仍为11/17、平均输出仍为1565.765 token，因为这两项继承模型的 Raw token 记录。

| 结果 | mean reward | 有效 SVG | 跑满 2048 token（条数） |
|---|---:|---:|---:|
| checkpoint-351 Raw | 24.559 | 4/17 | 11/17 |
| checkpoint-351 + XML repair | 97.051 | 17/17 | 11/17（继承 Raw） |

repair 属于工程后处理，不代表模型原始生成能力。`results.json` 将其放在独立的 `engineering_postprocess` 字段；正式 `base_model`、`finetuned_model` 和 `delta` 仍全部只使用 Raw 输出。

## 7. 前后对比示例

以下两组使用相同 prompt。为控制报告长度只展示输出首尾摘要，完整原始文本位于 `results.json` 的对应 sample。

### 示例 A：样本 0，微调成功

提示词要求暖奶油色圆角徽章、珊瑚色手绘圆环、画笔和彩色颜料旋涡。

基座输出（reward 0，非有效 SVG，361 token）：

```text
You are a professional illustrator working in vector graphics...
Rules: - Output ONLY the SVG...
...feel approachable and fun for children.$$
```

基座只复述指令和描述，没有生成 SVG。

checkpoint-351 输出（reward 100，有效 SVG，814 token）：

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <defs><linearGradient id="creamGrad" ...>...</linearGradient></defs>
  <circle cx="128" cy="128" r="104" fill="url(#creamGrad)"/>
  ...
  <path d="M128 178 ... Z" fill="url(#color)"/>
</svg>
```

它形成了完整、可解析的单根 SVG，结构和配色检查通过；但局部图形较机械，100 分不意味着视觉上完全忠实。

### 示例 B：样本 1，微调仍失败

提示词要求灰蓝色圆形徽章、橙色旭日、深蓝屋顶与人物图形。

基座输出（reward 0，非有效 SVG，2048 token）：

```text
You are an expert logo designer working in clean, scalable vector graphics...
...a simplified roofline made of two bold triangular strokes in deep blue
```

checkpoint-351 输出（reward 0，非有效 SVG，2048 token）：

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <defs><radialGradient id="sunGrad" ...>...</radialGradient></defs>
  <circle cx="128" cy="128" r="104" .../>
  ...
  <path d="M128 178 C128 128 ... C150 60 130 58 128 5
```

微调模型已经进入 SVG 结构并使用相关颜色，但持续重复 path 内容，最终在标签中间被 2048 上限截断。它说明“开始生成 SVG”有所改善，但自然终止仍不稳定。

## 8. 结论与局限性

最终模型相对自己的 270M 基座取得明确代理指标提升：mean reward +24.559，有效 SVG 从 0/17 提高到 4/17，并减少了长度上限命中。DPO 改善了部分重复退化，复杂度训练缩短输出并减少元素。

负面结论同样明确：自然终止问题没有解决，大多数输出仍达到上限；270M 模型容量、219 条原始训练数据、117 条专项数据和17条验证集都很有限。程序化 reward 更关注结构有效性，可能与真实审美及提示词语义保真度不一致。老师在私有测试集上的冻结程序化指标与视觉评审，才是最终质量标准。
