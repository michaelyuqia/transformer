# Can 48 annotated examples match 96 ordinary examples?

[Why did unrelated labels help? / 无关标注为什么也有用？](MECHANISM.md)

**We could not establish that half the data was enough.** With 48 examples, the shape exercise beat ordinary repetition on held-out loss in all 24 seeds. Most of that average improvement also appeared with an unrelated exercise.

**这次没能证明标注能省下一半数据。** 同样用 48 条样本，形状标注组在 24 次配对实验中的测试损失都更低。但换成无关的分组练习，也能获得大部分改善。

[Plan before training](https://github.com/michaelyuqia/transformer/blob/0d3718f8a1d4827a8e1cab34284c29b005f96056/provenire/BUDGET_PLAN.md) · [Training](budget.py) · [Analysis](budget_summary.py) · [Tests](../test_budget.py)

## Question and design / 问题与设计

If only a few marks have known origins, a consistent label for each profile might teach the model which profiles to group together. We predicted that 48 examples with shape labels could approach 96 examples without labels.

The [previous study](TRANSFER.md) supplied every scan with all 16 possible histories. This study samples one origin per distinct profile, depth and angle combination. Each seed starts with 96 such examples. We take nested samples of 3, 6, 9 or 12 per profile. Every budget includes all eight fictional profiles. We test on the same 32 unseen combinations, averaging over all 16 possible histories each. These are simulations with a 75% accuracy ceiling. No real scans or reviewers were involved.

For each of 24 seeds we matched initialization and sampled profiles across 12 conditions. Every update uses 16 examples twice. First predict origin. Then predict the shape group, predict a balanced unrelated group, or repeat the origin question. All three use the same Task A architecture, 300 SGD updates and token count. Repetition gives twice as many origin targets. The shape versus unrelated comparison changes only the group targets. No group or photo is provided at evaluation.

上次每种扫描组合都配齐了 16 种可能的历史。这次每种组合只抽取 1 个来源，更接近只知道某件作品一段历史的场景。各组训练预算相同。测试时只给轮廓编号、深度、角度和问题，考查熟悉轮廓的新组合。

## Results / 结果

![Loss and accuracy by training budget](relief/budget.svg)

Mean held-out origin loss in nats at step 300. Lower is better. The last column is a separate two-answer diagnostic.

| Examples and raw results | Shape | Unrelated | Repeat | Smoothed counts |
|---|---:|---:|---:|---:|
| [24](relief/budget_24.csv) | 0.8828 | 0.8853 | 1.4492 | 0.6227 |
| [48](relief/budget_48.csv) | 0.6781 | 0.6962 | 0.7825 | 0.6102 |
| [72](relief/budget_72.csv) | 0.6432 | 0.6706 | 0.6971 | 0.5993 |
| [96](relief/budget_96.csv) | 0.6212 | 0.6559 | 0.6557 | 0.5940 |

Paired loss differences, first minus second. Intervals resample 24 whole seeds 10,000 times on this synthetic design. Other budgets are descriptive.

| Comparison | Mean | Paired SD | Seeds lower | 95% interval |
|---|---:|---:|---:|---:|
| 48 shape vs 96 repeat | +0.0225 | 0.0853 | 10/24 | [−0.0105, +0.0560] |
| 48 shape vs 48 repeat | −0.1043 | 0.0792 | 24/24 | [−0.1383, −0.0771] |
| 48 repeat vs 96 repeat | +0.1268 | 0.1346 | 4/24 | [+0.0774, +0.1832] |
| 48 shape vs 48 unrelated | −0.0180 | 0.0375 | 15/24 | [−0.0327, −0.0035] |

**Decision.** We chose +0.020 nats as a pilot tolerance before training. The upper bound of +0.0560 exceeds it. The interval also includes zero, so we cannot establish that 48 shape is worse either. It had higher mean accuracy (69.27% versus 67.64%). Accuracy checks the winning token. Loss also penalizes confident errors. We kept the planned loss test.

**判定。** 48 条带标注数据的平均准确率更高，但预测损失的差距仍有较大不确定性。按预先设定的标准，不能宣称 48 条可以替代 96 条，也不能断定它一定更差。

## What failed and why it matters / 排查

- **Measurement.** The 48-shape model learned the group task (98.83% accuracy). It assigned 99.20% of probability to the two origin tokens on average. Restricting predictions to those tokens still gave higher loss than 96 repeat (0.6701 vs 0.6503). The gap persists even after excluding other tokens.
- **Training dynamics.** For 48 repeat, training loss fell from 0.5701 to 0.4606 between steps 150 and 300 while held-out loss rose from 0.7202 to 0.7825. This is evidence of overfitting. With shape labels held-out loss went from 0.6907 to 0.6781. At step 25 repeat had led by 0.2436. The answer depends on the training stage.
- **Control.** At 48 examples unrelated grouping also reduced loss by 0.0863 versus repetition, about 83% of the 0.1043 improvement. This descriptive ratio cannot identify a mechanism. It suggests testing whether fewer repeated origin gradients or a second task helps.
- **Simple rule.** A smoothed count of origins per profile ignores depth and angle. At 48 examples it achieved 0.6102 versus 0.6701 for the shape Transformer with the same two allowed outputs. The simulator makes depth and angle irrelevant. The count rule exploits that assumption.

48 条样本反复训练时，训练损失继续下降，测试损失却上升。无关分组也改善了这个问题。按轮廓统计历史比例的简单方法甚至优于模型。因此，不能把全部收益归功于标注的语义价值。

## Next decision for Provenire / 下一步

Use a count baseline before buying extra annotations. Compare an independently reviewed label against a second task with no domain knowledge and an origin-only run with less repetition. Hold out complete artworks and track reviewer time. Here a single group mapping covers many examples. No per-label exchange rate or commercial savings can be inferred.

实际试点应按整件作品划分训练集和测试集，记录专家标注时间，并与简单统计方法比较。这里同一轮廓标签可重复使用，无法推算一条人工标注值多少条数据。

AI assisted with design, implementation and reporting. Training replaces the four budget CSVs. The summary reads saved results and the plot command regenerates the chart.

```sh
python3 -m unittest
python3 -m provenire.budget
python3 -m provenire.budget_summary
python3 -m provenire.budget_plot
```
