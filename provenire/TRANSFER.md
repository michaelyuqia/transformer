# Does a training-only label help when the record is missing?

[Data efficiency · Can 48 annotated examples match 96 ordinary ones? / 标注能省一半数据吗？](BUDGET.md)

**A useful label beat an unrelated label. Repeating the main question gave lower early loss than either labeling strategy.** All predictions used scan features alone.

**有用的标注胜过无关的标注。但在训练初期，把相同预算用来重复练习主问题，平均损失更低。** 测试时三组都只能看扫描特征。

[Plan committed before training](https://github.com/michaelyuqia/transformer/blob/5afac448f2fbee2be951c294b857069dffa0ca1f/provenire/TRANSFER_PLAN.md) · [Code](transfer.py) · [720 measurements](relief/transfer.csv) · [Tests](../test_transfer.py)

## What changed / 这次改了什么

In the [photo experiment](REPORT.md), two identical grooves could have different histories. A missing photograph can contain facts no scan can recover. Here we ask about a **repeatable pattern**. Imagine a scanner that outputs profile codes. The model sees a code such as profile3, depth and angle. Can a training exercise that groups codes by shape help it predict whether a mark was intentional or appeared later?

上次研究的是某件作品独有的历史。这次研究的是可以跨样本学习的规律。假设扫描仪输出一个轮廓编号，模型还知道深度和角度。如果训练时额外教它哪些编号对应直线、哪些对应波浪线，它能否更快学会判断痕迹的来源？

We assigned four fictional codes to each shape in the earlier simulation. Each code appears at 16 depth–angle combinations. We held out four combinations per code. Each combination has 16 hypothetical histories, with a 12-to-4 split favoring intentional for straight and later for wavy. This gives a 75% scan-only ceiling. The 1,536 training and 512 evaluation rows reuse simulated geometry. They are neither independent artworks nor new scans. This setup tests familiar codes in new combinations. It cannot test whether a model recognizes an unseen profile.

Each batch contains 16 histories twice. First ask about origin. Then ask one more question:

| Second exercise | What the model learns |
|---|---|
| Shape | Assign a group token shared by the four codes of the same shape. |
| Unrelated | Assign the same two group tokens, with two straight and two wavy codes per group. |
| Repeat | Answer the same origin question again. |

Shape and unrelated use identical prompts and differ only in auxiliary targets. Both mappings are deterministic and balanced. The repeat comparison fixes token count but doubles origin targets. Each of 20 seeds uses matched weights and samples across arms. The Task A model starts fresh with one head, width 32 and SGD at 0.15. All positions contribute to training loss. Evaluation scores the final origin answer only.

## Results / 实验结果

| Training exercise | Early loss ↓ | Early accuracy | Step 300 loss ↓ | Step 300 accuracy |
|---|---:|---:|---:|---:|
| Shape / 形状标注 | 0.7609 | 54.44% | 0.6184 | 69.77% |
| Unrelated / 无关分组 | 0.7675 | 53.11% | 0.6491 | 63.20% |
| Repeat / 重复主问题 | **0.7270** | 53.71% | 0.6238 | 68.67% |

Early means six checkpoints from step 25 through 150, averaged within seed. The planned measure includes all vocabulary tokens. Loss rewards assigning more probability to the correct answer. Accuracy only checks which token ranks first.

- **Primary test.** Shape minus unrelated was −0.00664 nats (paired SD 0.01080, 13/20 seeds lower, 95% bootstrap interval −0.01149 to −0.00231). This supports a small benefit of the grouping in this setup. Both groups learned their extra task, reaching 90.63% and 94.06% auxiliary accuracy at step 300.
- **Practical alternative.** Shape minus repeat was +0.03384 early (SD 0.02872, 3/20 lower, interval +0.02128 to +0.04571). At step 300 the difference was −0.00546 (12/20 lower, interval −0.02276 to +0.00987). The final comparison is inconclusive. Intervals describe variation across seeds on one synthetic design.

![Origin loss for all tokens and restricted to two choices](relief/transfer.svg)

## Why did repeating win early? / 为什么重复练习前期占优？

At step 25, the shape model put 78.02% of its probability on the two valid origin answers, compared with 96.89% for repeat. It could rank the right answer first and still waste probability on other words. Restricting both models to the two valid answers reversed the early loss ordering. Shape scored 0.6928 versus 0.7131 for repeat. The original all-token result stands. This diagnostic locates the penalty in probability assigned outside the valid answers. It does not establish which internal mechanism caused it.

第 25 步，形状组只把 78.02% 的概率放在两个有效答案上，重复组是 96.89%。即使正确答案排第一，模型仍可能把大量概率分给其他词。限制成二选一后，形状组前期平均损失更低。我们保留实验前定好的全词表指标，同时报告这个差别。

## Implication for Provenire / 下一步

For an open response, report full-vocabulary performance. If the product only offers two buttons, evaluate a constrained classifier explicitly in a new study. A useful next control would let both tasks use separate answer heads and test whether the early penalty shrinks. Real studio work would need independently labeled artworks, splits by artwork and annotation costs. A synthetic grouping cannot establish artist intent, annotation return on investment or permanent retention.

如果产品只有两个选项，下一次可以预先指定二选一为主要指标。还可以让两道题分别使用独立的输出层，验证早期损失差距能否缩小。真正决定是否付费采集标注，还需要独立审核的真实作品、按作品划分的测试集和采集成本。

AI assisted with design, implementation and analysis. From the project root, the summary reads the saved data. Training and plotting regenerate their respective files.

```sh
python3 -m unittest
python3 -m provenire.transfer
python3 -m provenire.transfer_summary
python3 -m provenire.transfer_plot
```
