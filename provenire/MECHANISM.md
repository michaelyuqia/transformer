# Did the second task help, or did we repeat noisy answers too often?

**Both mattered in this simulation.** With 48 examples and 32 fresh seeds, reducing the weight on repeated origin answers reproduced about 85% of the unrelated exercise's average loss improvement. That change alone lowered accuracy. Switching from unrelated to shape-based groups improved average accuracy by 6.59 percentage points and lowered loss.

**两种因素都有影响。** 少算一次重复答案的误差，就能获得无关练习带来的约 85% 的平均损失改善，但准确率下降了。把无关分组换成有意义的形状分组，平均准确率又比无关分组高 6.59 个百分点，损失也更低。

[Plan committed before the run](https://github.com/michaelyuqia/transformer/blob/c135d2571dcdf23ea3dd0f00d53e0ba1e4d33670/provenire/MECHANISM_PLAN.md) · [Interventions](mechanism.py) · [Gradient checks](../test_mechanism.py) · [800 measurements](relief/mechanism.csv)

## Why ask this? / 为什么追问

In the [budget experiment](BUDGET.md), even arbitrary groups helped on loss. A scan's origin is noisy by design. Repeatedly training on one observed origin might encourage overconfidence. We predicted that dropping the duplicate answer gradient would recover more than half the gain from the unrelated exercise. The earlier 83% compared unrelated grouping with shape grouping relative to repetition. The new 85% has a different denominator.

上次的 83% 问的是无关分组能获得形状分组多少收益。这次的 85% 问的是减少重复答案的权重，能获得无关分组多少收益。两次使用不同的随机种子。

## Five matched runs per seed / 五组对照

Every update used the same 16 sampled histories twice. The first exercise always asked about origin. For the second exercise we changed one aspect at a time. All 128 token positions stayed in the loss denominator. A zero weight removes the training signal at one position while keeping other coefficients fixed.

| Second exercise | Step 300 loss ↓ | Accuracy ↑ | Two-choice loss ↓ |
|---|---:|---:|---:|
| Repeat origin | 0.8096 | 63.62% | 0.8044 |
| Repeat but ignore second answer | 0.7198 | 59.77% | 0.7148 |
| Ask group but ignore second answer | 0.7196 | 59.77% | 0.7146 |
| Learn unrelated groups | 0.7034 | 62.45% | 0.6944 |
| Learn shape groups | **0.6656** | **69.04%** | **0.6572** |

Each seed used the same training set, initialization and minibatches across conditions. We kept 300 SGD updates, learning rate 0.15 and width 32. Held-out inputs contained profile code, depth, angle and the origin question. The 32 unseen combinations were scored against all 16 possible histories each. See the [budget design](BUDGET_PLAN.md) for sampling.

## Did the prediction hold? / 假设是否成立

The unrelated exercise reduced mean loss by 0.10624. Ignoring the second origin answer reduced it by 0.08982. Their ratio is 84.55%. We tested the difference against half the gain rather than relying on the ratio. Both planned lower bounds exceeded zero. Intervals use 10,000 paired bootstrap samples over 32 seeds. Positive means the second condition improved loss.

| Loss comparison | Mean | Paired SD | Positive seeds | 95% interval |
|---|---:|---:|---:|---:|
| Repeat minus unrelated | 0.10624 | 0.12160 | 26/32 | [0.06567, 0.14974] |
| Reduction from ignoring duplicate minus half the unrelated gain | 0.03670 | 0.08249 | 21/32 | [0.00978, 0.06681] |
| Repeat minus ignored duplicate | 0.08982 | 0.13837 | 23/32 | [0.04508, 0.14033] |
| Ignored duplicate minus ignored group | 0.00019 | 0.00645 | 14/32 | [−0.00193, 0.00251] |
| Ignored group minus unrelated | 0.01623 | 0.04225 | 23/32 | [0.00192, 0.03065] |
| Unrelated minus shape | 0.03777 | 0.04077 | 25/32 | [0.02422, 0.05168] |
| Ignored duplicate minus shape | 0.05418 | 0.05072 | 28/32 | [0.03715, 0.07181] |
| Repeat minus shape | 0.14400 | 0.13197 | 32/32 | [0.10176, 0.19226] |

## The failure case / 失败与排查

| Mean held-out loss | Step 25 | 75 | 150 | 225 | 300 |
|---|---:|---:|---:|---:|---:|
| Repeat | 0.772 | 0.765 | 0.711 | 0.782 | 0.810 |
| Ignore duplicate | 0.796 | 0.734 | 0.702 | 0.716 | 0.720 |
| Ignore group answer | 0.796 | 0.733 | 0.702 | 0.715 | 0.720 |
| Unrelated | 0.948 | 0.751 | 0.707 | 0.709 | 0.703 |
| Shape | 0.951 | 0.750 | 0.693 | 0.681 | 0.666 |

Repetition led early. From step 150 to 300 its training loss fell from 0.582 to 0.485 while held-out loss rose from 0.711 to 0.810. This is consistent with overfitting. Ignoring the duplicate softened the rise but cost 3.86 accuracy points versus repetition. Accuracy checks which token wins. Loss also measures how much probability the correct token gets. Neither metric alone establishes improved calibration.

At step 300 each arm put more than 99% of probability on valid answers on average. The loss ordering persisted with only two choices. We checked weighted gradients against numerical derivatives, independent shorter sequences and changes to ignored targets.

重复练习一开始领先，但后来训练损失下降、测试损失上升。减少重复答案的权重缓解了这种现象，同时准确率下降。限制为二选一后，损失排名仍然相同。

## What Provenire can test next / 下一步

Benchmark a cheap change to how often answers count before paying for expert labels. Then compare expert grouping with an automatic grouping on independently reviewed works, holding out entire artworks and tracking reviewer time. This synthetic task deliberately links shape to origin. It cannot establish the value of human expertise, prove intent or quantify cost savings. The path of interventions matters. Reducing answer weight could also slow learning, so a longer matched run could test whether the advantage lasts.

先测试降低重复答案的权重，再比较真实专家标注和自动分组。按作品划分训练集和测试集，并记录人工耗时。实验人为设定了形状和来源的关系，因此不能直接推算专家标注的商业价值。

AI assisted with design, code and analysis. The summary reads the committed CSV. The last command regenerates it.

```sh
python3 -m unittest
python3 -m provenire.mechanism_summary
python3 -m provenire.mechanism
```
