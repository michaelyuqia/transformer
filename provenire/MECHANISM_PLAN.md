# Why did an unrelated exercise help?

Written before running the new conditions. In the earlier 48-example study the unrelated exercise recovered about 83% of the mean loss gain over repetition. That comparison changed how much the model practiced predicting origin, the question token and the second target. We cannot attribute the whole difference to multitask learning.

**Hypothesis.** Repeating noisy origins encourages memorization. Removing the second origin-answer gradient alone will account for more than half of the improvement from repeat to unrelated grouping. An aligned grouping may add an advantage because it predicts which origin is more common for each profile. A competing explanation is that learning to predict two different question tokens changes shared representations.

## Matched interventions

Use the 48-example budget design, 32 fresh paired seeds 64–95, unchanged 300 updates, 16 pairs per update, SGD 0.15, width 32 and held-out scan-only evaluation. Each pair always starts with the same origin exercise. Vary the second exercise in steps:

1. **repeat**: origin again.
2. **half**: same inputs and targets, zero only the second answer's loss weight. Keep the denominator at 128 positions per update, so all other gradient coefficients stay fixed.
3. **prompt**: change the second question to group, still zero its answer loss. The model learns to predict the question token as part of next-token training.
4. **control**: enable the second answer loss on the balanced unrelated group.
5. **shape**: change only that answer to the aligned shape group.

All share the same initialization, histories and batch indices within seed. The transitions isolate changes along this particular path. They need not be additive causal mechanisms in a different order.

## Test before results

Primary metric is full-vocabulary held-out origin loss at step 300. Require positive repeat minus control and a positive contrast (repeat − half) − 0.5 × (repeat − control), with both paired 95% bootstrap lower bounds above zero. Use 10,000 whole-seed resamples, RNG 219. Report mean, SD and positive count. Also report adjacent loss changes, shape versus half and shape versus repeat as secondary comparisons. Track training origin loss, held-out accuracy, restricted two-choice loss and valid-answer mass at steps 25, 75, 150, 225 and 300. If the result conflicts, check masked gradients numerically, compare both scoring rules and inspect the learning curves. No real annotations or commercial outcome are measured.
