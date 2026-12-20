# How many distinct examples can training-only shape labels save?

Written before the budget runs. This is a synthetic follow-up to the profile study. AI assisted with design. We previously saw a small benefit over unrelated grouping but no clear final advantage over repetition.

## Prediction

I expect 48 annotated examples to approach 96 ordinary examples at step 300 and outperform 48 ordinary examples. Each code has a reliable group label even when its few observed origins are misleading. The extra task could support generalization or encourage memorization. In particular the group names have no built-in connection to the origin tokens.

## Define one example

Use the same eight profile codes, four depths and four angles. Previously every input was paired with all 16 possible histories, giving away the exact class proportions. Here one distinct profile-depth-angle combination has just one sampled history. Randomly draw one of 16 histories per training combination, once per seed. The full budget is 96 distinct combinations. Within each profile shuffle its 12 combinations and take nested prefixes of 3, 6, 9 and 12. All budgets see all eight codes. The held-out diagonal stays fixed at 32 combinations, scored against all 16 histories each to measure expected loss. No labels at evaluation.

Repeat the same three arms at each budget. Each history gets an origin question plus either a shape question, an unrelated balanced group question, or another origin question (repeat). The shape and control arms differ only in auxiliary targets. Same Task A model, initialization and token budget within seed. Use 24 fresh seeds 40–63, matched draws of profile and within-profile quantile for every update. Train with SGD 0.15, width 32, 300 updates of 16 pairs. Measure steps 25, 75, 150, 225 and 300. Fewer examples means more reuse.

## Decision before results

Primary endpoint is held-out origin negative log likelihood over the full vocabulary at step 300. For 48 shape versus 96 repeat, require the upper limit of the paired 95% bootstrap interval for the difference to be below +0.02 nats. This pilot tolerance allows about a 2% relative reduction in geometric mean probability of the correct answer. It is a research choice, not a business threshold. For evidence that labels enabled the saving, also require 48 shape to beat 48 repeat (upper limit below zero) and 48 repeat alone to fail the same noninferiority check versus 96 repeat. Report the unrelated-label comparison, accuracy and other budgets descriptively. No selecting the best checkpoint.

Resample whole seeds 10,000 times with RNG 219. Report paired SD and direction count. Inspect training loss, probability on valid origin words, two-choice loss and auxiliary accuracy if the prediction fails. Compare with a simple smoothed profile-count predictor using (count + 1)/(total + 2). Summarize the count predictor as a diagnostic with only two valid outputs. No per-annotation exchange rate, commercial value or generalization to unseen profile IDs follows from this design.
