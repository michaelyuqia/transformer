# Task B · Who should handle a hotel guest's request?

**The staff tags helped later than we expected.** Early on, all three models were close to guessing. At update 400, models trained with useful issue tags routed 73.4% of test messages correctly, compared with 50.9% for unrelated tags and 52.8% for routing records alone. These are simulated messages with synthetic labels.

## The hotel problem

A hotel has a record showing that housekeeping handled **“the sink is dirty.”** Staff also tagged **“the sink is grimy”** as a dirt issue, but nobody recorded which department handled it. A new guest writes **“the bathtub is grimy.”** Can a small model send the request to housekeeping?

In this hotel's policy, housekeeping handles dirt and stains. Maintenance handles damage and loose fittings. A bathtub can need either team. The model must learn from the description. Each word starts with a random embedding. The model comes with no knowledge that dirty and grimy mean similar things.

## What changed between groups?

| Group | What the model sees during training | Why include it? |
|---|---|---|
| Useful tags | Dirty and grimy share a tag. Broken and cracked share another. | Test whether grouping similar problems helps. |
| Unrelated tags | Dirty and broken share a tag. Grimy and cracked share another. | Same messages and tag counts. The grouping gives no reliable clue about the department. |
| Routing only | Repeat known department examples instead of asking for tags. | Compare against using only the records the hotel already has. |

The unrelated control uses exactly the same four label IDs as the useful condition. Their names mean nothing to the untrained model. We also reversed the assignments of those four IDs in both groups.

## Prediction and method

[Before training](https://github.com/michaelyuqia/transformer/blob/3188159a5c6a3b5726e9044925f919974660de0c/provenire/hotel/PLAN.md), we predicted lower **early** department loss with useful tags. Learning the same tag could make dirty and grimy produce similar predictions because both questions update the same word embeddings. The model could also memorize tag answers without transferring them.

- **Data.** Four fixtures and 16 descriptions. Eight descriptions have routing records for all fixtures. All 16 receive tags on sinks and mirrors in both tag groups. The 16 test messages combine the remaining eight descriptions with bathtubs and shelves. No department record for those descriptions enters training. A second split reverses which words have routing records.
- **Controls.** The two tag groups differ only in their tag answers. The routing-only group never encounters the eight unassigned words in its training inputs, so it cannot isolate the effect of label meaning by itself.
- **Training.** Task A NumPy Transformer, random weights, one head, width 32, five input positions, SGD at 0.15, full next-token loss. Each of 400 updates processes eight routing examples and eight secondary examples. Ten matched seeds × two splits × five conditions (two tag groups with two ID assignments each, plus one baseline) give 100 runs.
- **Measurement.** The primary outcome was loss on the correct department averaged at updates 25, 50, 75, 100, 125 and 150. Lower is better. We averaged splits and ID assignments within each seed before comparing seeds. Accuracy uses the top prediction across all 30 vocabulary tokens.

## Results and failed prediction

| Measure | Useful | Unrelated | Routing only |
|---|---:|---:|---:|
| Early loss | 0.8424 | 0.8435 | 0.7828 |
| Early accuracy | 50.1% | 50.1% | 50.2% |
| Step 250 accuracy | 54.1% | 52.0% | 50.0% |
| Step 300 accuracy | 62.2% | 52.3% | 52.8% |
| Step 400 accuracy | 73.4% | 50.9% | 52.8% |
| Step 400 loss | 0.5508 | 1.0358 | 1.0726 |

The planned early difference was −0.00107 nats, with a paired standard deviation of 0.00231. Only six of ten seeds favored useful labels. The experiment gives little support for a meaningful early benefit. The later gap is a separate finding.

**Measurement check.** Restricting choices to the two departments gave the same early and final accuracy averages. The model was not simply losing points for predicting words outside the department list.

**Design check.** Tests verify that none of the test descriptions appear in routing records and that tags are absent from the routing prompt. At step 400 the useful group beat the unrelated group in all four split and label configurations. Across seeds, it won nine comparisons and tied one. Its accuracy ranged from 43.8% to 100% after averaging within seed.

**Learning check.** Early training accuracy on the four tags was only 25.8% in each tag group, near chance. By step 400 it reached 78.3% for useful tags and 73.3% for unrelated tags. This timing is consistent with transfer developing after tag learning begins. It does not prove that mechanism.

## What this means for Provenire

A useful annotation may connect two ways of reporting the same issue when only one has a recorded outcome. The pilot supports testing that idea with real staff. It cannot establish a commercial benefit, a saving in training time, or the value of human authorship. All descriptions in the tag groups were familiar by evaluation, and every message used one template. Would the late gap persist with natural phrasing, different controls or a longer run?

## Reproduce

From the repository root with NumPy installed, run:

```sh
python3 -m unittest -v
python3 -m provenire.demo
python3 -m provenire.experiment
python3 -m provenire.summary
```

The demo follows one request. In that example even unrelated tags happen to get the final answer right. The full experiment rewrites [all checkpoint data](hotel/metrics.csv). See the [training code](experiment.py), [analysis](summary.py) and [tests](../test_provenire.py). AI assisted with design, implementation, execution and analysis.
