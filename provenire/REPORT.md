# Task B · Does a second label help a model learn ceramic techniques?

**The initial advantage disappeared when we exchanged two label IDs.** In this synthetic pilot, the strongest early performance came from spending both examples on the technique itself. These results leave the benefit of real human annotations open.

## Question and prediction

Should Provenire ask an annotator for a broader process label alongside a specific technique? The [pre-run plan](https://github.com/michaelyuqia/transformer/blob/11cce6e48f6af28890878557c7fcde53ef4235dd/provenire/PLAN.md) predicted that a related second label would reduce early technique loss. Cues sharing a process might learn similar representations before the finer distinctions become reliable.

## What the model sees

For a training example, two separate prompts can share the same cue.

| Input | Target |
|---|---|
| vase spiral_ridge technique? | coiling |
| vase spiral_ridge family? | building |

At evaluation the model might see **bowl spiral_ridge technique?**. It must answer without the family label. Each descriptor is a single arbitrary token with no pretrained meaning. The model has seen this cue on other forms. The task tests recombination, not recognition of new visual features.

The 64 synthetic form–cue combinations split into 48 training and 16 evaluation pairs. In the aligned condition, coiling and slab building share one family, incising and stamping the other. In the unrelated condition, each technique's four cues split evenly between the labels. Both rules are deterministic. The tokens have identical overall counts in the datasets. Only the auxiliary answer changes between conditions.

We reused the Task A NumPy implementation, with fresh weights, 32 features, three input positions, one head and 28 tokens. Each seed used identical initialization and batch schedule across conditions. Each update used 12 pairs of sequences, cross-entropy on all three next-token positions and SGD at 0.15. We evaluated every 25 steps through 500. The primary metric averages technique-answer loss over steps 25–150 within each seed. Lower is better. Results below average ten seeds.

## Results

| Condition | Early loss | Early accuracy | Step 500 loss | Step 500 accuracy |
|---|---:|---:|---:|---:|
| Aligned | 1.3402 | 40.2% | 0.0165 | 100% |
| Unrelated | 1.3776 | 37.2% | 0.0254 | 100% |
| Aligned, IDs swapped | 1.3630 | 39.2% | 0.0190 | 100% |
| Unrelated, IDs swapped | 1.3610 | 39.3% | 0.0246 | 100% |
| Repeat technique only | 0.8792 | 63.5% | 0.0046 | 100% |

**Planned comparison.** Aligned minus unrelated early loss averaged −0.0374 nats (paired SD 0.0510). Nine seeds out of ten favored alignment. Seed 3 went the other way (+0.0488). At step 150 that seed's family accuracy was 50% aligned versus 81.25% unrelated. Both reached 100% by step 500. Early progress depended on the run.

## What challenged the result

1. **Check the metric.** Did one group simply learn to answer with any technique word? Restricting the probability distribution to the four techniques preserved the original early gap (−0.0403). The tests also verify that evaluation pairs are withheld, cue tokens are familiar and the technique prompts contain no family answer.
2. **Check the budget.** In an exploratory comparison we replaced the family question with a duplicate technique question. This improved early loss in all ten seeds. Duplicating a row leaves the averaged gradient unchanged, so this is equivalent to training solely on the 12 technique rows. The same number of positions is processed but the gradient now focuses on one task. It does not measure the cost of collecting new annotations.
3. **Check the label assignment.** We swapped the two family target IDs in both conditions, preserving exactly which cues belonged together. With fixed initial weights the two output columns start differently. The early difference became +0.0020 (paired SD 0.0411), with just four seeds favoring alignment. The original early advantage was sensitive to this arbitrary assignment. These are paired sensitivity checks, not 20 independent seeds.

## Conclusion and next test

The hypothesis did not survive the label swap reliably. A small late loss advantage persisted, but every condition answered all 16 evaluation cases correctly by then. A single cue completely determines each answer, so the extra label adds no information needed to solve this task. We have not isolated why the early effect varied.

For Provenire, the next useful test is to collect authorized expert descriptions of ambiguous objects, record who labeled them and where experts disagree, then hold out entire objects. Compare a direct technique label alone with the same label plus a process description, controlling for text length and annotation time. Define both label permutations before training. The current experiment uses no human labels, images or private studio data.

## Reproduce from the repository root

```sh
python3 -m unittest -v
python3 -m provenire.experiment
python3 -m provenire.summary
```

The experiment rewrites [planned results](metrics.csv), [technique-only comparison](exploratory.csv) and [label swap](swapped.csv). Family accuracy is undefined for technique-only runs. The summary prints paired differences and sample standard deviations. [Implementation](experiment.py) · [Tests](../test_provenire.py)

AI assistance was used to design, implement, run and analyze this pilot. The primary hypothesis was recorded before training. Both follow-up comparisons were added after viewing initial results.
