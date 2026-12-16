# Task B · Does additional semantic annotation help a model learn faster?

**Finding.** In a synthetic ceramics task, related labels helped slightly under one label assignment. Swapping the two label IDs erased that early advantage. Training exclusively on technique prediction gave the best early accuracy.

## 1. Question and hypothesis

Can a second training question about a broad process help a small Transformer identify a specific technique sooner? Here, faster means better predictions after the same number of updates. We did not measure annotation cost or elapsed time.

The [plan recorded before training](https://github.com/michaelyuqia/transformer/blob/11cce6e48f6af28890878557c7fcde53ef4235dd/provenire/PLAN.md) predicted lower early technique loss when the extra labels grouped related techniques together. Both questions update the same cue embeddings. Learning a broad distinction might help the model narrow four possible techniques to two before it learns finer differences. Alternatively, the extra task might divert learning from the main question.

## 2. Controlled experiment

For the cue `spiral_ridge`, the model saw two separate training examples.

| Input | Target |
|---|---|
| vase spiral_ridge technique? | coiling |
| vase spiral_ridge family? | building |

At evaluation, a new pairing such as `bowl spiral_ridge technique?` had no family hint. All cues were familiar and each uniquely determined a technique. The model treated each cue as one arbitrary token. The mappings were invented.

Four forms and 16 cues gave 48 training and 16 held-out pairs. We changed only the answer to the family question.

- **Aligned.** Coiling and slab building shared one family. Incising and stamping shared the other.
- **Unrelated.** Within each technique, two cues belonged to each family. Every cue kept a fixed label. Both conditions had balanced family counts.

We reused Task A’s NumPy Transformer with fresh weights, one head, 32 features and SGD at 0.15. Ten paired seeds matched initialization and sample order. Each run used 500 updates of 12 pairs of sequences and all next-token targets. The primary metric was held-out technique loss averaged within each seed at steps 25, 50, 75, 100, 125 and 150. Lower loss means more probability assigned to the correct answer.

## 3. Results

| Condition | Early loss | Early accuracy | Step 500 loss | Step 500 accuracy |
|---|---:|---:|---:|---:|
| Aligned | 1.3402 | 40.2% | 0.0165 | 100% |
| Unrelated | 1.3776 | 37.2% | 0.0254 | 100% |
| Aligned, IDs swapped | 1.3630 | 39.2% | 0.0190 | 100% |
| Unrelated, IDs swapped | 1.3610 | 39.3% | 0.0246 | 100% |
| Technique only | 0.8792 | 63.5% | 0.0046 | 100% |

The first two rows were planned. The last three were exploratory. All 50 runs used the same ten seeds. The initial aligned-minus-unrelated difference was −0.0374 nats (paired SD 0.0510). Alignment helped in nine seeds. Seed 3 went the other way (+0.0488).

## 4. What challenged the result?

**Measurement.** Renormalizing probabilities over only the four technique answers preserved the early gap (−0.0403). This makes a simple shift toward technique words an unlikely explanation. Both conditions learned their family labels by step 500, but they learned at different rates. At step 150, seed 3 scored 50% on aligned family questions and 81.25% on unrelated ones. Balanced labels did not guarantee equal difficulty.

**Design.** We exchanged the two family target IDs in both conditions. Which cues belonged together stayed identical. The new early gap was +0.0020 (paired SD 0.0411). Alignment helped in only four seeds. Different output columns start with different random weights, so the swap can affect early learning. The experiment does not isolate the cause. Averaging both assignments within each seed gave a smaller exploratory gap of −0.0177, favoring alignment in seven seeds.

**Alternative use of the budget.** Replacing each family question with a duplicate technique question lowered early loss in all ten seeds. Duplicating rows leaves their average gradient unchanged. This comparison therefore tests focusing updates entirely on technique prediction. It cannot distinguish the effects of removing a competing objective and giving the technique objective more weight.

## 5. Conclusion and open questions

The predicted early benefit was sensitive to label assignment. A small late loss advantage remained under both assignments, but every condition answered all 16 questions correctly by step 500. The pilot gives no reason to claim that human annotation generally improves learning.

Would the early difference persist across new cue partitions and independent initializations? Did the model actually group related cues internally? A replication should balance label assignments from the start, vary the cue partitions and inspect the learned representations. This study used synthetic tokens, no expert judgments or images, and tested only unseen combinations of familiar cues.

## Reproduce from the repository root

```sh
python3 -m unittest -v
python3 -m provenire.experiment
python3 -m provenire.summary
```

[Implementation](experiment.py) · [Tests](../test_provenire.py) · [Planned runs](metrics.csv) · [Label swap](swapped.csv) · [Technique only](exploratory.csv)

The experiment rewrites the three CSV files. Family accuracy is undefined for technique-only runs. For the exploratory pooled comparison, average the two printed early loss differences for each matching seed before summarizing across seeds.

AI assistance was used for design, implementation, execution and analysis. Both follow-up comparisons were added after seeing the initial results.
