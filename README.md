# Transformer from scratch · Provenire 3D

[Why did unrelated labels help? / 无关标注为什么也有用？](provenire/MECHANISM.md)

[Data efficiency · Can 48 annotated examples match 96 ordinary ones? / 标注能省一半数据吗？](provenire/BUDGET.md)

[Follow-up · Do training-only labels help? / 只在训练时提供标注有用吗？](provenire/TRANSFER.md)

[Technical review practice and live code change / 答辩练习](REVIEW.md)

## Was this groove intentional? / 这道凹痕是有意留下的吗？

A simulated 3D relief scan shows a groove. A studio reviewer checks the same region in an earlier photo. What does that observation add to the shape alone?

模拟浮雕点云显示了一道凹痕。工作室人员核对了旧照中相同的位置。与只看形状相比，这条记录能多告诉我们什么？

![3D surface samples / 三维表面样例](provenire/relief/patches.svg)

[Task B bilingual report / 双语报告](provenire/REPORT.md) · [Region annotation / 局部标注](provenire/relief/annotation.json) · [Pre-run plan / 原始计划](provenire/PLAN.md) · [Earlier hotel study / 酒店实验存档](https://github.com/michaelyuqia/transformer/tree/c2a412cdfb4abbb62b2a3ef1a6a3ad0d70085ce4/provenire)

```sh
python3 -m provenire.demo
```

The demo holds geometry fixed and changes only the evidence. All observations and histories are simulated. The Transformer consumes measured features. No real photographs or artists’ statements were used.

演示固定三维几何，只改变档案记录。模型读取从点云提取的特征。全部历史和观察均为模拟，未使用真实作品照片或艺术家陈述。

## Task A · Model and inference experiments

A NumPy Transformer trained from random weights on a Shakespeare excerpt. The same implementation also runs a 16-sentence exercise where each prediction can be checked by hand. Neither path uses autograd.

![Training loss and KV cache measurements](results/run.svg)

## Reproduce the text experiment

From the project directory with Python 3.12 and NumPy 1.26.2 (tested), run the following commands. The excerpt is included for offline training. The training command replaces the local text checkpoint, loss log and sample. The benchmark refreshes the timing log.

```sh
python3 -m unittest -v
python3 train_text.py
python3 benchmark.py
# Optional, with matplotlib installed
python3 plot.py
```

### Model and data

[model.py](model.py) implements the forward and backward passes. [train_text.py](train_text.py) trains one causal head, one block, 48 features, a 96-unit tanh MLP and 48 positions. The 27,648 weights include separate token and position embeddings. Adam uses a learning rate of 0.003, betas 0.9 and 0.999, and epsilon 1e-8. Seed 7 initializes the model. Seed 8 samples training windows. Each of 2,000 updates scores 12 × 48 targets, for 1,152,000 predictions including repeated windows.

[Source](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) · William Shakespeare, Tiny Shakespeare via Andrej Karpathy's char-rnn, first 1,600 lines with a final newline. The included excerpt has SHA-256 `d665afb83efe7987f63adefabde299734d24ba0677153428c12565881ad8da5e`.

The split is contiguous, with 38,349 training characters and 4,262 validation characters. Split first, then sample windows within each part. Validation scores 4,224 targets in 88 fixed blocks, resetting context at each block. The train probe uses the same schedule on the start of the training text. Validation selected the best checkpoint every 100 updates. There is no independent test set for this run.

| Predictor | Validation loss in nats per character |
|---|---:|
| Random initialization | 4.6195 |
| Bigram with 0.1 added to every count | 2.4358 |
| Transformer at update 2,000 | 2.0290 |

[Loss log](results/loss.csv) · [Generated sample](results/sample.txt) · [Technical walkthrough](WALKTHROUGH.md)

The bigram uses only the preceding character and the same validation targets. The Transformer achieved validation perplexity 7.61. Its sampled dialogue contains word fragments and invented words. The evaluation measures short-range prediction on a small excerpt.

### Debugging a validation-only character

A vocabulary built from training text alone failed with `KeyError: 'K'` at zero-based validation offset 3,948. Comparing the two character sets isolated uppercase K as the only unseen character. The fix was to specify the 95 printable ASCII characters plus newline up front. That makes K representable without inspecting validation to build the vocabulary. The model still has no training examples of K. Other Unicode inputs require a different tokenizer.

Run `python3 -m unittest test_text.TextTests.test_validation_only_character` to check the failing case. The suite also compares every gradient entry of a reduced model against finite differences, with repeated token IDs and unused positions.

### Inference with a KV cache

[benchmark.py](benchmark.py) generates 16 greedy characters per sequence from fixed validation prompts. Each cell compares the same saved weights, checks all token IDs and logits, warms both paths five times and alternates their order over nine trials of 20 batches per path. Median milliseconds include prompt processing and array allocation. Throughput counts generated tokens across the whole batch. KV bytes count only the two final float64 arrays, excluding temporaries and other memory.

| Batch | Prompt | Full ms | Cached ms | Speedup | Cached tokens/s | KV bytes |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 0.764 | 0.448 | 1.71× | 35,713 | 14,592 |
| 1 | 16 | 1.144 | 0.467 | 2.45× | 34,254 | 23,808 |
| 1 | 32 | 1.759 | 0.523 | 3.36× | 30,575 | 36,096 |
| 4 | 4 | 1.887 | 0.694 | 2.72× | 92,169 | 58,368 |
| 4 | 16 | 3.189 | 0.799 | 3.99× | 80,108 | 95,232 |
| 4 | 32 | 5.617 | 1.112 | 5.05× | 57,557 | 144,384 |

[Measurements](results/benchmark.csv) from one Apple Silicon CPU run. All generated IDs matched. The maximum absolute logit difference was below 1.6e-14. The baseline recomputes every position in the entire block, including the MLP and logits. The speedup measures all avoided work against this simple baseline. It does not isolate the cost of K and V projections. Longer contexts and different hardware need separate tests.

## Small teaching example

A one-block causal language model with 8,320 trainable parameters. NumPy handles matrix operations. The code implements attention, backpropagation, SGD and cached decoding directly.

Given `violin is red`, the model learns to complete `. what color is violin ? red .`. The tiny dataset makes it possible to inspect every prediction and see exactly where the model fails.

## Run in Cursor

Open this directory and use the integrated terminal. Tested with Python 3.12 and NumPy 1.26.2. If NumPy is missing, run `python3 -m pip install -r requirements.txt` in your Python environment.

### Day 1 · Follow one training step

```sh
python3 day1_tokens.py --quiz
python3 lab.py batch
python3 lab.py trace
python3 -m unittest -v
```

1. In [day1_tokens.py](day1_tokens.py), compare the slices in `batch`. Each 11-token sentence supplies 10 input-target pairs. Twelve training rows give 120 predictions per update.
2. In [lab.py](lab.py), follow `forward`, `objective` and `update`, stepping into the shared functions in `model.py`. Set a breakpoint at each function. Trace the first row at index 8, where the question mark predicts the color.
3. Change the learning rate to zero for one trace. Predict which numbers should stay fixed, then restore 0.15 before training.

| Operation | Shape | What happens |
|---|---|---|
| Token and position lookup | 12 × 10 × 32 | Add a learned word vector to a learned position vector. |
| Self-attention | 12 × 10 × 10 | Score queries against keys, divide by √32, mask future keys and normalize each row. Mix values and add the input. |
| MLP | 12 × 10 × 64 → 12 × 10 × 32 | Apply two linear maps with tanh between them. Add the residual. |
| Logits | 12 × 10 × 13 | Score each vocabulary entry at every position. |
| Loss | scalar | Average the negative log probability of the next token over 120 positions. |
| Backward | one gradient per parameter | Start with (probability − one-hot target) / 120. Apply the chain rule through both residual paths. Sum repeated embedding gradients. |
| SGD | same shapes as weights | Subtract learning rate times each gradient. |

The model uses a single attention head, fixed length 10, and no layer normalization, biases or dropout. The numerical check compares one derivative per parameter matrix against a centered finite difference.

### Day 2 · Train, diagnose and benchmark

```sh
python3 lab.py train
python3 generate.py violin red
python3 diagnose.py
python3 lab.py bench
```

Training and benchmarking each start at seed 7 and write a fresh local `model.npz`. Generation loads that checkpoint. The diagnostic runs its own training loop.

## Debugging the validation result

Four objects and four colors give 16 sentences. One combination per object is held out. Accuracy measures only the answer after the question mark, with the preceding text supplied. Loss covers every position.

| Step | Train loss | Held-out loss | Held-out answers |
|---:|---:|---:|---:|
| 0 | 2.7616 | 2.7701 | 1/4 |
| 50 | 0.4634 | 0.4947 | 0/4 |
| 200 | 0.3482 | 0.5375 | 0/4 |
| 800 | 0.1118 | 0.7054 | 4/4 |

Why did loss rise from step 200 to 800 as answers improved? [diagnose.py](diagnose.py) averages loss separately at each position. At step 800, predicting the first color after “violin is” accounts for 99.63% of held-out loss. Each object's held-out color was absent for that object during training. The model learns to give it very little probability. After the question mark the color is already in context, so copying it is easy.

The fix was to report both metrics and isolate the answer position. Its loss was 0.0160 versus 7.0277 for the first color. This resolves the evaluation ambiguity. The model still overfits the first-color distribution. Four synthetic examples provide limited evidence of generalization.

## Inference experiment

Full decoding recomputes the entire prefix. Cached decoding reuses earlier keys and values and advances the position offset. Both generate eight tokens from each of four three-token prompts. Before timing, the benchmark checks all generated IDs and all logits. It warms up each path 10 times, alternates the timing order, and reports the median of nine trials of 100 batches each.

| CPU run on Apple Silicon | Median ms per batch |
|---|---:|
| Full prefix | 0.4214 |
| KV cache | 0.2639 |

Observed speedup was 1.60×. The maximum absolute logit difference was 4.44e-15. Timing includes Python and array allocation. The cache uses concatenation, so it copies older arrays. These short sequences do not establish performance for larger models or longer contexts.
