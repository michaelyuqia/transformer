# transformer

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
2. In [lab.py](lab.py), follow `forward`, `objective` and `update`. Set a breakpoint at each function. Trace the first row at index 8, where the question mark predicts the color.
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
