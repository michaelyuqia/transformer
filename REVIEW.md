# Technical review practice / 答辩练习

Close the notes. Explain one example aloud, predict one change, then run it. Use your own words. AI helped write this practice sheet.

## 1. Walk a single prediction through the code

Run `python3 lab.py batch` and `python3 lab.py trace`. Follow the question mark at index 8 in [model.py](model.py). The target is the next token. The answer also occurs earlier in the context.

| Code | What happens |
|---|---|
| `batch` in [day1_tokens.py](day1_tokens.py) | Convert words to IDs. Shift the targets one place left so each input predicts what follows. |
| `h = p["E"][x] + p["P"][start:end]` | Look up learned vectors for identity and position. |
| `scores`, `future`, `a` | Compare each query with keys. Hide future positions before softmax. Attention weights mix the values. |
| `r = h + a @ v` | Add the information gathered from context to the original vector. |
| `m`, `z` | The same MLP transforms each position separately, expanding 32 features to 64, applying tanh and projecting back to 32. The residual addition keeps a direct path for information and gradients. |
| `logits = z @ p["U"]` | Produce 13 raw scores per position. Softmax gives probabilities. |
| `loss_and_grad` | Cross-entropy penalizes low probability on the actual next token. Average over all 12 sequences and 10 positions. |
| `dl` through `return g` | Work backward to compute how each weight affects loss. Check a gradient by nudging a weight up and down and measuring the loss change. |
| `update` in [lab.py](lab.py) | SGD subtracts the scaled gradients. The Shakespeare run uses Adam, which tracks running averages of gradients and squared gradients to scale updates. |

**记住区别** Attention 在位置之间传信息，MLP 在每个位置加工信息。Backward 算梯度，optimizer 用梯度改参数。

Keep the runs separate. The color exercise uses 12 sequences × 10 positions. Shakespeare uses 12 × 48 characters per update and width 48. Provenire reuses the architecture with fresh weights, width 32, and 16 histories × 2 views × 5 positions. The two views share the same history.

## 2. Live change / 现场改变量

Predict what happens to the gradient, weight and loss when the learning rate is zero. Run from the project root, then change only `lr` to `0.15` and rerun in a fresh process.

```sh
python3 - <<'PY'
from lab import train, objective, update, p
lr = 0.0
before = objective(train)[0]
g = objective(train, True)
old = p["E"].copy()
update(g, learning_rate=lr)
print("Largest absolute embedding gradient", abs(g["E"]).max())
print("Largest embedding change", abs(p["E"] - old).max())
print("Loss before and after", before, objective(train)[0])
PY
```

At zero, gradients still exist. The weights and loss stay fixed. At 0.15 the first step reduces loss on this batch. A lower training loss alone says little about unseen examples.

## 3. Defend the evidence / 解释证据

- **Why did uppercase K crash validation?** Compare train and validation character sets. A fixed printable ASCII vocabulary plus newline gives K an ID. Its use in context still has to be learned. See [test_text.py](test_text.py).
- **How could all four answers be correct while loss rose?** Run `python3 diagnose.py`. The first color must be guessed before it appears. The answer can use the earlier color. At step 800 the first color accounts for 99.63% of total held-out loss. Separating metrics fixes interpretation. Overfitting remains.
- **Why cache K and V?** Earlier positions cannot see later tokens, so their keys and values stay valid as the sequence grows. Each new query reads them. This costs memory. Compare identical outputs first, then time both paths under matched settings in [benchmark.py](benchmark.py). The measured speedups apply to those configurations.
- **What did you genuinely wonder about?** Explain your own prior expectation before looking at [the plan](provenire/PLAN.md). Distinguish the assumptions built into the data from the behavior learned during training. Be candid about which ideas AI suggested.
- **Why mislink the records?** It preserves the number of visible and absent observations per surface while removing their relationship to individual histories. A scan-only comparison also changes what tokens are available.
- **What would convince you to pay for annotations?** Compare the cost and held-out performance of linked records with a simple rule on independently reviewed real objects. Hold out entire works. Record visibility, uncertainty and artist intent separately. A studio photograph establishes only what was visible at a particular time.

**自测** 如果上线时没有旧照，哪一列结果才与你的产品有关？如果只看旧照的简单规则表现更好，你会如何向团队解释继续训练模型的价值？
