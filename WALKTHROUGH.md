# Follow a single update

Run `python3 lab.py trace`. These numbers describe the small word model, which uses SGD. The character model uses the same gradients with Adam.

1. **Token.** In the first training row, the question mark is vocabulary ID 1 at position 8. The target at position 8 is blue, ID 2. The shifted target tensor supplies labels only.
2. **Embedding.** Add row 1 of E to row 8 of P. The resulting 32 numbers identify this token at this position. The same token elsewhere shares E but uses another row of P.
3. **Attention.** Compute Q, K and V with three learned projections. Compare query 8 to each key, divide by √32 and mask keys beyond position 8 before softmax. Position 2 contains the earlier blue. Position 9 contains the answer and must receive zero weight. Add the weighted values back to the input.
4. **MLP.** At each position separately, project 32 features to 64, apply tanh, project back to 32 and add the residual. Attention mixes positions. This MLP mixes features.
5. **Logits.** Multiply by U to get 13 raw scores. Softmax converts them into a distribution. Before training, the probability of blue after the first question mark is about 0.0231.
6. **Loss.** The contribution at that one position is −ln(0.0231), about 3.77 nats. The mean over all 120 predictions is 2.7616. Training uses log-sum-exp for numerical stability.
7. **Backward.** For each logit, subtract the one-hot target from the probability and divide by 120. The blue logit has a negative derivative at this position. Backpropagate through U, the MLP and the attention projections. Each residual carries a direct gradient in addition to the transformed path. Use np.add.at so repeated token IDs accumulate every contribution.
8. **Optimizer.** SGD subtracts 0.15 times each gradient. The first coordinate of the violin embedding moves from 0.081061 to 0.083280. Recomputing the same batch yields 2.5376 loss. Adam in the text run tracks bias-corrected first and second moments of each gradient instead.

## Three checks to explain aloud

- Why does teacher forcing work when the answer is in the input? The causal mask prevents access to later positions. The prefix test compares every truncated prefix with its corresponding full-run logits.
- Why can cached decoding reuse old keys and values? A causal prefix cannot change when another character is appended. The new query must use the next absolute position. Once the fixed window fills, the benchmark stops. The longer text sampler recomputes a shifted window.
- Why does a 32-character prompt with 16 generated tokens cache 47 positions? The last generated token has not yet been fed back. Two arrays × 4 sequences × 47 positions × 48 features × 8 bytes gives 144,384 bytes.
