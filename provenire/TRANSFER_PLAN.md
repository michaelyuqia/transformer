# Can a training-only profile label speed up scan-only prediction?

Pre-run follow-up to the photo study. The old inputs already named the shape. Here the model has to learn which of eight opaque synthetic profile IDs belong together. A label describes a repeatable property of a profile. A historical observation can vary even for identical geometry. These are different questions.

**Prediction.** Asking a second question about straight versus wavy profiles should lower early held-out origin loss compared with an equally predictable but unrelated grouping. The label is consistent even when origin varies, so its gradients may teach the shared profile embeddings to group useful cues sooner. Competing possibility: the model simply learns the second task and the two output labels compete with origin predictions.

**Design.** Use the Task A Transformer with fresh weights (one head, width 32, four positions, full next-token loss, SGD 0.15). Split each original shape into four fictional profile IDs. Each has four depths and four angles. Use the original 16 alternative histories per combination with 12 majority and four minority origins. Hold out the diagonal depth-angle combinations for every profile. Test inputs contain only profile ID, depth, angle and origin question. Never provide a shape label or a photo at test. The profile-only majority ceiling is 75%.

Every update samples 16 histories with replacement. Pair each origin question with one of these:

- **shape**: a separate classification question whose answer groups the four straight profiles together and the four wavy ones together.
- **control**: identical question, two profiles of each shape in each group. Select the balanced grouping once per seed. Only auxiliary targets differ in the primary comparison.
- **repeat**: repeat the origin question instead. This measures the practical alternative at equal token budget. It also changes the question and the number of origin targets, so interpret separately.

Use common initial weights, identical minibatches and vocabulary within each of 20 seeds (20–39). Randomly permute profile IDs per seed. Counterbalance group token names by seed parity. Run 300 updates. Score held-out origin predictions every 25 steps.

**Decision.** Average full-vocabulary origin negative log likelihood at steps 25, 50, 75, 100, 125 and 150 within each seed. Report shape minus control, paired SD, number lower and 95% paired bootstrap interval (10,000 resamples of seeds, RNG 731). Require an interval entirely below zero for clear support. Check shape versus repeat separately before claiming an advantage over ordinary training. Also show accuracy, step 300 and auxiliary accuracy. Diagnose answer-token probability mass and loss restricted to the two origins if findings conflict. Keep the original endpoint.

This tests learning per update on a simulation. No new real scans, expert ratings, time savings, unfamiliar profiles or business value are measured. AI assisted with design.
