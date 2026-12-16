# Task B · Do training-only labels help a model learn a technique?

**Written before the first run.** This is a synthetic pilot for Provenire. No artist records or expert judgments enter the experiment.

Consider a bowl with a spiral ridge. The target is a technique such as coiling. A second training question asks which broader process family the cue belongs to, such as building. At evaluation the model sees the form and cue only, followed by the technique question. It never gets the family as a hint.

**Question.** Does aligning the auxiliary family labels with the technique improve early predictions on unseen combinations of familiar forms and cues?

**Hypothesis.** Consistent family labels will lower early technique loss relative to equally learnable but unrelated labels. Shared cue embeddings may acquire a useful grouping before the model learns the finer distinctions. A competing possibility is that both tasks compete for the same small attention head.

## Controlled design

- Four techniques, four cue tokens per technique and four forms yield 64 possible pairs. Hold out one form per cue in a balanced rotation. Train on 48 pairs, evaluate on 16. All mappings are invented for this exercise. Each cue uniquely determines its technique.
- Pair every technique example with a separate family question about the same object. In the aligned arm, two techniques map to each family. In the control arm, assign two cues per technique to each family deterministically. This keeps both family counts equal and avoids random contradictions for a fixed cue.
- Only the auxiliary targets change. Hold the vocabulary, initial weights, sample order, prompts, number of predictions and evaluation rows fixed within each seed. Use Task A's model with 32 features, one head, full next-token loss and SGD at 0.15. Run seeds 0 through 9, 500 updates, 12 pairs per update.
- Primary metric is mean held-out technique negative log likelihood over updates 25, 50, 75, 100, 125 and 150. Compute aligned minus control per seed. Negative favors the hypothesis. Report mean, spread and direction count. Also track exact top-1 accuracy over the entire vocabulary, late loss, training performance and family accuracy every 25 updates.
- If results conflict, inspect the splits, full-vocabulary probability mass and whether the auxiliary task was learned. A separate diagnostic can compare against omitting auxiliary supervision. Label this as exploratory.
- This isolates label alignment in a toy vocabulary. It cannot establish benefits from human authorship, multimodal data, unfamiliar cues or a production model.
