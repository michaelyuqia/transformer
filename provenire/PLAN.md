# Task B · Can staff annotations help a hotel route guest requests?

**Before training.** If the hotel knows who handled “the sink is dirty,” can a staff label connecting “dirty” and “grimy” help it route “the bathtub is grimy”? All sentences and labels are synthetic. This tests transfer from extra supervision under sparse routing records.

## Prediction

Meaningful issue tags should reduce early department prediction loss on words lacking routing records, compared with equally frequent unrelated tags. Both tasks update the same word vectors. If “dirty” and “grimy” are trained to predict the same tag, they may end up producing similar department predictions. A small model could instead memorize separate answers for each question and fail to transfer.

## Design

- Hotel policy assigns dirt and stains to housekeeping, damage and loose fittings to maintenance. Four descriptions per issue and four fixtures. Eight words have department records on every fixture. Eight others have no department records. Rotate which half has records using two complementary splits.
- For each word, train issue tagging on two fixtures and reserve the other two for evaluation. Department evaluation covers 16 new sentences per split, using only words without department records. Neither the tag nor the department appears in the prompt.
- **Useful tags:** four groups based on the issue. **Unrelated tags:** group the first word from each issue together, then the second, etc. Each group contains both departments equally. In split A, words 1 and 3 have routing records for dirt and damage, words 2 and 4 for stains and loose fittings. Split B reverses this selection. Every unrelated group contains one routed and one unrouted word per department.
- **Routing only:** replace tag slots with copies of the same routed examples. This is a practical baseline with no access to the extra descriptions. Only the useful vs unrelated comparison isolates tag alignment.
- Use Task A's one-head NumPy Transformer, width 32, full next-token loss, SGD 0.15, 400 updates. Each update has eight routing rows and eight secondary rows. Match initialization, task order, sampling and vocabulary. Use seeds 0–9, both splits and two label assignments (original and reversed) in all arms. The routing-only arm is invariant to the label assignment and can be reused.
- Evaluate every 25 updates. Primary outcome is mean correct-department negative log probability over updates 25–150 inclusive. Average over splits and label assignments within seed, then compare useful minus unrelated across ten seeds. Report mean, sample SD and number favoring useful tags. Also report full-vocabulary accuracy, accuracy restricted to the two departments, performance on routed words, tag accuracy and step 400 results.
- If unexpected, check for label leakage, compare the two department scores directly, inspect split and label sensitivity and verify the model can learn the training tasks. The pilot cannot establish a benefit from real staff labor or generalization to unseen vocabulary.
