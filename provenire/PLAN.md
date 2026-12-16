# Task B · Can a 3D scan tell us why a mark is there?

**Pre-run plan.** Provenire could let a studio reviewer attach a dated reference photo and a comparison note to a particular region of a 3D artwork. A groove on a relief could be intentional or a later scratch. The target here is its simulated origin, decided separately from the reviewer's fallible observation of an earlier image. No actual artwork, expert, damage or photograph is used.

**Hypothesis.** A linked prior-photo observation should reduce final prediction loss relative to a mislinked observation. Repeating a geometric feature may help early optimization but adds no new evidence. Removing the photo observation at evaluation should erase most of its benefit. The unknown is when the model begins relying on this evidence, particularly where it contradicts the more common origin for a shape. It could ignore the record or rely on it so much that it forgets how to use shape alone.

## Fixed design

Generate XYZ point clouds of grooved relief patches. Extract discrete path, depth and orientation features for the Task A Transformer. The model does not directly consume point clouds. For every exact scan generate 16 alternative histories. A straight path is intentional in 12 of 16, a wavy path in 4 of 16. This 75% geometric shortcut is invented. Each history has a simulated earlier-photo observation, correct in 7 of 8 cases overall, with one error per origin per scan. No feature can perfectly separate identical scans.

Use four depth levels and four orientations with both paths. Hold out the diagonal depth–orientation combinations for both paths. All individual feature values remain familiar. No scan crosses the split.

1. **Scan only:** no extra record.
2. **Shape note:** repeat the measured path class with a second token.
3. **Mislinked photo:** permute observations within each identical scan, preserving counts but breaking the specific history link.
4. **Linked photo:** earlier photo shows the groove or does not show it.

The primary comparison changes only the link between history and observation. All conditions train with two views per row, one with the assigned note and one with the note hidden. Both views are identical for scan only. Evaluate each trained model with its assigned note and with notes hidden. No answer token enters a prompt.

Use ten matched initializations (0–9), identical row order per seed, one head, width 32, SGD 0.15, full next-token loss, 400 updates of 16 histories × 2 views. Measure every 25 updates. Primary metric is held-out answer negative log likelihood at step 400, linked minus mislinked, averaged over seeds. Also record early loss (steps 25–150), full-vocabulary accuracy, masked accuracy, accuracy on conflicts between shape and photo, and when predictions start to follow the photo. Check the input frequencies, conditional ceiling and two-class accuracy if results surprise us. Report failed predictions and uncertainty. Synthetic assumptions cannot establish actual expert reliability or prove intent from a photo.
