# Does the final batch order affect performance when records disappear?

Exploratory follow-up written after seeing the original 71.25% vs 75% result and before running the reorder test. Keep the original endpoint.

I expect some of the gap to depend on recent updates. The linked model has to handle two input types with shared weights. A few batches can shift close decisions across the top-1 boundary. If this matters, shuffling the same batches should improve average hidden accuracy over the observed 71.25%, and individual seeds should change answers. Persistent deficits across orders would argue against order as a full explanation.

For each of the original ten seeds and both linked and scan arms, freeze step 375. Replay the original 25 batches unchanged and then in ten orders drawn with NumPy default_rng(8200 + seed), paired across arms. Keep every batch intact. Check the unchanged replay against the saved step 400 metrics.

Primary outcome is mean hidden accuracy difference (linked minus scan) over the ten new orders within each seed, then over seeds. Compare with the original −3.75 percentage points. Also report paired hidden loss, within-seed accuracy ranges and linked accuracy with records available. Orders are repeated measurements on the same data. This cannot identify internal mechanisms or estimate real-world performance.
