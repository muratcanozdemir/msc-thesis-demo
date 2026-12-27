# Proposal #1: improving the CNNs, ten years on

2026-12-24. The "before" is the set of five networks retrained in `runs/`. The scope is CNNs only, with no exotic architectures.

## 1. Measurement (first)

- **Spatially separate training and test pixels.** 9 x 9 patches of the two currently overlap. Split by field or block, with a buffer at least as wide as the patch.
- **Choose settings on a validation split.** The moment thresholds were picked by test-pixel kappa in `sweep.py`, so tests 4 and 5 are somewhat optimistic.
- **Run several seeds.** In the sweep, ConfNet test 5 ranges from 0.905 to 0.938 on seed alone, more than many gaps between networks.

Expect the scores to drop, especially where spatial context is used. Rerun "before" on the new split too.

## 2. Input shape

- **Test 2** flattens a 9 x 9 x 4 patch into 324 values for a 1D convolution. Use a 2D CNN.
- **Test 5** joins area profiles, moments and spectra into one sequence. Give each its own branch and merge later.
- **Profiles** are ordered by component and threshold. Treat components as channels and convolve along the threshold axis.

## 3. Architecture

- Shrink the networks: global pooling and a small classifier instead of two 4096-unit layers (about 3,100 training pixels).
- Residual connections and BatchNorm or GroupNorm in place of LRN. This should also remove the need for the GoogLeNet initialisation workaround.
- Try a spectral-spatial CNN: SSRN (3D residual) or HybridSN (3D then 2D).
- Optionally, light channel attention (squeeze-and-excitation or ECA).

## 4. Training

- AdamW or SGD with a cosine schedule, early stopping on validation.
- Flips and 90 degree rotations on every patch model, mild spectral noise and brightness scaling, mixup.
- Class-balanced sampling if small classes suffer.
- Last: pretraining on unlabelled pixels, e.g. reconstructing masked bands.

## The "after"

1. A block-wise split with validation, and five seeds.
2. One small residual 2D CNN on 9 x 9 patches, with a 1 x 1 convolution at the input to reduce the spectral bands.
3. The same network on patches of attribute profiles.

The question: do hand-built attribute profiles still help once the CNN can learn spatial context itself? Guess: mostly when labels are scarce, so also test with 10, 50 and 200 pixels per class.

## Notes from the papers (added 2026-12-25)

### Aptoula, Ozdemir, Yanikoglu, IEEE GRSL 13(12), 2016 (the letter)

- It specifies the patch network, which the repo had replaced with a stand-in: convolutions 5x5 (48), 3x3 (96), 3x3 (96), no pooling, two layers of 1024 with dropout 0.5. Batch 50, learning rate 0.01, SGD until the loss reaches 1e-6, sixfold augmentation.
- It reports kappa over ten runs. Pavia University: spectral 0.907, area 0.942, moment 0.979. Pavia Centre: 0.952, 0.983, 0.974.
- Training pixels: 3,921 on Pavia University. The repo has 3,109, read from a thesis figure.
- The "Testing" counts for Pavia University equal all labelled pixels per class, so the scores likely include the training pixels.
- Its augmentation already had flips and rotations, so that item in section 4 is not an improvement over it.
- Its "3-D convolutions", as described, are multi-channel 2D convolutions. SSRN or HybridSN would be a real change.
- Its future work (lighter and other network types) is what the "after" does.
- The better profile differs between the two scenes, so the "after" should cover Pavia Centre.
- The Caffe files it links (`bte.gtu.edu.tr/~eaptoula/research/2016a.zip`) return 404 and were not found on this machine. The Internet Archive's availability lookup listed no snapshot, but the archive was offline, so try it again.

### Koc and Aptoula, SIU 2017 (in Turkish)

- Same network and split. States the moment thresholds: 0.2, 0.3, 0.4, 0.5. The repo's 0.18 to 0.25 came from a sweep scored on test pixels. The published ones did worse with the direct rule and much better with the subtractive rule (see below).
- Self-dual profiles (tree of shapes, 20 channels in place of 36), with a random forest on the CNN's features: kappa 0.98, against 0.96 for ordinary profiles.
- Idea for the "after": self-dual profiles as a second compact input.

### Derbashi and Aptoula, M2GARSS 2020

- Threshold-free description: a histogram of the attribute values on each pixel's path in the tree, classified by random forest, not a CNN. Kappa on Houston 83.33 (area) and 82.47 (moment), above manual or automatic thresholds.
- Idea for the "after": histograms as CNN input, which removes the threshold choice. Houston, with its published training and test sets, would be a third scene.

## The letter's network on the repo's data (2026-12-25)

The script (`paper.py`) and its results are kept outside the repo, in `~/msc-thesis-demo-aside/`. Ten seeds, 3,109 training pixels, Pavia University. Kappa, mean (standard deviation). The letter's figures are "all labelled" at best, so compare them with that column.

| Input | Test pixels | All labelled | Letter | Stand-in, test pixels (one seed) |
|---|---|---|---|---|
| Spectra | 0.876 (0.011) | 0.888 | 0.907 | 0.865 |
| 4 principal components | 0.792 (0.015) | 0.811 | not reported | 0.792 |
| Area profile | 0.922 (0.013) | 0.929 | 0.942 | 0.930 |
| Moment profile, 0.2 to 0.5 | 0.748 (0.009) | 0.770 | 0.979 | not run |
| Moment profile, 0.18 to 0.25 | 0.771 (0.008) | 0.792 | | 0.790 |
| Moment profile, 0.2 to 0.5, subtractive rule | 0.946 (0.012) | 0.952 | 0.979 | not run |
| Area and moment, 0.2 to 0.5 | 0.848 (0.042) | 0.862 | not reported | not run |
| Area and moment, 0.2 to 0.5, subtractive rule | 0.940 (0.018) | 0.946 | not reported | not run |
| Area and moment, 0.18 to 0.25 | 0.899 (0.010) | 0.909 | | 0.922 |

- Spectra and area profile come within 0.02 of the letter, with fewer training pixels.
- With the direct rule that `profiles.js` applies, the moment profile does not reproduce: 0.770 against 0.979.
- The cause is mainly the filtering rule. With the subtractive rule the letter used (`RULE=subtractive` in `features.js`) and the published thresholds, it reaches 0.952, above the area profile as in the letter. The remaining 0.027 is unexplained; fewer training pixels is one possibility.
- The demo keeps the direct rule, except in patch tests 4 and 5 (changed 2026-12-27). Which rule the thesis experiments used is open: see `notes/replication-audit.md`.
- The loss never reached 1e-6: every run stopped at 10,000 steps.
- Optimiser choices not in the letter: momentum 0.9, gradient norm clipped to 5, no weight decay.

## The "before" is the thesis

Replicating the thesis comes before any "after". The demo does not do that yet: see `notes/replication-audit.md`, which replaces any conclusion above about what the thesis used.
