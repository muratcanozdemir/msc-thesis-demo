# Does the demo replicate the thesis? Audit, 2026-12-25

The "before" is the 2016 thesis. Settings from the later papers count only where marked as evidence, not as the thesis's own.

Read for this: the thesis (full text; chapter 3 and 4 pages as images; network diagrams at higher resolution), the GRSL letter (2016), Koc and Aptoula (SIU 2017) and Derbashi and Aptoula (M2GARSS 2020). The last one (random forests on Houston and Indian Pines) has no bearing on replication.

**Answer: not yet.** The problems below predate 2026-12-25 and affect the runs on `main`. None has been fixed or tested.

## Update 2026-12-27: patch tests 4 and 5 replaced

On the user's instruction, the demo now takes whichever saved result is closest to the thesis. Only two changed: patch tests 4 and 5 use the subtractive rule with thresholds 0.2 to 0.5 (kappa on all labelled pixels 0.9471 and 0.9382; before 0.8094 and 0.9295; Table 4.3 0.9758 and 0.9694). `train.py` reproduces both maps pixel for pixel. The choice was made by looking at all labelled pixels, test pixels included, so it is a fit to the thesis's numbers, not evidence of what the 2016 code did. Items 1 to 7 are still open.

## Where the code departs from the thesis, or may

| # | Item | Thesis | Repo | Confidence |
|---|---|---|---|---|
| 1 | Training pixels | Figure 3.2(c); no counts given | 3,109, decoded from the figure | The mask is wrong if the thesis used the letter's split (inference) |
| 2 | ConfNet normalisation | LRN after both convolutions (Figure 3.9 and text) | none | Clear |
| 3 | AlexNet, modAlexNet normalisation | Figures 3.6, 3.8: after conv1 and conv2 only. Text: after every convolution | after every convolution (follows the text) | Thesis disagrees with itself |
| 4 | ConfNet learning rate | rule of thumb 0.01, Adam solver; no separate rate | Adam at 0.001 | 0.001 is unsupported |
| 5 | modAlexNet padding | text: conv2 by 2, conv3 to 5 by 1. Figure 3.8 prints 0 | follows the text | Unclear: the diagrams may not show the 1-D width padding |
| 6 | Pavia Centre (Table 4.1) | reported | not reproduced | Clear |
| 7 | Softmax, random forest, CNN+RF columns | reported | not reproduced | Clear |

On item 1, pixels per class:

| Class | Repo mask | Letter and SIU split |
|---|---|---|
| Asphalt | 350 | 548 |
| Meadows | 504 | 540 |
| Gravel | 323 | 392 |
| Trees | 170 | 524 |
| Metal sheets | 335 | 265 |
| Bare soil | 486 | 532 |
| Bitumen | 365 | 375 |
| Bricks | 424 | 514 |
| Shadows | 152 | 231 |
| Total | 3,109 | 3,921 |

The repo has more metal-sheet pixels than the split contains, so some of them cannot belong to it.

## What the thesis does not say

- The moment thresholds.
- The filtering rule used by the experiment code. Equation 2.1, a background definition, matches the direct rule. The letter says its experiments used the subtractive rule.
- The batch size (the repo uses 64).
- Input scaling (the repo standardises each channel on the training pixels).
- The network behind the patch results (Table 4.3). It only says 9 x 9 x C cubes, with mirrors and flips at 45 degrees.

## What the 2026-12-25 experiments can and cannot support

- The letter's network comes near Table 4.3 with the subtractive rule and thresholds 0.2 to 0.5. This suggests, but does not show, that the patch series used that setup.
- With the direct rule and 0.18 to 0.25, the vector networks sit nearer Table 4.2 than with the subtractive rule and 0.2 to 0.5. This is not conclusive: rule and thresholds changed together, 0.18 to 0.25 was picked on test pixels, the training mask is doubtful and items 2 to 4 were open.

## What would settle most of it

1. The training-label file from 2016.
2. The Caffe `.prototxt` and solver files. The letter's link (`bte.gtu.edu.tr/~eaptoula/research/2016a.zip`) returns 404. The Internet Archive was offline when tried. Aptoula may still have them.

## Order of work, once the files are found or given up on

1. Fix the training set.
2. Fix ConfNet (LRN), and decide items 3 to 5.
3. Only then retrain, and compare with Tables 4.2 and 4.3 on all labelled pixels.

## Not in the repo

The letter-network experiment (`paper.py` and its 90 runs) is kept outside the repo, in `~/msc-thesis-demo-aside/`. The trial switch of the whole demo to the subtractive rule was discarded on 2026-12-27.
