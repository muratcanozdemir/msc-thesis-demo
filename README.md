# Deeply learned attribute profiles: interactive demo

Companion to the MSc thesis *Deeply learned attribute profiles for hyperspectral pixel classification* (Sabanci University, 2016). The demo runs in the browser: open `index.html` (serve the folder, for example `python3 -m http.server`). It shows, on Pavia University, what the networks see at one pixel, the attribute filters live, the maps printed in the thesis, and the networks retrained in 2026.

## Retrained networks

`train.py` trains the five networks again from scratch on the training pixels of Figure 3.2(c): 5000 steps, batch 64, seed 0, no tuning. Predictions and scores of the 25 runs are in `runs/`; `runs.js` is built from them by `build_runs.py`. Kappa below is on test pixels only.

| Classifier | Test 1 | Test 2 | Test 3 | Test 4 | Test 5 | Mean |
|---|---|---|---|---|---|---|
| AlexNet | 0.7386 | 0.7950 | 0.8892 | 0.8654 | 0.8012 | 0.8179 |
| GoogLeNet | 0.6713 | 0.7458 | 0.8031 | 0.8386 | 0.8519 | 0.7821 |
| modAlexNet | 0.7109 | 0.8095 | 0.9414 | 0.8558 | 0.8565 | 0.8348 |
| ConfNet | 0.7166 | 0.7820 | 0.9539 | 0.8258 | 0.8897 | 0.8336 |
| patches | 0.9041 | 0.7835 | 0.9350 | 0.7575 | 0.8295 | 0.8419 |

All five networks use Xavier initialisation (ConfNet always did). With PyTorch's default initialisation GoogLeNet never trained: its loss stayed at chance (about 2.15 for nine classes) and every pixel was labelled meadows, so kappa was 0 in all five runs. AlexNet, modAlexNet and the patch network were also trained with the default and came out within the noise of a single seed (mean kappa 0.828, 0.855 and 0.838 before, 0.818, 0.835 and 0.842 now), so the ranking between them should not be read as real. The patch network needed gradient clipping (norm 5) to keep Xavier from diverging to NaN. The patch network is a stand-in, since the thesis does not name it.

## Rebuilding

- `python build.py THESIS.pdf PAVIA_FOLDER` makes `data.js` and `cube.js` from the thesis figures and the Pavia University `.mat` files.
- `python train.py` retrains (about 18 hours of CPU on two threads); finished runs are skipped.
- `python build_runs.py` makes `runs.js` from `runs/`.

The thesis PDF and the Pavia data are not in this repository.
