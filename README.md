# Deeply learned attribute profiles: interactive demo

Companion to the MSc thesis *Deeply learned attribute profiles for hyperspectral pixel classification* (Sabanci University, 2016). The demo runs in the browser: open `index.html` (serve the folder, for example `python3 -m http.server`). It shows, on Pavia University, what the networks see at one pixel, the attribute filters live, the maps printed in the thesis, and the networks retrained in 2026.

## Retrained networks

`train.py` trains the five networks again from scratch on the training pixels of Figure 3.2(c): 5000 steps, batch 64, seed 0, no tuning beyond GoogLeNet's initialisation and the moment settings. Predictions and scores of the 25 runs are in `runs/`; `runs.js` is built from them by `build_runs.py`. Kappa below is on test pixels only.

| Classifier | Test 1 | Test 2 | Test 3 | Test 4 | Test 5 | Mean |
|---|---|---|---|---|---|---|
| AlexNet | 0.7792 | 0.7576 | 0.9080 | 0.8905 | 0.8931 | 0.8457 |
| GoogLeNet | 0.6713 | 0.7458 | 0.8031 | 0.9137 | 0.8964 | 0.8061 |
| modAlexNet | 0.7278 | 0.7869 | 0.9419 | 0.9536 | 0.9362 | 0.8693 |
| ConfNet | 0.7166 | 0.7820 | 0.9539 | 0.9352 | 0.9369 | 0.8649 |
| patches | 0.8652 | 0.7922 | 0.9298 | 0.9415 | 0.9318 | 0.8921 |

GoogLeNet uses Xavier initialisation. With PyTorch's default it never trained: its loss stayed near chance (about 2.15 for nine classes) and every pixel was labelled meadows. The patch network is a stand-in, since the thesis does not name it. In patch tests 4 and 5 the moment profiles use the subtractive rule and thresholds 0.2 to 0.5, as in the authors' 2016 letter: counted over all labelled pixels, as the thesis maps are, that gives 0.9471 and 0.9382 (Table 4.3: 0.9758 and 0.9694), against 0.8094 and 0.9295 with the settings used everywhere else.

## Rebuilding

- `python build.py THESIS.pdf PAVIA_FOLDER` makes `data.js` and `cube.js` from the thesis figures and the Pavia University `.mat` files.
- `python train.py` retrains (about 18 hours of CPU on two threads); finished runs are skipped.
- `python build_runs.py` makes `runs.js` from `runs/`.
- `python sweep.py` compares sets of moment profile thresholds; results are in `sweep/results.csv`.

The thesis PDF and the Pavia data are not in this repository.
