# Deeply learned attribute profiles: interactive demo

Companion to the MSc thesis *Deeply learned attribute profiles for hyperspectral pixel classification* (Sabanci University, 2016). The demo runs in the browser: open `index.html` (serve the folder, for example `python3 -m http.server`). It shows, on Pavia University, what the networks see at one pixel, the attribute filters live, the maps printed in the thesis, and the networks retrained in 2026.

## Retrained networks

`train.py` trains the five networks again from scratch on the training pixels of Figure 3.2(c): 5000 steps, batch 64, seed 0, no tuning beyond GoogLeNet's initialisation. Predictions and scores of the 25 runs are in `runs/`; `runs.js` is built from them by `build_runs.py`. Kappa below is on test pixels only.

| Classifier | Test 1 | Test 2 | Test 3 | Test 4 | Test 5 | Mean |
|---|---|---|---|---|---|---|
| AlexNet | 0.7792 | 0.7576 | 0.9080 | 0.8768 | 0.8168 | 0.8277 |
| GoogLeNet | 0.6713 | 0.7458 | 0.8031 | 0.8386 | 0.8519 | 0.7821 |
| modAlexNet | 0.7278 | 0.7869 | 0.9419 | 0.9045 | 0.9140 | 0.8550 |
| ConfNet | 0.7166 | 0.7820 | 0.9539 | 0.8258 | 0.8897 | 0.8336 |
| patches | 0.8652 | 0.7922 | 0.9298 | 0.7654 | 0.8369 | 0.8379 |

GoogLeNet uses Xavier initialisation. With PyTorch's default it never trained: its loss stayed near chance (about 2.15 for nine classes) and every pixel was labelled meadows. The patch network is a stand-in, since the thesis does not name it.

## Rebuilding

- `python build.py THESIS.pdf PAVIA_FOLDER` makes `data.js` and `cube.js` from the thesis figures and the Pavia University `.mat` files.
- `python train.py` retrains (about 18 hours of CPU on two threads); finished runs are skipped.
- `python build_runs.py` makes `runs.js` from `runs/`.

The thesis PDF and the Pavia data are not in this repository.
