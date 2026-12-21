"""Build data.js and cube.js for the demo from the thesis PDF figures and the Pavia University .mat files.

Usage: python build.py THESIS.pdf PAVIA_FOLDER
"""
import base64, gzip, io, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.io import loadmat

pdf, pavia, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).parent
cube = loadmat(pavia / "PaviaU.mat")["paviaU"].astype(np.float64)
gt = loadmat(pavia / "PaviaU_gt.mat")["paviaU_gt"].astype(np.uint8)
H, W, B = cube.shape
# colours of the thesis maps, in class order (0 is unlabelled)
PAL = np.array([(0,0,0),(128,128,128),(154,205,50),(0,255,255),(0,128,0),(255,0,255),(165,42,42),(128,0,128),(255,0,0),(255,255,0)])

tmp = tempfile.TemporaryDirectory()
subprocess.run(["pdfimages", "-png", str(pdf), f"{tmp.name}/i"], check=True)
fig = lambda i: np.array(Image.open(next(Path(tmp.name).glob(f"i-{i:03d}.*"))).convert("RGB")).astype(int)

def uri(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

def kappa(t, p):
    T = np.zeros((10, 10)); np.add.at(T, (t, p), 1); n = T.sum()
    o = np.trace(T) / n; c = (T.sum(0) * T.sum(1)).sum() / n**2
    return float((o - c) / (1 - c)), float(o)

MODELS = ["AlexNet", "GoogLeNet", "modAlexNet", "ConfNet", "Random forest", "Patches (9×9×C)"]
PAPER = [[.8100,.8100,.9315,.9488,.9684],[.7802,.8243,.9388,.9523,.9602],[.7475,.8063,.9230,.9367,.9734],
         [.7858,.8204,.9303,.9516,.9575],[.6541,.8081,.8847,.8736,.9024],[.8670,.8615,.9261,.9758,.9694]]
maps, arrays, fig_id = [], [], 54
for m in range(6):
    row = []
    for t in range(5):
        rgb = fig(fig_id); d = ((rgb[:, :, None, :] - PAL[None, None]) ** 2).sum(-1)
        p = d.argmin(-1).astype(np.uint8); lab = gt > 0
        assert p.shape == gt.shape and (d.min(-1)[lab] < 30).all(), f"unexpected colour in figure image {fig_id}"
        k, oa = kappa(gt[lab], p[lab])
        twins = [f"{MODELS[i//5]}, test {i%5+1}" for i, a in enumerate(arrays) if np.array_equal(a, p)]
        if twins: print("identical figures:", MODELS[m], t + 1, "=", twins)
        print(f"{MODELS[m]:16} test {t+1}: table {PAPER[m][t]:.4f}  figure {k:.4f}")
        arrays.append(p); row.append({"img": uri(p), "paper": PAPER[m][t], "fig": k, "oa": oa, "twin": twins})
        fig_id += 1
    maps.append(row)

# four principal components, each stretched to 0..255
flat = cube.reshape(-1, B); c = flat - flat.mean(0)
val, vec = np.linalg.eigh(c.T @ c / len(c)); order = np.argsort(val)[::-1][:4]
vec = vec[:, order]; vec *= np.sign(vec.sum(0))
pcs = (c @ vec).reshape(H, W, 4)
pcs = [np.round(255 * (x - x.min()) / np.ptp(x)).astype(np.uint8) for x in np.moveaxis(pcs, -1, 0)]
explained = (val[order] / val.sum()).tolist()

rgb = cube[:, :, [55, 33, 13]]
rgb = np.clip(rgb / np.percentile(rgb, 99, axis=(0, 1)), 0, 1)
data = {"w": W, "h": H, "bands": B, "pal": PAL.tolist(), "models": MODELS, "maps": maps, "pcs": [uri(x) for x in pcs],
        "explained": explained, "rgb": uri(np.round(255 * rgb ** .8).astype(np.uint8)), "gt": uri(gt),
        "train": uri(fig(43).astype(np.uint8)), "max": float(cube.max())}  # train is Figure 3.2(c) as printed
(out / "data.js").write_text("const DATA=" + json.dumps(data) + ";")
q = np.round(cube * 255 / cube.max()).astype(np.uint8)  # one byte a value, pixel by pixel
(out / "cube.js").write_text('const CUBE="' + base64.b64encode(gzip.compress(q.tobytes(), 6)).decode() + '";')
