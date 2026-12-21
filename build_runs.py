"""Build runs.js for the demo from the networks that train.py retrained (runs/*.json and runs/*.npy).

Usage: python build_runs.py          (checks that all 25 runs are there)
"""
import base64, io, json
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
MODELS = ["AlexNet", "GoogLeNet", "modAlexNet", "ConfNet", "patches"]
rows, uri = [], lambda a: "data:image/png;base64," + base64.b64encode(
    (lambda b: (Image.fromarray(a).save(b, "PNG", optimize=True), b.getvalue())[1])(io.BytesIO())).decode()
for name in MODELS:
    row = []
    for t in range(1, 6):
        stem = HERE / f"runs/{name}-test{t}"
        meta = json.loads(stem.with_suffix(".json").read_text())
        pred = np.load(stem.with_suffix(".npy")).astype(np.uint8)
        classes = int(len(np.unique(pred[pred > 0])))
        row.append({"img": uri(pred), "kappa": meta["kappa_test"], "oa": meta["oa_test"], "kappa_all": meta["kappa_all"],
                    "minutes": meta["seconds"] / 60, "classes": classes})
    rows.append(row)
mask = np.load(HERE / "runs/train_mask.npy").astype(np.uint8) * 255
out = {"models": MODELS, "runs": rows, "train": uri(mask), "iterations": meta["iterations"], "seed": meta["seed"]}
(HERE / "runs.js").write_text("const RUNS=" + json.dumps(out) + ";")
print(f"runs.js: {len(MODELS) * 5} runs, {(HERE / 'runs.js').stat().st_size / 1e6:.1f} MB")
