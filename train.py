"""Train the thesis networks from scratch and keep each run's predictions in runs/.

Usage: python train.py [--time] [MASK.npy]     (--time: a few steps of the largest runs, to estimate the total)
Finished runs are skipped, so it can be stopped and started again.
"""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PAVIA = Path("/home/murat/Python-Data-Science/book/data/pavia")
PDF = Path.home() / "Downloads/msc-thesis/MuratCanOzdemir_10121425.pdf"
ITERATIONS, BATCH, SEED = 5000, 64, 0
torch.set_num_threads(2)

cube = loadmat(PAVIA / "PaviaU.mat")["paviaU"].astype(np.float32)
gt = loadmat(PAVIA / "PaviaU_gt.mat")["paviaU_gt"].astype(np.int64)
H, W, B = cube.shape


def training_mask():
    """Bright dots of Figure 3.2(c), moved down one row to fit the labels best, on labelled pixels only."""
    given = [a for a in sys.argv[1:] if a.endswith(".npy")]
    if given:
        return np.load(given[0]).astype(bool) & (gt > 0)
    stem = HERE / "features/fig"
    subprocess.run(["pdfimages", "-f", "49", "-l", "49", "-png", str(PDF), str(stem)], check=True)
    figures = [np.array(Image.open(p).convert("RGB")) for p in sorted(stem.parent.glob("fig-*.png"))]
    bright = [f for f in figures if f.shape[:2] == (H, W)][-1].max(-1) > 40
    return np.roll(bright, 1, 0) & (gt > 0)


def features():
    flat = cube.reshape(-1, B).astype(np.float64)
    c = flat - flat.mean(0)
    val, vec = np.linalg.eigh(c.T @ c / len(c))
    vec = vec[:, np.argsort(val)[::-1][:4]]
    vec *= np.sign(vec.sum(0))
    pcs = c @ vec
    pcs = np.stack([np.round(255 * (x - x.min()) / np.ptp(x)).astype(np.uint8) for x in pcs.T])
    (HERE / "features/pcs.bin").write_bytes(pcs.tobytes())

    def profiles(**env):
        subprocess.run(["node", str(HERE / "features.js")], check=True, env={**os.environ, **env})
        return np.fromfile(HERE / "features/profiles.bin", np.uint8).reshape(148, H, W).astype(np.float32)

    # Moment profiles of the patch row: subtractive rule and thresholds 0.2 to 0.5, as in the authors' 2016 letter,
    # which comes much closer to Table 4.3. Made first, so that the default profiles are the ones left on disk.
    patch = profiles(RULE="subtractive", MOMENT="[0.2, 0.3, 0.4, 0.5]")[116:]
    p = profiles()
    return pcs.reshape(4, H, W).astype(np.float32), p[:116], p[116:], patch


train = training_mask()
pcs, area, moment, patch_moment = features()
labelled = np.argwhere(gt > 0)
train_at = np.argwhere(train)
test = ~train[tuple(labelled.T)]
spectra = cube.transpose(2, 0, 1)


def scaled(x):
    """Each channel to mean 0 and spread 1 over the training pixels."""
    values = x[:, train]
    return ((x - values.mean(1)[:, None, None]) / (values.std(1)[:, None, None] + 1e-6)).astype(np.float32)


def padded(x):
    return np.pad(x, ((0, 0), (4, 4), (4, 4)), mode="reflect")


def vectors(test_number):
    if test_number == 2:
        image = torch.from_numpy(padded(scaled(pcs)).copy())
        offset = torch.arange(9)
        return lambda at: (lambda at: image[:, at[:, 0, None, None] + offset[None, :, None], at[:, 1, None, None] + offset[None, None, :]].permute(1, 0, 2, 3).reshape(len(at), 1, 324))(torch.as_tensor(at))
    stack = {1: spectra, 3: area, 4: np.concatenate([area, moment]), 5: np.concatenate([area, moment, spectra])}[test_number]
    image = torch.from_numpy(scaled(stack))
    return lambda at: image[:, at[:, 0], at[:, 1]].T[:, None]


def patches(test_number):
    original = list(range(14, 116, 29))
    some_area = [c * 29 + 14 + s * k for c in range(4) for s in (-1, 1) for k in (1, 4, 8, 12)] + original  # 36
    stack = {1: spectra, 2: pcs, 3: area[some_area], 4: np.concatenate([patch_moment, area[original]]),
             5: np.concatenate([area[some_area], patch_moment])}[test_number]
    image = torch.from_numpy(padded(scaled(stack)).copy())
    offset = torch.arange(9)
    return lambda at: (lambda at: image[:, at[:, 0, None, None] + offset[None, :, None], at[:, 1, None, None] + offset[None, None, :]].permute(1, 0, 2, 3))(torch.as_tensor(at))


# ---------------------------------------------------------------- the networks


def xavier(net):
    """Xavier initialisation, as in the original GoogLeNet. With PyTorch's default it never left chance loss
    (about 2.15) and labelled every pixel with one class."""
    for m in net.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return net


def conv(i, o, k, **kw):
    return nn.Sequential(nn.Conv1d(i, o, k, **kw), nn.ReLU(), nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75))


def head(body, length, width, drop):
    with torch.no_grad():
        n = body(torch.zeros(1, 1, length)).numel()
    return nn.Sequential(body, nn.Flatten(), nn.Linear(n, width), nn.ReLU(), nn.Dropout(drop),
                         nn.Linear(width, width), nn.ReLU(), nn.Dropout(drop), nn.Linear(width, 9))


def alexnet(length):
    pool = lambda: nn.MaxPool1d(3, 2, ceil_mode=True)
    return head(nn.Sequential(conv(1, 96, 11, stride=4), pool(), conv(96, 256, 5, padding=2, groups=2), pool(),
                              conv(256, 384, 3, padding=1), conv(384, 384, 3, padding=1, groups=2),
                              conv(384, 256, 3, padding=1, groups=2), pool()), length, 4096, 0.5)


def modalexnet(length):
    pool = lambda: nn.MaxPool1d(2, 1)
    return head(nn.Sequential(conv(1, 100, 5), pool(), conv(100, 100, 5, padding=2, groups=2), pool(),
                              conv(100, 100, 5, padding=1), conv(100, 100, 5, padding=1, groups=2),
                              conv(100, 100, 5, padding=1, groups=2), pool()), length, 4096, 0.7)


def confnet(length):
    body = nn.Sequential(nn.Conv1d(1, 10, 5), nn.ReLU(), nn.MaxPool1d(3, 3), nn.Conv1d(10, 20, 5), nn.ReLU(), nn.MaxPool1d(3, 2))
    net = head(body, length, 100, 0.6)
    for m in net.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
    return net


class Inception(nn.Module):
    def __init__(self, i, a, r3, b3, r5, b5, p):
        super().__init__()
        unit = lambda i, o, k: nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.ReLU())
        self.a = unit(i, a, 1)
        self.b = nn.Sequential(unit(i, r3, 1), unit(r3, b3, 3))
        self.c = nn.Sequential(unit(i, r5, 1), unit(r5, b5, 5))
        self.d = nn.Sequential(nn.MaxPool1d(3, 1, 1), unit(i, p, 1))

    def forward(self, x):
        return torch.cat([self.a(x), self.b(x), self.c(x), self.d(x)], 1)


def googlenet(length):
    pool = lambda: nn.MaxPool1d(3, 2, ceil_mode=True)
    lrn = lambda: nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75)
    net = nn.Sequential(
        nn.Conv1d(1, 64, 7, 2, 3), nn.ReLU(), pool(), lrn(), nn.Conv1d(64, 64, 1), nn.ReLU(),
        nn.Conv1d(64, 192, 3, padding=1), nn.ReLU(), lrn(), pool(),
        Inception(192, 64, 96, 128, 16, 32, 32), Inception(256, 128, 128, 192, 32, 96, 64), pool(),
        Inception(480, 192, 96, 208, 16, 48, 64), Inception(512, 160, 112, 224, 24, 64, 64),
        Inception(512, 128, 128, 256, 24, 64, 64), Inception(512, 112, 144, 288, 32, 64, 64),
        Inception(528, 256, 160, 320, 32, 128, 128), pool(),
        Inception(832, 256, 160, 320, 32, 128, 128), Inception(832, 384, 192, 384, 48, 128, 128),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(1024, 9))
    return xavier(net)


def patchnet(channels):
    """The thesis does not say which network read the 9 x 9 x C cubes: this small one is a stand-in."""
    return nn.Sequential(nn.Conv2d(channels, 64, 3), nn.ReLU(), nn.Conv2d(64, 128, 3), nn.ReLU(), nn.Flatten(),
                         nn.Linear(128 * 25, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 9))


NETWORKS = {"ConfNet": confnet, "AlexNet": alexnet, "patches": patchnet, "GoogLeNet": googlenet, "modAlexNet": modalexnet}
LENGTH = {1: 103, 2: 324, 3: 116, 4: 148, 5: 251}


def wait_for_room():
    """Start a run only when other work leaves room: load under 10 and 5 GB of memory free."""
    said = False
    while True:
        free = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20
        if os.getloadavg()[0] < 10 and free > 5:
            return
        if not said:
            print(f"{time.strftime('%F %T')} waiting: load {os.getloadavg()[0]:.1f}, {free:.1f} GB free", flush=True)
            said = True
        time.sleep(120)


def run(name, t, steps, timing=False):
    torch.manual_seed(SEED)
    read = patches(t) if name == "patches" else vectors(t)
    net = NETWORKS[name](read(train_at[:1]).shape[1] if name == "patches" else LENGTH[t])
    if name == "ConfNet":
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=2e-4)
    else:
        opt = torch.optim.SGD(net.parameters(), 0.01, momentum=0.9, weight_decay=2e-4 if name == "modAlexNet" else 5e-4)
    x, y = read(train_at), torch.from_numpy(gt[tuple(train_at.T)] - 1)
    rng = torch.Generator().manual_seed(SEED)
    net.train()
    start = time.time()
    for step in range(steps):
        i = torch.randint(len(y), (BATCH,), generator=rng)
        xb = x[i]
        if name == "patches":
            flips = [d for d in (2, 3) if torch.rand(1, generator=rng) < 0.5]
            xb = xb.flip(flips) if flips else xb
        loss = F.cross_entropy(net(xb), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"{name} test {t}: loss is {loss.item()} at step {step}")
        if not timing and (step % 500 == 499 or step == 49):
            done = (time.time() - start) / (step + 1)
            print(f"  step {step + 1}/{steps} loss {loss.item():.3f} about {done * (steps - step - 1) / 60:.0f} min left", flush=True)
    if timing:
        return (time.time() - start) / steps
    net.eval()
    with torch.no_grad():
        return torch.cat([net(read(labelled[i:i + 512])).argmax(1) for i in range(0, len(labelled), 512)]).numpy() + 1


def kappa(t, p):
    table = np.zeros((10, 10))
    np.add.at(table, (t, p), 1)
    n = table.sum()
    o, c = np.trace(table) / n, (table.sum(0) * table.sum(1)).sum() / n**2
    return float((o - c) / (1 - c)), float(o)


def main():
    print("training pixels", int(train.sum()), np.bincount(gt[train], minlength=10)[1:].tolist(), flush=True)
    np.save(HERE / "runs/train_mask.npy", train)
    if "--time" in sys.argv:
        total = 0
        for name in sys.argv[sys.argv.index("--time") + 1:] or NETWORKS:
            per = run(name, 1 if name == "patches" else 4, 4, timing=True)
            total += per * ITERATIONS * 5
            print(f"{name:11} {per:.3f} s a step, about {per * ITERATIONS * 5 / 60:.0f} min for five tests", flush=True)
        print(f"total about {total / 3600:.1f} h")
        return
    jobs = [(name, t) for name in NETWORKS for t in range(1, 6)]
    for k, (name, t) in enumerate(jobs, 1):
        path = HERE / f"runs/{name}-test{t}"
        if path.with_suffix(".json").exists():
            continue
        wait_for_room()
        print(f"{time.strftime('%F %T')} run {k}/{len(jobs)}: {name} test {t}", flush=True)
        start = time.time()
        predicted = run(name, t, ITERATIONS)
        truth = gt[tuple(labelled.T)]
        k_test, oa_test = kappa(truth[test], predicted[test])
        k_all, _ = kappa(truth, predicted)
        image = np.zeros(gt.shape, np.uint8)
        image[tuple(labelled.T)] = predicted
        np.save(path.with_suffix(".npy"), image)
        result = {"model": name, "test": t, "seed": SEED, "iterations": ITERATIONS, "train_pixels": int(train.sum()),
                  "kappa_test": k_test, "oa_test": oa_test, "kappa_all": k_all, "seconds": round(time.time() - start)}
        path.with_suffix(".json").write_text(json.dumps(result))
        print(f"  kappa {k_test:.4f} on test pixels, {k_all:.4f} on all labelled, {result['seconds'] / 60:.1f} min", flush=True)
    print("all runs finished", flush=True)


if __name__ == "__main__":
    main()
