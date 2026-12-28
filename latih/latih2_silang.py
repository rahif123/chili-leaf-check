# %% [markdown]
# # Latihan 2: banyak sumber foto
# Latihan 1 menunjukkan model mengira "banyak daun = keriting". Di sini ditambah foto kebun, kolase daun, dan latar acak.
#
# Sumber: LAB doi:10.17632/wzc6r6w5w5.3 (CC BY 4.0); COLD doi:10.17632/tf9dtfz9m6.2 (CC BY 4.0); IARI, Paul dkk. 2025, Plant Methods 21:138 (Apache 2.0); KEBUN, "Chili Plant Disease" (Kaggle, dhenyd, lisensi tidak tertulis).
# %%
import io, json, time, warnings
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import v2
warnings.filterwarnings("ignore")
assert torch.cuda.is_available(), "GPU tidak aktif"
print(torch.cuda.get_device_name(0))
OUT, S = Path("/kaggle/working"), 256
CLS = ["Anthracnose", "Cercospora Leaf Spot", "Fresh Leaf", "Leaf Curl Disease"]
IMG = {".jpg", ".jpeg", ".png"}
allp = [p for p in Path("/kaggle/input").rglob("*") if p.suffix.lower() in IMG]
main = sorted(p for p in allp if "mulberry-leaf-disease" in str(p))

# %%
def leaf_mask(a):
    """Daun = bagian yang warnanya jauh dari kertas."""
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    edge = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3), lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    d = np.linalg.norm(lab[..., 1:] - np.median(edge, 0)[1:], axis=2)
    d = cv2.GaussianBlur(np.clip(d * 4, 0, 255).astype(np.uint8), (5, 5), 0)
    m = cv2.threshold(d, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return np.ones_like(m)
    big = st[1:, 4].max()
    return np.isin(lb, [i for i in range(1, n) if st[i, 4] >= .2 * big]).astype(np.uint8)

def prep(p):
    im = Image.open(p); size = ImageOps.exif_transpose(im).size
    im = Image.open(p); im.draft("RGB", (1000, 1000))
    im = ImageOps.exif_transpose(im).convert("RGB"); im.thumbnail((1000, 1000))
    a = np.asarray(im); m = leaf_mask(a)
    raw = cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA)
    bg = a.copy(); fat = cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0
    bg[fat] = np.median(a[~fat], 0) if (~fat).any() else 128
    # sembunyikan juga bentuk daun: latar hanya diambil dari empat sudut
    h, w = m.shape; q = min(h, w) // 4
    corner = np.vstack([np.hstack([bg[:q, :q], bg[:q, -q:]]), np.hstack([bg[-q:, :q], bg[-q:, -q:]])])
    y, x = np.where(m); cy, cx = (y.min() + y.max()) / 2, (x.min() + x.max()) / 2
    r = int(max(np.ptp(y), np.ptp(x)) * .56) + 4
    pad = cv2.copyMakeBorder(a, r, r, r, r, cv2.BORDER_REFLECT_101) if r < min(h, w) else cv2.copyMakeBorder(a, r, r, r, r, cv2.BORDER_REPLICATE)
    pm = cv2.copyMakeBorder(m, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    y0, x0 = int(cy), int(cx)
    f = lambda z, i: cv2.resize(z[y0:y0 + 2 * r, x0:x0 + 2 * r], (S, S), interpolation=i)
    return raw, f(pad, cv2.INTER_AREA), f(pm, cv2.INTER_NEAREST), cv2.resize(corner, (S, S)), size, float(m.mean())

t0 = time.time()
with Pool(4) as pool:
    R = pool.map(prep, main, chunksize=8)
RAW, LEAF, MASK, BG = (np.stack([r[i] for r in R]) for i in range(4))
df = pd.DataFrame({"f": [p.name for p in main], "y": [CLS.index(p.parent.name) for p in main], "w": [r[4][0] for r in R], "h": [r[4][1] for r in R], "area": [r[5] for r in R]})
del R
Y = df["y"].to_numpy()
print(len(df), "foto,", round(time.time() - t0), "detik"); print(df.groupby("y")["area"].describe().round(3))

# %%
# Pembagian per waktu: foto berjeda <= 10 detik satu kelompok, lalu tiap kelas dipotong jadi 5 rentang waktu berurutan.
z = df["f"].str.extract(r"(20\d{6})_(\d{6})")
df["t"] = pd.to_datetime(z[0] + z[1], format="%Y%m%d%H%M%S")
df["blok"] = -1
for k in range(4):
    s = df[df["y"] == k].sort_values("t")
    g = (s["t"].diff().dt.total_seconds().fillna(99) > 10).cumsum()
    mid = g.map(pd.Series(np.arange(len(s)), index=s.index).groupby(g).mean())
    df.loc[s.index, "blok"] = np.minimum((mid / len(s) * 5).astype(int), 4)

# %%
def field(n):
    """Latar acak bertekstur supaya model tidak bergantung pada kertas putih."""
    o = torch.zeros(n, 3, S, S, device="cuda")
    for g in (2, 8, 32, 128):
        o += nn.functional.interpolate(torch.randn(n, 3, g, g, device="cuda"), S, mode="bilinear") * .12
    return (o + torch.rand(n, 3, 1, 1, device="cuda")).clamp(0, 1)

basic = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomResizedCrop(224, (.7, 1), (.9, 1.1), antialias=True)])
strong = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(40, v2.InterpolationMode.BILINEAR),
                     v2.RandomResizedCrop(224, (.35, 1), (.75, 1.33), antialias=True), v2.ColorJitter(.35, .35, .35, .04),
                     v2.RandomApply([v2.GaussianBlur(7, (.5, 2.5))], .4)])
MEAN = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]
STD = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
gpu = lambda a: torch.from_numpy(a).cuda().permute(0, 3, 1, 2).float() / 255

def fit(X, y, mask=None, epochs=6, seed=0):
    torch.manual_seed(seed); rs = np.random.default_rng(seed)
    net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1); net.classifier[2] = nn.Linear(768, 4); net.cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=.05); bs = 32; steps = epochs * (len(X) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=steps, pct_start=.15); scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(label_smoothing=.05); net.train()
    for _ in range(epochs):
        order = rs.permutation(len(X))
        for b in range(len(X) // bs):
            i = order[b * bs:(b + 1) * bs]; x = gpu(X[i])
            if mask is not None:
                m = torch.from_numpy(mask[i]).cuda().float()[:, None]
                m = nn.functional.avg_pool2d(m, 5, 1, 2) * (torch.rand(len(i), 1, 1, 1, device="cuda") < .65) 
                keep = (m.amax((1, 2, 3), keepdim=True) == 0).float()
                x = x * (m + keep).clamp(0, 1) + field(len(i)) * (1 - (m + keep).clamp(0, 1))
            x = torch.stack([(strong if mask is not None else basic)(q) for q in x])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net((x.clamp(0, 1) - MEAN) / STD), torch.from_numpy(y[i]).cuda())
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    return net.eval()

@torch.no_grad()
def predict(net, X):
    out = []
    for b in range(0, len(X), 64):
        x = nn.functional.interpolate(gpu(X[b:b + 64]), 224, mode="bilinear", antialias=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(sum(net((q - MEAN) / STD).float().softmax(1) for q in (x, x.flip(3))) / 2)
    return torch.cat(out).cpu().numpy()


# %%
MODE = "@MODE@"
rng = np.random.default_rng(0)
def square(a): return cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA)
def rgb(b): return np.asarray(ImageOps.exif_transpose(Image.open(b)).convert("RGB"))
HF = "https://huggingface.co/datasets/Project-AgML/"
src = {"LAB": (LEAF, Y, df["blok"].to_numpy())}
def dgroup(X, thr=36):
    """Kelompokkan foto yang hampir sama, termasuk versi cermin dan putar 90 derajat."""
    def H(q): return np.stack([(lambda z: (z[:, 1:] > z[:, :-1]).ravel())(cv2.resize(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(int)) for x in q]).astype(np.float32)
    base = torch.from_numpy(H(X)).cuda(); near = torch.zeros(len(X), len(X), dtype=bool, device="cuda")
    for k in range(4):
        for fl in (0, 1):
            q = [np.rot90(x[:, ::-1] if fl else x, k).copy() for x in X]
            h = torch.from_numpy(H(q)).cuda(); near |= (base @ (1 - h).T + (1 - base) @ h.T) <= thr
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(csr_matrix(near.cpu().numpy()), directed=False)[1]
def folds(y, g):
    out = np.zeros(len(y), int)
    for i, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, g)): out[te] = i
    return out
c = pd.read_parquet(HF + "COLD_chili_leaf_disease_classification/resolve/main/raw/train-00000-of-00001.parquet")
c = c[c["label"].isin([0, 1])]
X = np.stack([square(rgb(io.BytesIO(b["bytes"]))) for b in c["image"]]); y = c["label"].map({0: 1, 1: 2}).to_numpy()
src["COLD"] = (X, y, folds(y, dgroup(X)))
M = {"leaf spot": 1, "healthy": 2, "leaf curl": 3}
q = [p for p in allp if "chili-plant-disease" in str(p) and p.parent.name.strip().lower() in M]
X = np.stack([square(rgb(p)) for p in q]); y = np.array([M[p.parent.name.strip().lower()] for p in q])
g = dgroup(X); src["KEBUN"] = (X, y, folds(y, g)); print("KEBUN: foto", len(y), "grup unik", len(set(g)))
t = pd.read_parquet(HF + "chili_leaf_curl_detection/resolve/main/data/train-00000-of-00001.parquet")
X, y, own = [], [], []; small = []
for n, (im, ob) in enumerate(zip(t["image"], t["objects"])):
    a = rgb(io.BytesIO(im["bytes"])); small.append(square(a))
    for bx, k in zip(ob["bbox"], ob["categories"]):
        r = int(max(bx[2], bx[3]) * .55); cx, cy = int(bx[0] + bx[2] / 2), int(bx[1] + bx[3] / 2)
        if r < 32: continue
        X.append(square(a[max(0, cy - r):cy + r, max(0, cx - r):cx + r])); y.append(2 if k == 0 else 3); own.append(n)
y, own = np.array(y), np.array(own); g = dgroup(np.stack(small)); print("IARI: foto", len(small), "grup", len(set(g)), "daun sehat/keriting", (y == 2).sum(), (y == 3).sum())
sel = np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == k))[:1200] for k in (2, 3)]))
src["IARI"] = (np.stack([X[i] for i in sel]), y[sel], folds(y[sel], g[own[sel]])); del X, t, small
for n, (_, y, f) in src.items(): print(n, "kelas", np.bincount(y, minlength=4), "lipatan", np.bincount(f))
fig, ax = plt.subplots(4, 10, figsize=(20, 8))
for r in range(4):
    X, y, _ = src["IARI"]
    for a, i in zip(ax[r], rng.choice(np.flatnonzero(y == 2 + r // 2), 10, replace=False)): a.imshow(X[i]); a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "iari.png", dpi=50); plt.close()

# %%
def fit2(pick, steps=520, seed=0, bs=32):
    """pick: {sumber: indeks latih}. Setiap kelas mendapat jatah sama, dan di dalam kelas setiap sumber juga sama."""
    torch.manual_seed(seed); rs = np.random.default_rng(seed)
    pool = {k: [(n, i[src[n][1][i] == k]) for n, i in pick.items() if (src[n][1][i] == k).any()] for k in range(4)}
    net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1); net.classifier[2] = nn.Linear(768, 4); net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(), 1e-4, weight_decay=.05); scaler = torch.amp.GradScaler("cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-4, total_steps=steps, pct_start=.15); lossf = nn.CrossEntropyLoss(label_smoothing=.05)
    def leaf(i, bg):
        m = nn.functional.avg_pool2d(torch.from_numpy(MASK[i]).cuda().float()[None, None], 5, 1, 2)[0]
        return gpu(LEAF[i][None])[0] * m + bg * (1 - m)
    for _ in range(steps):
        ks = rs.permutation(np.arange(bs) % 4); xs = []; bg = field(bs)
        for j, k in enumerate(ks):
            n, idx = pool[k][rs.integers(len(pool[k]))]; i = rs.choice(idx); u = rs.random()
            if n != "LAB" or u < .3: x = gpu(src[n][0][i][None])[0]
            elif u < .65: x = leaf(i, bg[j])
            else:  # kolase 2x2 atau 3x3 dari kelas yang sama, supaya jumlah daun tidak jadi petunjuk
                z = int(rs.integers(2, 4)); w = 252 // z; x = bg[j].clone()
                for a in range(z):
                    for b in range(z):
                        t = nn.functional.interpolate(leaf(rs.choice(idx), bg[j])[None], (w, w), mode="bilinear", antialias=True)[0]
                        x[:, a * w:(a + 1) * w, b * w:(b + 1) * w] = torch.rot90(t, int(rs.integers(4)), (1, 2))
            xs.append(strong(x))
        x = torch.stack(xs).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16): loss = lossf(net((x - MEAN) / STD), torch.from_numpy(ks).cuda())
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    return net.eval()

res = {}
def log(name, y, p):
    cm = confusion_matrix(y, p, labels=range(4)); have = np.flatnonzero(cm.sum(1))
    res[name] = {"n": len(y), "akurasi": float((y == p).mean()), "recall": {CLS[k]: float(cm[k, k] / cm[k].sum()) for k in have}, "matriks": cm.tolist()}
    res[name]["rata_recall"] = float(np.mean(list(res[name]["recall"].values())))
    print(name, {k: v for k, v in res[name].items() if k != "matriks"}, "\n", cm, flush=True)
    json.dump(res, open(OUT / f"hasil_{MODE}.json", "w"), indent=1)
every = lambda names: {n: np.arange(len(src[n][1])) for n in names}

# %%
if MODE == "luar":  # sumber yang diuji sama sekali tidak ikut dilatih
    for train, test in [(["LAB"], ["COLD", "KEBUN", "IARI"]), (["LAB", "IARI"], ["COLD", "KEBUN"]), (["LAB", "IARI", "KEBUN"], ["COLD"]), (["LAB", "IARI", "COLD"], ["KEBUN"])]:
        P = {n: [] for n in test}
        for s in range(2):
            net = fit2(every(train), seed=s)
            for n in test: P[n].append(predict(net, src[n][0]))
        for n in test: log(f"latih {'+'.join(train)} -> uji {n}", src[n][1], sum(P[n]).argmax(1))
else:
    # Tukar latar: daun ditempel ke latar milik kelas lain. Model yang memahami daun tidak boleh berubah jawaban.
    other = np.array([rng.choice(np.flatnonzero(Y != k)) for k in Y]); m = MASK[..., None]
    SWAP = np.where(m > 0, LEAF, BG[other]).astype(np.uint8)
    P = {n: np.zeros((len(v[1]), 4)) for n, v in src.items()}; PS, PR, PRS = (np.zeros((len(Y), 4)) for _ in range(3))
    for k in range(5):
        net = fit2({n: np.flatnonzero(v[2] != k) for n, v in src.items()}, seed=k)
        for n, v in src.items(): P[n][v[2] == k] = predict(net, v[0][v[2] == k])
        te = df["blok"].to_numpy() == k; PS[te] = predict(net, SWAP[te])
        raw = fit(LEAF[~te], Y[~te], None, seed=k); PR[te] = predict(raw, LEAF[te]); PRS[te] = predict(raw, SWAP[te])
    for n, v in src.items(): log(f"silang {n}", v[1], P[n].argmax(1))
    log("silang LAB, latar ditukar", Y, PS.argmax(1)); log("model biasa LAB", Y, PR.argmax(1)); log("model biasa LAB, latar ditukar", Y, PRS.argmax(1))
    np.savez_compressed(OUT / "prob.npz", **{n: P[n] for n in P}, **{"y_" + n: src[n][1] for n in src})
    net = fit2(every(src), steps=700, seed=0); torch.save({k: v.half() for k, v in net.state_dict().items()}, OUT / "model_akhir.pt")
    net = fit2({n: np.flatnonzero(v[2] != 0) for n, v in src.items()}, seed=0); keep = {}
    net.features.register_forward_hook(lambda _, __, o: (keep.update(o=o), o.retain_grad())[0])
    fig, ax = plt.subplots(4, 10, figsize=(20, 8.6))
    show = [(n, k) for k in range(4) for n in src if (src[n][1] == k).any()]; pos = [0] * 4
    for n, k in show:
        X, y, f = src[n]; idx = np.flatnonzero((y == k) & (f == 0)); cnt = 5 // max(1, sum(a[1] == k for a in show)) or 1
        for i in rng.choice(idx, min(cnt, len(idx)), replace=False):
            x = nn.functional.interpolate(gpu(X[i][None]), 224, mode="bilinear"); o = net((x - MEAN) / STD); p = int(o.argmax()); net.zero_grad(); o[0, p].backward()
            A = keep["o"]; cam = (A * A.grad.mean((2, 3), keepdim=True)).sum(1).relu().detach().cpu().numpy()[0]; cam = cv2.resize(cam / (cam.max() + 1e-6), (S, S))
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
            ax[k, pos[k]].imshow(X[i]); ax[k, pos[k]].set_title(f"{n} asli: {CLS[k][:10]}", fontsize=9)
            ax[k, pos[k] + 1].imshow((X[i] * .5 + heat * .5).astype(np.uint8)); ax[k, pos[k] + 1].set_title("tebak: " + CLS[p][:10], fontsize=9); pos[k] += 2
    for a in ax.ravel(): a.axis("off")
    plt.tight_layout(); plt.savefig(OUT / "perhatian.png", dpi=60); plt.close()
print("selesai")
