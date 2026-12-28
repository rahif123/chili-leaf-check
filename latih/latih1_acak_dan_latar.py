# %% [markdown]
# # Latihan model penyakit daun cabai
# Membandingkan pembagian acak dengan pembagian per waktu pengambilan, lalu menguji ke foto dari sumber lain.
#
# Data latih: Chili Leaf Disease Dataset, doi:10.17632/wzc6r6w5w5.3 (CC BY 4.0). Uji luar: COLD, doi:10.17632/tf9dtfz9m6.2 (CC BY 4.0), dan "Chili Plant Disease" (Kaggle, dhenyd).
# %%
import io, json, time, warnings
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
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
rng = np.random.default_rng(0)
fig, ax = plt.subplots(8, 8, figsize=(16, 16))
for k in range(4):
    for j, i in enumerate(rng.choice(np.flatnonzero(Y == k), 8, replace=False)):
        ax[2 * k, j].imshow(LEAF[i]); ax[2 * k + 1, j].imshow(LEAF[i] * MASK[i][..., None])
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "potongan.png", dpi=60); plt.close()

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
df["acak"] = -1
for i, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(df, Y)):
    df.loc[te, "acak"] = i
print(pd.crosstab(df["y"], df["blok"]))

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
res, conf = {}, {}
def report(name, pred, col):
    f = [accuracy_score(Y[df[col] == k], pred[df[col] == k]) for k in range(5)]
    res[name] = {"akurasi": accuracy_score(Y, pred), "f1": f1_score(Y, pred, average="macro"), "per_lipatan": [round(float(v), 4) for v in f],
                 "recall": dict(zip(CLS, (confusion_matrix(Y, pred).diagonal() / np.bincount(Y)).round(4).tolist()))}
    conf[name] = confusion_matrix(Y, pred).tolist(); print(name, json.dumps(res[name]), "\n", np.array(conf[name]), flush=True)
    json.dump({"hasil": res, "bingung": conf}, open(OUT / "hasil.json", "w"), indent=1)

pred = np.zeros(len(df), int)
for k in range(5):
    tr = df["blok"] != k
    pred[~tr] = DecisionTreeClassifier(random_state=0).fit(df.loc[tr, ["w", "h"]], Y[tr]).predict(df.loc[~tr, ["w", "h"]])
report("0 ukuran foto saja", pred, "blok")
P = {}
for name, X, mask, col in [("A mentah, acak", RAW, None, "acak"), ("B mentah, waktu", RAW, None, "blok"),
                           ("C daun, waktu", LEAF, MASK, "blok"), ("D latar saja, waktu", BG, None, "blok")]:
    t0 = time.time(); pr = np.zeros((len(df), 4))
    for k in range(5):
        tr = (df[col] != k).to_numpy()
        pr[~tr] = predict(fit(X[tr], Y[tr], mask[tr] if mask is not None else None), X[~tr])
    P[name] = pr; report(name, pr.argmax(1), col); print(round(time.time() - t0), "detik")
df.assign(**{f"C_{c}": P["C daun, waktu"][:, i] for i, c in enumerate(CLS)}).to_csv(OUT / "prediksi.csv", index=False)

# %%
# Uji luar: tidak pernah dipakai saat latihan.
def square(im):
    a = np.asarray(ImageOps.exif_transpose(im).convert("RGB")); return cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA)
ext = {}
c = pd.read_parquet("https://huggingface.co/datasets/Project-AgML/COLD_chili_leaf_disease_classification/resolve/main/raw/train-00000-of-00001.parquet")
c = c[c["label"].isin([0, 1])]
ext["COLD"] = (np.stack([square(Image.open(io.BytesIO(b["bytes"]))) for b in c["image"]]), c["label"].map({0: 1, 1: 2}).to_numpy())
M = {"leaf spot": 1, "healthy": 2, "leaf curl": 3}
q = [p for p in allp if "chili-plant-disease" in str(p) and p.parent.name.strip().lower() in M]
ext["dhenyd"] = (np.stack([square(Image.open(p)) for p in q]), np.array([M[p.parent.name.strip().lower()] for p in q]))
fig, ax = plt.subplots(5, 8, figsize=(16, 10)); r = 0
for n, (X, y) in ext.items():
    print(n, X.shape, np.bincount(y, minlength=4))
    for k in np.unique(y):
        for a, i in zip(ax[r], rng.choice(np.flatnonzero(y == k), 8, replace=False)): a.imshow(X[i]); a.set_title(f"{n}: {CLS[k]}", fontsize=8)
        r += 1
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(OUT / "luar.png", dpi=60); plt.close()
for name, X, mask in [("model mentah", RAW, None), ("model daun", LEAF, MASK)]:
    nets = [fit(X, Y, mask, seed=s) for s in range(3)]
    for n, (Xe, ye) in ext.items():
        pe = sum(predict(m, Xe) for m in nets).argmax(1); cm = confusion_matrix(ye, pe, labels=range(4))
        res[f"luar {n}, {name}"] = {"akurasi": accuracy_score(ye, pe), "n": len(ye)}; conf[f"luar {n}, {name}"] = cm.tolist()
        print(n, name, round(accuracy_score(ye, pe), 4), "\n", cm, flush=True)
    if mask is not None: torch.save(nets[0].state_dict(), OUT / "model_daun.pt")
json.dump({"hasil": res, "bingung": conf}, open(OUT / "hasil.json", "w"), indent=1)
