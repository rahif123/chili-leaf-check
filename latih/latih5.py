# %% [markdown]
# # Latihan 5: tambahan data berlabel (IARI, Sergipe)
# Satu daun boleh menguning dan berbercak sekaligus. Empat gejala: bercak atau jaringan mati (termasuk antraknosa), keriting, menguning, putih. Sehat berarti tidak ada gejala.
# %%
import json, time, warnings
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import confusion_matrix
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from torchvision.transforms import v2
warnings.filterwarnings("ignore"); MODE = "@MODE@"; OUT = Path("/kaggle/working"); S = 288; R = 252
GEJALA = ["bercak", "keriting", "menguning", "putih"]; KE = np.array([0, 0, -1, 1, 2, 3])  # kelas lama -> gejala
K = ["antraknosa", "bercak", "sehat", "keriting", "menguning", "putih"]
get = lambda n: next(Path("/kaggle/input").rglob(n))
lama_df = pd.read_parquet(get("foto.parquet")); q = pd.read_parquet(get("pasangan.parquet")); M = len(lama_df)
baru = pd.read_parquet(get("foto2.parquet")); q2 = pd.read_parquet(get("pasangan2.parquet")); df = pd.concat([lama_df.assign(induk=""), baru], ignore_index=True); N = len(df)
UJI_SAJA = ["OOD", "DAUNID", "JALAPENO", "BRIN"]; BARU = ["IARI", "SERGIPE"]  # BRIN hanya berlabel varietas, bukan sehat/sakit: tidak dilatih, hasilnya hanya gambaran
# antar sumber, mirip menurut DINOv2 saja belum tentu daun yang sama (terbukti dari lembar kembar_lama), jadi titik SIFT-nya juga harus cocok
sr = np.r_[lama_df["src"], baru["src"]]; q2["grup"] &= (sr[q2["i"]] == sr[q2["j"]]) | (q2["titik"] >= 40) | (q2["titik"] >= 15) & (q2["ncc"] >= .3)
uj = np.isin(sr, UJI_SAJA); lintas = uj[q2["i"]] != uj[q2["j"]]; e = q2.loc[lintas & (q2["sama"] | q2["grup"]), ["i", "j"]].to_numpy().ravel(); df["dekat_uji"] = False; df.loc[np.unique(e[~uj[e]]), "dekat_uji"] = True
q2 = q2[~lintas]  # foto uji tidak ikut menyambung kelompok data latih; yang langsung cocok ditandai dan dibuang beserta kelompoknya
def comp(e): e = np.concatenate(e); return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (N, N)), directed=False)[1]
E_ = lambda t, m: t.loc[m, ["i", "j"]].to_numpy()
ind = baru.assign(n=np.arange(M, N)).query("src == 'IARI'"); induk = np.stack([ind["n"], ind.groupby("induk")["n"].transform("first")], 1)
df["sama"] = comp([E_(q, (q["dino"] >= .9) & (q["titik"] >= 25) & (q["ncc"] >= .95) | (q["dino"] >= .985)), E_(q2, q2["sama"])])
df["grup"] = comp([E_(q, (q["dino"] >= .85) & (q["titik"] >= 15) | (q["dino"] >= .95)), E_(q2, q2["grup"]), induk])
df["dekat_uji"] = df.groupby("sama")["dekat_uji"].transform("any"); n0 = df.groupby("src").size()
bad = df.groupby("sama")["y"].transform(lambda v: v[v < 6].nunique()) > 1; print("dibuang karena label bertentangan:", df[bad].groupby("src").size().to_dict())
rank = {s: i for i, s in enumerate(["LAB", "INDIA", "KUPANG", "COLD", "LANKA", "PONOROGO", "KUNING", "COIMBATORE", "KEBUN", "WEB2019", "REDHO", "CAMPUR"] + BARU + UJI_SAJA)}
df = df[~bad].assign(r=lambda d: d["src"].map(rank)).sort_values(["r", "px"], ascending=[True, False]).drop_duplicates("sama").reset_index(drop=True)
t = df[df["src"] == "LAB"]; z = t["nama"].str.extract(r"(20\d{6})_(\d{6})"); w = pd.to_datetime(z[0] + z[1], format="%Y%m%d%H%M%S")
for k in t["y"].unique():  # LAB: foto berurutan <= 10 detik dianggap daun yang sama
    s = w[t["y"] == k].sort_values(); df.loc[s.index, "grup"] = 10**6 * (k + 1) + (s.diff().dt.total_seconds().fillna(99) > 10).cumsum()
print(pd.DataFrame({"awal": n0, "disimpan": df.groupby("src").size(), "daun_unik": df.groupby("src")["grup"].nunique()}))
print(pd.crosstab(df["src"], df["y"].map(lambda v: (K + ["lain"])[v]))); print("grup terbesar", df["grup"].value_counts().head(5).tolist())
X = np.stack([cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB) for b in df.pop("jpg")]); Y, SRC, G = df["y"].to_numpy(), df["src"].to_numpy(), df["grup"].to_numpy()

# %%
def leaf_mask(a):
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32); e = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3), lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
    d = cv2.GaussianBlur(np.clip(np.linalg.norm(lab[..., 1:] - np.median(e, 0)[1:], axis=2) * 4, 0, 255).astype(np.uint8), (5, 5), 0)
    return cv2.dilate(cv2.morphologyEx(cv2.threshold(d, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), np.ones((3, 3), np.uint8))
POLOS = np.isin(SRC, ["LAB", "PONOROGO", "KUNING", "SERGIPE"]); MASK = {i: leaf_mask(X[i]) for i in np.flatnonzero(POLOS)}; KEBUN = np.flatnonzero(np.isin(SRC, ["INDIA", "KUPANG", "COLD", "LANKA", "COIMBATORE", "IARI"]))
aug = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(40, v2.InterpolationMode.BILINEAR), v2.RandomResizedCrop(R, (.5, 1), (.75, 1.33), antialias=True),
                  v2.ColorJitter(.35, .35, .35, .03), v2.RandomApply([v2.GaussianBlur(7, (.5, 2.5))], .3), v2.RandomErasing(.25, (.02, .12))])
MEAN = torch.tensor([.485, .456, .406], device="cuda")[None, :, None, None]; STD = torch.tensor([.229, .224, .225], device="cuda")[None, :, None, None]
g1 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).cuda().permute(2, 0, 1).float() / 255
class Dino(nn.Module):
    def __init__(s):
        super().__init__(); s.b = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False); s.h = nn.Sequential(nn.Dropout(.2), nn.Linear(768, 4))
    def forward(s, x): o = s.b.forward_features(x); return s.h(torch.cat([o["x_norm_clstoken"], o["x_norm_patchtokens"].mean(1)], 1))
def build(kind):
    if kind == "dino": net = Dino(); return net.cuda(), [{"params": net.b.parameters(), "lr": 2e-5}, {"params": net.h.parameters(), "lr": 1e-3}]
    net = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1); net.classifier[2] = nn.Linear(768, 4)
    return net.cuda(), [{"params": net.features.parameters(), "lr": 1e-4}, {"params": net.classifier.parameters(), "lr": 5e-4}]
def fit(kind, tr, steps, seed=0, bs=32):
    torch.manual_seed(seed); rs = np.random.default_rng(seed); net, groups = build(kind); net.train(); opt = torch.optim.AdamW(groups, weight_decay=.05); sc = torch.amp.GradScaler("cuda")
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=.12); pool = {}
    TGT = torch.full((6, 4), .03, device="cuda"); W = torch.full((6, 4), .3, device="cuda"); W[2] = 1.  # label lain tidak pasti "tidak ada", jadi bobotnya kecil
    for k in range(6):
        if KE[k] >= 0: TGT[k, KE[k]] = .97; W[k, KE[k]] = 1.
    W[0, 2] = W[1, 2] = W[4, 0] = W[3, 2] = W[4, 1] = .1  # pasangan gejala yang memang sering muncul bersama
    for k in range(6):  # tiap kelas sama sering; sumber dibobot akar jumlah daun uniknya; lalu pilih daun, baru fotonya
        c = []
        for s in np.unique(SRC[tr][Y[tr] == k]):
            i = tr[(Y[tr] == k) & (SRC[tr] == s)]; c.append((len(np.unique(G[i])) ** .5 * {"REDHO": .3, "CAMPUR": .3, "SERGIPE": .6}.get(s, 1), [i[G[i] == u] for u in np.unique(G[i])]))
        if c: p = np.array([a for a, _ in c]); pool[k] = (p / p.sum(), [b for _, b in c])
    ks0 = np.array(list(pool)); pk = np.array([.07, .19, .3, .16, .16, .12])[ks0]; pk /= pk.sum(); bgs = np.intersect1d(KEBUN, tr)
    for _ in range(steps):
        ks = rs.choice(ks0, bs, p=pk); xs = []
        for k in ks:
            p, c = pool[k]; u = c[rs.choice(len(c), p=p)]; i = rs.choice(u[rs.integers(len(u))]); x = g1(X[i])
            if i in MASK and rs.random() < .6:  # daun beralas polos dipindah ke latar kebun yang dikaburkan
                m = F.avg_pool2d(torch.from_numpy(MASK[i]).cuda().float()[None, None], 3, 1, 1)[0]; b = g1(cv2.GaussianBlur(X[rs.choice(bgs)], (0, 0), float(rs.uniform(6, 18)))); x = x * m + b * (1 - m)
            xs.append(aug(x))
        x = torch.stack(xs).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.float16): kt = torch.from_numpy(ks).cuda(); loss = (F.binary_cross_entropy_with_logits(net((x - MEAN) / STD).float(), TGT[kt], reduction="none") * W[kt]).sum() / W[kt].sum() * 2
        opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
    return net.eval()
@torch.no_grad()
def predict(net, idx, size=280, act=torch.sigmoid):
    o = []
    for b in range(0, len(idx), 64):
        x = F.interpolate(torch.from_numpy(X[idx[b:b + 64]]).cuda().permute(0, 3, 1, 2).float() / 255, size, mode="bilinear", antialias=True); x = (x - MEAN) / STD
        with torch.autocast("cuda", dtype=torch.float16): o.append((act(net(x).float()) + act(net(x.flip(3)).float())) / 2)
    return torch.cat(o).cpu().numpy()

# %%
# A = hanya data lama, B = data lama + data baru. Resep latihannya sama, jadi selisihnya berasal dari data.
simpan = []; STEPS = 900; COBA = {"satu": ["KUPANG", "COLD", "LANKA", "IARI", "OOD"], "dua": ["INDIA", "PONOROGO", "WEB2019"]}[MODE]
dasar = (Y < 6) & ~np.isin(SRC, UJI_SAJA); buang = dasar & np.isin(G, G[df["dekat_uji"].to_numpy() & dasar]); dasar &= ~buang
print("data latih yang mirip foto uji, dibuang:", pd.Series(SRC[buang]).value_counts().to_dict(), "| data latih lama", int((dasar & ~np.isin(SRC, BARU)).sum()), "| dengan data baru", int(dasar.sum()))
def simpan_prob(nama, te, P):
    simpan.append(pd.DataFrame({"uji": nama, "src": SRC[te], "nama": df["nama"].to_numpy()[te], "asli": df["asli"].to_numpy()[te], "y": Y[te], "grup": G[te], **{f"{k}_{j}": v[:, j] for k, v in P.items() for j in range(4)}})); pd.concat(simpan).to_parquet(OUT / f"prob5_{MODE}.parquet")
for s in COBA:
    t0 = time.time(); te = np.flatnonzero(SRC == s); trB = np.flatnonzero(dasar & (SRC != s) & ~np.isin(G, G[te]) & ((s != "OOD") | (SRC != "COIMBATORE")))  # OOD berasal dari kebun yang sama dengan COIMBATORE
    trA = trB[~np.isin(SRC[trB], BARU)]; P = {}
    for nama, tr, seed in (("A0", trA, 0), ("B0", trB, 0), ("A1", trA, 1), ("B1", trB, 1)):
        P[nama] = predict(fit("dino", tr, STEPS, seed), te); torch.cuda.empty_cache()
    simpan_prob(s, te, P); ok = Y[te] < 6; t = KE[Y[te][ok]]
    for nama, p in P.items(): a = np.where(p[ok].max(1) < .5, -1, p[ok].argmax(1)); print(s, nama, "benar", round(float((a == t).mean()), 3), {(["sehat"] + GEJALA)[v + 1]: round(float((a[t == v] == v).mean()), 3) for v in np.unique(t)}, flush=True)
    print(round(time.time() - t0), "detik", flush=True)
if MODE == "dua":
    te = np.flatnonzero(np.isin(SRC, UJI_SAJA)); P = {}
    d = Dino().cuda(); d.load_state_dict({k: v.float() for k, v in torch.load(get("model4_dino.pt"), weights_only=True).items()}); P["porto"] = predict(d.eval(), te); tr = np.flatnonzero(dasar)
    for seed in (0, 1):
        P[f"A{seed}"] = predict(fit("dino", tr[~np.isin(SRC[tr], BARU)], 1500, seed), te); torch.cuda.empty_cache()
        net = fit("dino", tr, 1500, seed); torch.save({a: b.half() for a, b in net.state_dict().items()}, OUT / f"model5_{seed}.pt"); P[f"B{seed}"] = predict(net, te)
    simpan_prob("UJI_SAJA", te, P)
print("selesai")
