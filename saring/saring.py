# %% [markdown]
# # Menyaring foto kembar antar-dataset
# Pemeriksa 1 (DINOv2) mencari foto yang isinya mirip, termasuk yang dicerminkan atau diputar. Pemeriksa 2 (SIFT + RANSAC) mencocokkan titik detail untuk memastikan fotonya memang sama.
# %%
import io, json, collections, time
from pathlib import Path
from multiprocessing import Pool
import cv2, numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageOps
OUT, S, rng = Path("/kaggle/working"), 288, np.random.default_rng(0); cv2.setNumThreads(1)
K = ["antraknosa", "bercak", "sehat", "keriting", "menguning", "putih", "lain"]
EXT = {".jpg", ".jpeg", ".png", ".webp"}
def find(slug): return next(p for p in Path("/kaggle/input").rglob(slug) if p.is_dir())
A, B, H, C, Y, P, L = range(7)
SRC = {
 "LAB": ("mulberry-leaf-disease", {"anthracnose": A, "cercospora leaf spot": B, "fresh leaf": H, "leaf curl disease": C}),
 "INDIA": ("chilli", {"bacterial spot": B, "cercospora leaf spot": B, "curl virus": C, "healthy leaf": H, "nutrition deficiency": Y, "white spot": P}),
 "KUPANG": ("arniyusfin/chili-leaf-disease-image-dataset", {"bacterial spot": B, "cercospora leaf spot": B, "curl virus": C, "healthy leaf": H, "nutrition deficiency": Y}),
 "WEB2019": ("crewsat/chili-leaf-disease-image-dataset", {"curl": C, "healthy": H, "spot": B, "whitefly": P, "yellowish": Y, "yellowfish": Y}),
 "PONOROGO": ("chili-leaf-disease-ponorogo-east-java", {"curly": C, "health": H, "leaf_spot": B, "yellow_light": Y}),
 "KUNING": ("chilli-leaf-healthy-vs-yellow", {"cabai_kuning": Y, "cabai_sehat": H}),
 "KEBUN": ("chili-plant-disease", {"healthy": H, "leaf curl": C, "leaf spot": B, "whitefly": P, "yellowish": Y}),
 "REDHO": ("dataset-daun-cabai-keriting-semoga-bermanfaat", {"daun_bercak": B, "daun_keriting": C, "daun_sehat": H}),
 "CAMPUR": ("cabaidata", {"cabai_bercak_daun": B, "cabai_daun_menggulung": C, "cabai_kekurangan_nutrisi": Y, "cabai_sehat": H, "cabai_spot_putih": P}),
}
items = []  # (sumber, kelas asli, label, nama, sumber gambar)
base = Path("/kaggle/input/datasets")
for n, (slug, m) in SRC.items():
    root = next((o / slug.split("/")[-1] for o in base.iterdir() if (o / slug.split("/")[-1]).exists() and ("/" not in slug or o.name == slug.split("/")[0])))
    for p in sorted(root.rglob("*")):
        k = p.parent.name.strip().lower()
        if p.suffix.lower() in EXT and k in m and "Augmented" not in str(p): items.append((n, k, m[k], p.name, p))
HF = "https://huggingface.co/datasets/"
def hf(n, repo, files, names, m, cap=None):
    t = pd.concat([pd.read_parquet(f"{HF}{repo}/resolve/main/{f}", columns=["image", "label"]).pipe(lambda q: q if cap is None else q.groupby("label", group_keys=False).sample(cap, random_state=0)) for f in files])
    for i, (b, l) in enumerate(zip(t["image"], t["label"])): items.append((n, names[l], m[l], f"{n}_{i}", b["bytes"]))
hf("COLD", "Project-AgML/COLD_chili_leaf_disease_classification", ["raw/train-00000-of-00001.parquet"], ["cercospora", "healthy", "mites_thrips", "nutritional", "powdery"], [B, H, C, Y, P])
hf("LANKA", "WaruniSHA/chilli-diseases", [f"data/train-0000{i}-of-00003.parquet" for i in range(3)], ["antraknosa", "cercospora", "curl", "powdery", "good", "naarati", "others", "worms"], [A, B, C, P, H, L, L, L])
hf("COIMBATORE", "InriaXagriscienceFM/chilli_pepper_chilli_leaf_curl_virus_chilcv_f_classification", ["data/train-00001-of-00003.parquet", "data/train-00002-of-00003.parquet"], ["healthy", "initial", "severe"], [H, C, C], 550) if False else None
for f, caps in (("data/train-00001-of-00003.parquet", {0: 600, 1: 300}), ("data/train-00002-of-00003.parquet", {0: 200, 1: 200, 2: 500})):
    t = pd.read_parquet(f"{HF}InriaXagriscienceFM/chilli_pepper_chilli_leaf_curl_virus_chilcv_f_classification/resolve/main/{f}", columns=["image", "label"])
    for l, c in caps.items():
        for i, b in t[t["label"] == l].sample(c, random_state=0)["image"].items(): items.append(("COIMBATORE", ["healthy", "initial", "severe"][l], H if l == 0 else C, f"{f[11:16]}_{i}", b["bytes"]))
    del t
def box(p):
    im = Image.open(p if isinstance(p, Path) else io.BytesIO(p)); w0, h0 = im.size
    if isinstance(p, Path): im.draft("RGB", (700, 700))
    im = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (S, S), Image.LANCZOS); a = np.asarray(im)
    def sift(g):
        k, d = cv2.SIFT_create(220, contrastThreshold=.02).detectAndCompute(g, None)
        return (np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)) if d is None else (np.float32([q.pt for q in k]), d.astype(np.uint8))
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY); b = io.BytesIO(); im.save(b, "JPEG", quality=94); return b.getvalue(), w0 * h0, sift(g), sift(g[:, ::-1].copy())
def safe(i):
    try: return box(items[i][4])
    except Exception as e: return None
t0 = time.time()
with Pool(4) as pool: R = pool.map(safe, range(len(items)), chunksize=16)
ok = [i for i, r in enumerate(R) if r]; print("foto", len(items), "rusak", len(items) - len(ok), round(time.time() - t0), "detik")
items = [items[i][:4] for i in ok]; R = [R[i] for i in ok]
df = pd.DataFrame(items, columns=["src", "asli", "y", "nama"]); df["px"] = [r[1] for r in R]; df["jpg"] = [r[0] for r in R]
print(pd.crosstab(df["src"], df["y"].map(lambda v: K[v])))
df.to_parquet(OUT / "foto.parquet")
# %%
net = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").cuda().eval().half()
MEAN = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1); STD = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
dec = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), 1), cv2.COLOR_BGR2RGB)
E = [[] for _ in range(8)]
with torch.no_grad():
    for b in range(0, len(df), 128):
        x = torch.from_numpy(np.stack([dec(j) for j in df["jpg"][b:b + 128]])).cuda().permute(0, 3, 1, 2).float() / 255
        x = ((torch.nn.functional.interpolate(x, 224, mode="bilinear", antialias=True) - MEAN) / STD).half()
        for v in range(8): E[v].append(torch.nn.functional.normalize(net(torch.rot90(x.flip(3) if v >= 4 else x, v % 4, (2, 3))).float(), dim=1))
E = [torch.cat(e) for e in E]; N = len(df); best = {}
for v in range(8):
    for b in range(0, N, 1024):
        s = E[v][b:b + 1024] @ E[0].T; s[torch.arange(len(s)), torch.arange(b, b + len(s))] = -1
        val, idx = s.topk(12, 1)
        for i, (q, w) in enumerate(zip(val.cpu().numpy(), idx.cpu().numpy()), b):
            for c, j in zip(q, w):
                if c < .72: break
                key = (min(i, j), max(i, j), v >= 4)
                if c > best.get(key, 0): best[key] = float(c)
pairs = [(int(i), int(j), bool(f), c) for (i, j, f), c in best.items()]; print("pasangan dicurigai DINOv2:", len(pairs))
def verify(q):
    i, j, f, c = q; (ka, da), (kb, db) = R[i][3 if f else 2], R[j][2]
    if len(da) < 8 or len(db) < 8: return 0, 0., 0.
    m = [a for a, b in cv2.BFMatcher().knnMatch(da.astype(np.float32), db.astype(np.float32), k=2) if a.distance < .78 * b.distance]
    if len(m) < 6: return 0, 0., 0.
    M, ok = cv2.estimateAffinePartial2D(np.float32([ka[a.queryIdx] for a in m]), np.float32([kb[a.trainIdx] for a in m]), ransacReprojThreshold=5)
    if M is None: return 0, 0., 0.
    a, b = (cv2.cvtColor(dec(df["jpg"].iat[z]), cv2.COLOR_RGB2GRAY) for z in (i, j)); a = a[:, ::-1].copy() if f else a
    w = cv2.warpAffine(a, M, (S, S)); on = cv2.warpAffine(np.full((S, S), 255, np.uint8), M, (S, S)) > 0; n = int(ok.sum())
    if on.mean() < .1: return n, n / len(m), 0.
    u, t = (cv2.GaussianBlur(z, (0, 0), 2)[on].astype(float) for z in (w, b)); return n, n / len(m), float(np.corrcoef(u, t)[0, 1])
t0 = time.time()
with Pool(4) as pool: V = pool.map(verify, pairs, chunksize=64)
q = pd.DataFrame([p + v for p, v in zip(pairs, V)], columns=["i", "j", "cermin", "dino", "titik", "rasio", "ncc"]); print("verifikasi", round(time.time() - t0), "detik")
q.to_parquet(OUT / "pasangan.parquet"); np.save(OUT / "dino.npy", E[0].half().cpu().numpy())
q["si"], q["sj"], q["beda"] = df["src"].to_numpy()[q["i"]], df["src"].to_numpy()[q["j"]], df["y"].to_numpy()[q["i"]] != df["y"].to_numpy()[q["j"]]
print(pd.crosstab(pd.cut(q["titik"], [-1, 5, 10, 15, 25, 50, 999]), pd.cut(q["ncc"], [-1.1, .3, .6, .8, .9, .95, 1.1])))
same = q[(q["titik"] >= 12) & (q["ncc"] >= .9)]
print("foto sama antar/dalam sumber (titik>=12, ncc>=.9):"); print(pd.crosstab(same["si"], same["sj"])); print("label bertentangan:", same["beda"].sum())
def sheet(name, sel):
    s = Image.new("RGB", (1040, 160 * 6), "white"); d = ImageDraw.Draw(s)
    for n, (_, r) in enumerate(sel.sample(min(24, len(sel)), random_state=1).iterrows()):
        x, y = n % 4 * 260, n // 4 * 160
        for o, z in ((0, r["i"]), (128, r["j"])): s.paste(Image.fromarray(dec(df["jpg"].iat[z])).resize((126, 126)), (x + o, y + 28))
        d.text((x, y), f"{r['si']}:{K[df['y'].iat[r['i']]]} | {r['sj']}:{K[df['y'].iat[r['j']]]}\ndino {r['dino']:.2f} titik {r['titik']} ncc {r['ncc']:.2f}", fill="black")
    s.save(OUT / name, quality=80)
sheet("p1_yakin_sama.jpg", same[same["i"] % 3 == 0]); sheet("p2_ragu.jpg", q[(q["titik"] >= 8) & (q["ncc"].between(.6, .9))]); sheet("p3_dino_tinggi_titik_rendah.jpg", q[(q["dino"] > .9) & (q["titik"] < 8)])
sheet("p4_batas.jpg", q[q["titik"].between(8, 14) & (q["ncc"] >= .85)]); sheet("p5_label_beda.jpg", same[same["beda"]])
print("selesai")
