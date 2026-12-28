# Menilai model yang dipakai di porto pada foto sendiri: foto/<tempat>/<gejala>/*.jpg. Foto ini hanya untuk UJI, jangan dilatih.
# ATURAN, ditulis 28 Des 2026 sebelum ada satu foto pun:
#  - Angka utama: (1) daun sehat yang dituduh sakit, (2) daun sakit yang terdeteksi, (3) ketepatan saat model menjawab (yakin >= 85%).
#  - Baru boleh ditulis di porto bila ada minimal 30 daun sehat dan 30 daun sakit dari tempat yang sama. Hasil jelek tetap ditulis.
#  - Bila latar foto saja bisa menebak sehat/sakit > 70%, fotonya tidak adil dan angkanya tidak dipakai.
import sys, csv, numpy as np, onnxruntime as ort
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError: pass
sys.stdout.reconfigure(encoding="utf8")
DI = Path(__file__).parent; FOTO = Path(sys.argv[1]) if len(sys.argv) > 1 else DI / "foto"; HASIL = Path(sys.argv[2]) if len(sys.argv) > 2 else DI
N = ["bercak", "keriting", "menguning", "putih"]; YAKIN = .85
S = ort.InferenceSession(str(DI.parent / "demo/model/daun.onnx"), providers=["CPUExecutionProvider"])
def buka(f):
    a = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); w, h = a.size; s = min(w, h)
    return a.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((280, 280), Image.LANCZOS if s > 280 else Image.BICUBIC)
def skor(a):
    x = np.asarray(a, np.float32).transpose(2, 0, 1)[None] / 255
    return (S.run(None, {"foto": x})[0][0] + S.run(None, {"foto": np.ascontiguousarray(x[..., ::-1])})[0][0]) / 2
def sidik(a):
    g = np.asarray(a.convert("L").resize((9, 8)), int); return (g[:, 1:] > g[:, :-1]).ravel()
def rentang(k, n):  # selang Wilson 95%
    if not n: return "belum ada foto"
    z, p = 1.96, k / n; t = (p + z * z / 2 / n) / (1 + z * z / n); d = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return f"{p:4.0%}  ({k} dari {n}; kemungkinan sebenarnya {max(0, t - d):.0%}-{min(1, t + d):.0%})"
B = []
for f in sorted(FOTO.glob("*/*/*")):
    if f.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".heic"): continue
    if f.parent.name not in N + ["sehat"]: print("dilewati, nama folder gejala tidak dikenal:", f); continue
    try: a = buka(f)
    except Exception as e: print("tidak bisa dibuka:", f.name, e); continue
    p = skor(a); t = "sehat" if p.max() < .5 else N[p.argmax()]
    B.append(dict(tempat=f.parent.parent.name, asli=f.parent.name, foto=f.name, tebak=t, yakin=max(p.max(), 1 - p.max()) if t != "sehat" else 1 - p.max(), p=p, a=a, s=sidik(a)))
if not B: sys.exit(f"Belum ada foto. Masukkan ke {FOTO}\\kebun-1\\sehat, \\bercak, dan seterusnya, lalu jalankan lagi.")
for i, b in enumerate(B):
    for c in B[:i]:
        if (b["s"] != c["s"]).sum() <= 5: print(f"MIRIP SEKALI, mungkin daun yang sama: {c['asli']}/{c['foto']} dan {b['asli']}/{b['foto']}"); break
def rapor(X, judul):
    h = [b for b in X if b["asli"] == "sehat"]; k = [b for b in X if b["asli"] != "sehat"]; j = [b for b in X if b["yakin"] >= YAKIN]
    print(f"\n== {judul}: {len(h)} daun sehat, {len(k)} daun sakit")
    print("  sehat dituduh sakit :", rentang(sum(b["tebak"] != "sehat" for b in h), len(h)))
    print("  sakit terdeteksi    :", rentang(sum(b["tebak"] != "sehat" for b in k), len(k)))
    print("  jenis gejala tepat  :", rentang(sum(b["tebak"] == b["asli"] for b in k), len(k)))
    print("  model mau menjawab  :", rentang(len(j), len(X)))
    print("  benar saat menjawab :", rentang(sum(b["tebak"] == b["asli"] for b in j), len(j)))
    adil = None
    if min(len(h), len(k)) >= 10:  # tebak sehat/sakit hanya dari pinggir foto, tiap foto diuji oleh model yang tidak melihatnya
        F = []
        for b in X:
            a = np.asarray(b["a"], float); q = np.concatenate([a[:14].reshape(-1, 3), a[-14:].reshape(-1, 3), a[:, :14].reshape(-1, 3), a[:, -14:].reshape(-1, 3)]); F.append(np.r_[q.mean(0), q.std(0)])
        F = np.array(F); y = np.array([b["asli"] != "sehat" for b in X]); benar = np.zeros(len(y), bool)
        for g in range(10):
            u = np.arange(len(y)) % 10 == g; l = ~u; Z = np.c_[(F - F[l].mean(0)) / (F[l].std(0) + 1e-6), np.ones(len(F))]; w = np.where(y[l], .5 / y[l].mean(), .5 / (1 - y[l].mean()))
            c = np.linalg.solve(Z[l].T @ (Z[l] * w[:, None]) + np.eye(Z.shape[1]), Z[l].T @ (w * (2. * y[l] - 1))); benar[u] = (Z[u] @ c > 0) == y[u]
        adil = (benar[y].mean() + benar[~y].mean()) / 2; print(f"  tebak dari latar    : {adil:4.0%}  (50% = adil, di atas 70% = foto tidak adil)")
    cukup = len(h) >= 30 and len(k) >= 30
    print("  KESIMPULAN:", f"belum cukup, kurang {max(0, 30 - len(h))} daun sehat dan {max(0, 30 - len(k))} daun sakit" if not cukup else "foto tidak adil, ulangi dengan latar yang sama" if adil > .7 else "cukup untuk ditulis di porto")
for t in sorted({b["tempat"] for b in B}): rapor([b for b in B if b["tempat"] == t], t)
if len({b["tempat"] for b in B}) > 1: rapor(B, "semua tempat")
K = ["sehat"] + N; print("\nBaris = sebenarnya, kolom = tebakan model"); print(" " * 11 + "".join(f"{k:>11}" for k in K))
for a in K:
    if any(b["asli"] == a for b in B): print(f"{a:11}" + "".join(f"{sum(b['asli'] == a and b['tebak'] == t for b in B):11d}" for t in K))
with open(HASIL / "hasil.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f); w.writerow(["tempat", "asli", "foto", "tebak", "yakin"] + N); [w.writerow([b["tempat"], b["asli"], b["foto"], b["tebak"], f"{b['yakin']:.2f}"] + [f"{v:.2f}" for v in b["p"]]) for b in B]
R = sorted([b for b in B if b["tebak"] != b["asli"]], key=lambda b: -b["yakin"])[:40]
if R:
    W = Image.new("RGB", (8 * 180, -(-len(R) // 8) * 200), "white"); d = ImageDraw.Draw(W)
    for i, b in enumerate(R): x, y = i % 8 * 180, i // 8 * 200; W.paste(b["a"].resize((174, 174)), (x, y + 20)); d.text((x + 2, y + 4), f"{b['asli']} > {b['tebak']} {b['yakin']:.0%}", fill="black")
    W.save(HASIL / "yang-salah.jpg", quality=88)
print(f"\nRincian tiap foto: hasil.csv" + (f". {len(R)} tebakan salah yang paling yakin: yang-salah.jpg" if R else ""))
