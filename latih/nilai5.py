# Membandingkan A (data lama) dan B (lama + IARI + Sergipe) pada sumber yang tidak ikut dilatih.
# ATURAN, ditetapkan sebelum hasil dibuka: B dipakai hanya bila (1) rata-rata ketepatan antar sumber naik >= 1 poin dan
# batas bawah selang 95%-nya (bootstrap per daun) di atas 0, (2) alarm palsu daun sehat rata-rata tidak naik > 1 poin, (3) tidak ada sumber yang turun > 5 poin.
import sys, glob, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf8"); KE = np.array([0, 0, -1, 1, 2, 3]); YAKIN = .85
D = pd.concat([pd.read_parquet(f) for f in sys.argv[1:]], ignore_index=True); rng = np.random.default_rng(0)
p = lambda d, k: d[[f"{k}_{j}" for j in range(4)]].to_numpy()
def tebak(P): return np.where(P.max(1) < .5, -1, P.argmax(1)), np.where(P.max(1) < .5, 1 - P.max(1), P.max(1))
def ukur(d, P):  # bobot tiap daun sama, supaya daun yang difoto berkali-kali tidak mendominasi
    t = KE[d["y"].to_numpy().clip(0, 5)]; a, y = tebak(P); w = 1 / d.groupby("grup")["y"].transform("size").to_numpy(); s = t == -1; j = y >= YAKIN; m = lambda v, q: float(np.average(v[q], weights=w[q])) if q.any() else np.nan
    b = a == t; return dict(benar=np.mean([m(b, t == k) for k in np.unique(t)]), alarm=m(a != -1, s), lolos=m(a == -1, ~s), jawab=m(j, j | True), benar_yakin=m(b, j))
S = D[D["uji"] != "UJI_SAJA"]; hasil = []
for u, d in S.groupby("uji"):
    d = d[d["y"] < 6].reset_index(drop=True); r = {k: ukur(d, (p(d, k + "0") + p(d, k + "1")) / 2) for k in "AB"}; seed = [ukur(d, p(d, f"B{i}"))["benar"] - ukur(d, p(d, f"A{i}"))["benar"] for i in (0, 1)]
    g = d["grup"].unique(); idx = {k: np.flatnonzero(d["grup"] == k) for k in g}; bs = []
    for _ in range(300):
        i = np.concatenate([idx[k] for k in rng.choice(g, len(g))]); e = d.iloc[i].reset_index(drop=True); bs.append(ukur(e, (p(e, "B0") + p(e, "B1")) / 2)["benar"] - ukur(e, (p(e, "A0") + p(e, "A1")) / 2)["benar"])
    hasil.append(dict(uji=u, foto=len(d), daun=len(g), **{f"{m}_{k}": r[k][m] * 100 for m in ("benar", "alarm", "lolos", "jawab", "benar_yakin") for k in "AB"}, seed0=seed[0] * 100, seed1=seed[1] * 100, bs=np.array(bs) * 100))
H = pd.DataFrame(hasil).set_index("uji"); B = np.stack(H.pop("bs")).mean(0); print(H.round(1).T.to_string()); sel = H["benar_B"] - H["benar_A"]; al = H["alarm_B"] - H["alarm_A"]
print(f"\nrata-rata benar A {H.benar_A.mean():.1f} B {H.benar_B.mean():.1f} selisih {sel.mean():+.1f} [{np.nanpercentile(B, 2.5):+.1f}, {np.nanpercentile(B, 97.5):+.1f}] | alarm palsu A {H.alarm_A.mean():.1f} B {H.alarm_B.mean():.1f} | sumber terburuk {sel.min():+.1f} ({sel.idxmin()})")
print("ATURAN:", "PAKAI B" if sel.mean() >= 1 and np.nanpercentile(B, 2.5) > 0 and al.mean() <= 1 and sel.min() >= -5 else "TETAP model lama")
U = D[D["uji"] == "UJI_SAJA"]
if len(U):
    print("\nSet yang tidak pernah dilatih: % foto ditandai SAKIT (OOD satu kebun dengan data lama; BRIN hanya berlabel varietas, jadi keduanya bukan bukti)")
    o = []
    for (s, a), d in U.groupby(["src", "asli"]):
        w = 1 / d.groupby("grup")["y"].transform("size"); o.append(dict(src=s, label=a, daun=d["grup"].nunique(), porto=np.average(tebak(p(d, "porto"))[0] != -1, weights=w) * 100, **{k: np.average(tebak((p(d, k + "0") + p(d, k + "1")) / 2)[0] != -1, weights=w) * 100 for k in "AB"}))
    print(pd.DataFrame(o).round(1).to_string(index=False))
