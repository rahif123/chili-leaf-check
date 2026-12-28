"use strict";
const GEJALA = [
  { nama: "Bercak atau jaringan mati", pendek: "bercak", ket: "Ada pola bercak atau bagian yang mengering. Penyebabnya bisa jamur, termasuk antraknosa dan Cercospora, atau bakteri." },
  { nama: "Keriting", pendek: "keriting", ket: "Daun tampak menggulung, mengecil, atau berkerut. Penyebab umumnya virus, tungau, atau thrips." },
  { nama: "Menguning", pendek: "menguning", ket: "Warna daun tampak menguning. Penyebabnya bisa kekurangan hara atau virus kuning." },
  { nama: "Bintik atau lapisan putih", pendek: "putih", ket: "Ada bintik atau lapisan putih di daun. Penyebabnya bisa embun tepung atau kutu kebul." },
];
const CONTOH = [["bercak", "Bercak"], ["keriting", "Keriting"], ["menguning", "Menguning"], ["putih", "Putih"], ["sehat", "Sehat"]];
// Diuji pada enam sumber foto yang tidak dilatih: dengan batas 85%, sekitar 75% foto dijawab dan 85% jawabannya benar.
const YAKIN = 0.85, HIJAU = 0.03, N = 280, PETAK = 7, BESAR = 23.4e6;
const $ = (id) => document.getElementById(id);
const foto = $("foto"), peta = $("peta");
let sesi, giliran = 0, terakhir;

ort.env.wasm.wasmPaths = new URL("ort/", document.baseURI).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, Math.max(1, navigator.hardwareConcurrency >> 1)) : 1;
ort.env.wasm.proxy = true; // hitungan di worker supaya halaman tidak macet

const tulis = (judul, ket) => { $("judul").textContent = judul; $("ket").textContent = ket; };

async function unduhModel() {
  const r = await fetch("model/daun.onnx");
  if (!r.ok) throw new Error("model " + r.status);
  const baca = r.body.getReader(), bagian = [];
  let n = 0;
  for (;;) {
    const { done, value } = await baca.read();
    if (done) break;
    bagian.push(value); n += value.length;
    $("muat").value = Math.min(n / BESAR, 1);
  }
  const semua = new Uint8Array(n);
  let o = 0;
  for (const b of bagian) { semua.set(b, o); o += b.length; }
  return ort.InferenceSession.create(semua, { executionProviders: ["wasm"] });
}
function siapkan() {
  if (!sesi) {
    $("muat").hidden = false;
    sesi = unduhModel().finally(() => { $("muat").hidden = true; });
    sesi.catch(() => { sesi = undefined; }); // boleh dicoba lagi
  }
  return sesi;
}

// Diperkecil setengah demi setengah supaya bercak kecil tidak hilang.
function kecilkan(gbr, sisi) {
  let w = gbr.width, h = gbr.height, asal = gbr;
  for (;;) {
    const a = Math.max(sisi, w >> 1), b = Math.max(sisi, h >> 1), akhir = a === sisi && b === sisi;
    const c = new OffscreenCanvas(a, b), x = c.getContext("2d", { willReadFrequently: akhir });
    x.imageSmoothingQuality = "high";
    x.drawImage(asal, 0, 0, a, b);
    if (akhir) return x.getImageData(0, 0, sisi, sisi).data;
    asal = c; w = a; h = b;
  }
}
function porsiHijau(d) {
  let n = 0;
  for (let i = 0; i < d.length; i += 4) {
    const r = d[i], g = d[i + 1], b = d[i + 2], mx = Math.max(r, g, b), c = mx - Math.min(r, g, b);
    if (mx < 31 || c / mx < 0.15) continue;
    const h = mx === r ? 60 * (g - b) / c : mx === g ? 120 + 60 * (b - r) / c : 240 + 60 * (r - g) / c;
    if (h > 40 && h < 176) n++;
  }
  return n / (N * N);
}
const tensor = (d) => {
  const t = new Float32Array(3 * N * N);
  for (let i = 0; i < N * N; i++) for (let c = 0; c < 3; c++) t[c * N * N + i] = d[i * 4 + c] / 255;
  return t;
};
const cermin = (t) => {
  const u = new Float32Array(t.length);
  for (let i = 0; i < t.length; i += N) for (let x = 0; x < N; x++) u[i + x] = t[i + N - 1 - x];
  return u;
};
// Datanya disalin karena worker mengambil alih isi aslinya.
const nilai = async (m, t) => Array.from((await m.run({ foto: new ort.Tensor("float32", t.slice(), [1, 3, N, N]) })).skor.data);
const logit = (p) => Math.log(p / (1 - p));

function gambarPeta(v) {
  const hi = Math.max(...v, 1e-6), x = peta.getContext("2d");
  x.clearRect(0, 0, PETAK, PETAK);
  v.forEach((s, i) => {
    const t = Math.max(0, s) / hi;
    x.fillStyle = t > 0.35 ? `rgba(255,210,87,${0.4 * t})` : `rgba(5,13,10,${0.55 * (1 - t)})`;
    x.fillRect(i % PETAK, i / PETAK | 0, 1, 1);
  });
}
// Tiap petak ditutup bergantian. Kalau keyakinan turun, petak itu memang berpengaruh.
async function cariBagian() {
  const aku = giliran, { t, k } = terakhir, m = await siapkan(), sisi = N / PETAK, v = new Array(PETAK * PETAK).fill(0), x = peta.getContext("2d");
  $("cari").disabled = true; $("ketpeta").hidden = false; peta.classList.add("nyala");
  try {
    const rata = [0, 1, 2].map((c) => { let s = 0; for (let i = 0; i < N * 12; i++) s += t[c * N * N + i]; return s / (N * 12); });
    const awal = logit((await nilai(m, t))[k]);
    for (let i = 0; i < v.length; i++) {
      if (aku !== giliran) return;
      $("ketpeta").textContent = `Menutup petak ${i + 1} dari ${v.length}`;
      const u = t.slice(), py = (i / PETAK | 0) * sisi, px = (i % PETAK) * sisi;
      x.clearRect(0, 0, PETAK, PETAK); x.fillStyle = "rgba(5,13,10,.75)"; x.fillRect(i % PETAK, i / PETAK | 0, 1, 1);
      for (let c = 0; c < 3; c++) for (let b = 0; b < sisi; b++) u.fill(rata[c], c * N * N + (py + b) * N + px, c * N * N + (py + b) * N + px + sisi);
      v[i] = awal - logit((await nilai(m, u))[k]);
    }
    if (aku !== giliran) return;
    gambarPeta(v); window.__peta = v;
    $("ketpeta").textContent = `Petak yang terang paling memengaruhi tebakan "${GEJALA[k].pendek}".`;
    $("cari").hidden = true;
  } catch (g) {
    console.error(g);
    if (aku === giliran) { peta.classList.remove("nyala"); $("ketpeta").textContent = "Pencarian berhenti. Tekan tombolnya untuk mencoba lagi."; }
  } finally { if (aku === giliran) $("cari").disabled = false; }
}
function gambarSkor(p) {
  $("skor").replaceChildren(...[0, 1, 2, 3].sort((a, b) => p[b] - p[a]).map((k) => {
    const d = document.createElement("div"), t = document.createElement("dt"), v = document.createElement("dd"), b = document.createElement("dd"), i = document.createElement("i");
    d.className = p[k] >= 0.5 ? "juara" : "";
    t.textContent = GEJALA[k].nama; v.textContent = Math.round(p[k] * 100) + "%";
    b.className = "bar"; b.setAttribute("aria-hidden", "true"); i.style.transform = `scaleX(${p[k]})`; b.append(i); d.append(t, v, b);
    return d;
  }));
  $("skor").hidden = false;
}
function simpulkan(p) {
  const urut = [0, 1, 2, 3].sort((a, b) => p[b] - p[a]), [k, k2] = urut, ada = urut.filter((g) => p[g] >= 0.5), sehat = 1 - p[k];
  if (Math.max(p[k], sehat) < YAKIN) {
    const dua = [[p[k], GEJALA[k].pendek], [p[k2], GEJALA[k2].pendek], [sehat, "tidak bergejala"]].sort((a, b) => b[0] - a[0]).slice(0, 2).map((c) => c[1]);
    return ["Model tidak yakin", `${ada.length > 1 ? "Mungkin ada dua gejala" : "Dua kemungkinan terdekat"}: ${dua[0]} ${ada.length > 1 ? "dan" : "atau"} ${dua[1]}. Coba foto satu daun dari lebih dekat dengan cahaya yang rata.`];
  }
  if (!ada.length) return ["Tidak terlihat gejala", "Model tidak melihat bercak, keriting, menguning, atau lapisan putih. Daunnya tetap bisa punya masalah lain."];
  const lain = ada.slice(1).map((g) => GEJALA[g].pendek);
  return [GEJALA[k].nama, GEJALA[k].ket + (lain.length ? ` Terlihat juga gejala ${lain.join(" dan ")}.` : "")];
}

async function periksa(blob, contoh) {
  const aku = ++giliran;
  document.querySelectorAll("#contoh button").forEach((b, i) => b.setAttribute("aria-pressed", i === contoh));
  $("skor").hidden = true; $("cari").hidden = true; $("cari").disabled = false; $("ketpeta").hidden = true; peta.classList.remove("nyala");
  let gbr;
  try { gbr = await createImageBitmap(blob, { imageOrientation: "from-image" }); }
  catch { if (aku === giliran) tulis("Foto ini tidak bisa dibuka", "Coba simpan sebagai JPG atau PNG, lalu pilih lagi."); return; }
  if (aku !== giliran) return;
  // Bagian tengah dipotong persegi, sama dengan yang tampil di layar.
  const s = Math.min(gbr.width, gbr.height);
  const kotak = new OffscreenCanvas(s, s);
  kotak.getContext("2d").drawImage(gbr, (gbr.width - s) / 2, (gbr.height - s) / 2, s, s, 0, 0, s, s);
  const x = foto.getContext("2d");
  x.imageSmoothingQuality = "high"; x.drawImage(kotak, 0, 0, foto.width, foto.height);
  foto.setAttribute("aria-label", "Foto yang diperiksa"); $("ajakan").hidden = true;
  const d = kecilkan(kotak, N);
  if (porsiHijau(d) < HIJAU) return tulis("Daunnya tidak terlihat", "Hampir tidak ada warna daun di foto ini. Dekatkan kamera sampai satu daun mengisi bingkai.");
  tulis("Sedang memeriksa", "Pemakaian pertama lebih lama karena model diunduh dulu.");
  try {
    const m = await siapkan();
    if (aku !== giliran) return;
    const t = tensor(d), a = await nilai(m, t);
    if (aku !== giliran) return;
    const b = await nilai(m, cermin(t)); // foto dan cerminannya dirata-rata, sama seperti saat diuji
    if (aku !== giliran) return;
    const p = a.map((v, i) => (v + b[i]) / 2), k = p.indexOf(Math.max(...p));
    terakhir = { t, k };
    gambarSkor(p); tulis(...simpulkan(p));
    $("cari").hidden = p[k] < 0.5;
    window.__hasil = { p, k };
  } catch (g) {
    console.error(g);
    if (aku === giliran) tulis("Model gagal dimuat", "Periksa koneksi internetmu, lalu pilih fotonya sekali lagi.");
  }
}

for (const id of ["berkas", "kamera"]) $(id).addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) periksa(f); });
$("cari").addEventListener("click", cariBagian);
addEventListener("dragover", (e) => { e.preventDefault(); $("bingkai").classList.add("seret"); });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("bingkai").classList.remove("seret"); });
addEventListener("drop", (e) => { e.preventDefault(); $("bingkai").classList.remove("seret"); const f = e.dataTransfer.files[0]; if (f) periksa(f); });
$("contoh").append(...CONTOH.map(([berkas, nama], i) => {
  const b = document.createElement("button"), g = new Image(), s = document.createElement("span");
  b.type = "button"; b.setAttribute("aria-pressed", "false"); g.src = `contoh/${berkas}.jpg`; g.alt = ""; s.textContent = nama; b.append(g, s);
  b.addEventListener("click", async () => {
    try { const r = await fetch(g.src); if (!r.ok) throw 0; periksa(await r.blob(), i); }
    catch { tulis("Contoh gagal dimuat", "Periksa koneksi internetmu, lalu coba lagi."); }
  });
  return b;
}));
