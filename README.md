# Cek daun cabai

Model kecil yang membaca empat gejala dari satu foto daun cabai: **bercak**, **keriting**, **menguning**, dan **lapisan putih**. Berjalan di browser, jadi fotonya tidak dikirim ke mana pun. Kalau keyakinannya di bawah 85%, model bilang tidak yakin.

Ini proyek belajar, bukan alat diagnosis.

*A small DINOv2 model that reads four symptoms from a chili leaf photo, entirely in the browser. This repo is mostly about testing it honestly: the first version scored 99.9% partly by looking at the background.*

## Kenapa 99,9% tidak dipercaya

Model pertama benar 99,9% pada satu dataset yang dibagi acak. Waktu daunnya dihapus dan hanya latarnya yang tersisa, model masih benar 92,6%, karena tiap kelas difoto di tempat berbeda. Pada foto kebun dari sumber lain, akurasinya jatuh ke 45–56%.

Karena itu data dan cara mengujinya disusun ulang:

1. 22.961 foto dari 12 dataset publik dikumpulkan.
2. Foto kembar dicari dengan DINOv2, lalu diperiksa dengan SIFT dan RANSAC. Tersisa 10.685 foto.
3. Satu sumber disisihkan bergantian. Model dilatih dengan sumber lainnya, lalu diuji pada sumber yang belum pernah dilihatnya.

## Hasil pada sumber yang belum pernah dilihat

Model menjawab sekitar 75% foto, dan rata-rata 85% jawabannya benar.

| Sumber | Benar saat menjawab |
|---|---|
| Foto kebun, WaruniSHA | 94% |
| Kumpulan foto dari web | 91% |
| Krishna River Basin, India | 89% |
| Ponorogo, beralas putih | 85% |
| Kupang | 80% |
| Foto jarak dekat dari India, COLD | 73% |

### Uji tambahan: 60 foto iNaturalist

| Yang diukur | Hasil | Selang 95% |
|---|---|---|
| Tanaman sehat dituduh sakit | 0 dari 30 | 0–11% |
| Tanaman sakit terdeteksi | 18 dari 30 (60%) | 42–75% |
| Jenis gejala tepat | 11 dari 30 (37%) | 22–54% |
| Benar saat model yakin | 29 dari 35 (83%) | 67–92% |

Foto dilabeli dengan melihatnya, dibantu asisten AI, sebelum model dijalankan. Labelnya bukan dari ahli tanaman, dan foto yang meragukan dibuang. Contoh bercak hanya 3 dan lapisan putih tidak ada, jadi ini uji kecil. Hasil per foto ada di [`uji-web/hasil.csv`](uji-web/hasil.csv).

## Kelemahan yang diketahui

- Tanaman utuh atau foto dari jauh sering salah dibaca. Pakai satu daun dari dekat.
- Lebih pandai membedakan sehat dan sakit daripada menyebut jenis gejalanya.
- 45% daun sehat di foto Kupang dikira bergejala.
- Hama dan penyakit di luar empat gejala bisa dijawab keliru dengan yakin.
- Menambah sekitar 4.800 foto sejenis hanya menaikkan ketepatan 0,5 poin, jadi model lamanya tetap dipakai.

## Isi repo

| Folder | Isi |
|---|---|
| `demo/` | Demo di browser. Jalankan `python demo/server.py`, lalu buka http://127.0.0.1:4400 |
| `saring/` | Mencari dan membuang foto kembar |
| `latih/` | Latihan dan penilaian. `latih4.py` adalah model yang dipakai, `nilai5.py` memuat aturan keputusan yang ditulis sebelum hasil dibuka |
| `ekspor/` | Mengubah model ke ONNX int8 (23 MB) |
| `uji-sendiri/` | Menilai model pada fotomu sendiri, lengkap dengan panduan memotret |
| `uji-web/` | Hasil dan tautan sumber uji iNaturalist |

Skrip latihan ditulis untuk notebook GPU di Kaggle dan membaca data dari `/kaggle/input`, jadi tidak langsung jalan di komputer lain. Dataset fotonya tidak disertakan.

### Menguji foto sendiri

Baca `uji-sendiri/PANDUAN.txt`, buat folder `uji-sendiri/foto/kebun-1/<gejala>/`, isi dengan foto, lalu:

```
pip install onnxruntime numpy pillow pillow-heif
python uji-sendiri/nilai.py
```

## Sumber data

- [Chili Leaf Disease Dataset](https://data.mendeley.com/datasets/wzc6r6w5w5/3) (CC BY 4.0), juga foto contoh di demo
- [Chilli dataset, COLD](https://data.mendeley.com/datasets/tf9dtfz9m6/2) (CC BY 4.0), juga foto contoh di demo
- [Krishna River Basin](https://data.mendeley.com/datasets/ymt8k9bjkn/3) (CC BY 4.0)
- [Kupang](https://www.kaggle.com/datasets/arniyusfin/chili-leaf-disease-image-dataset) (CC BY-SA 4.0)
- [Coimbatore](https://doi.org/10.6084/M9.FIGSHARE.32820110) (CC BY 4.0)
- [Web 2019](https://www.kaggle.com/datasets/crewsat/chili-leaf-disease-image-dataset) (CC BY 4.0)
- [Ponorogo](https://www.kaggle.com/datasets/abdulrosyidkun/chili-leaf-disease-ponorogo-east-java) (MIT)
- [Daun Cabai Keriting](https://www.kaggle.com/datasets/redhodev/dataset-daun-cabai-keriting-semoga-bermanfaat) (ODbL)
- [WaruniSHA](https://huggingface.co/datasets/WaruniSHA/chilli-diseases), [Chili Plant Disease](https://www.kaggle.com/datasets/dhenyd/chili-plant-disease), [Healthy vs Yellow](https://www.kaggle.com/datasets/silviarahma2702/chilli-leaf-healthy-vs-yellow), [CabaiData](https://www.kaggle.com/datasets/rafli1104/cabaidata) (lisensi tidak dicantumkan)

Model dasarnya [DINOv2](https://github.com/facebookresearch/dinov2) (Apache 2.0). Demo memakai [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT) serta font Handjet dan Schibsted Grotesk (OFL, lisensinya di `demo/fonts`).
