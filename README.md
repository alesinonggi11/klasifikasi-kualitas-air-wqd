# Sistem Hibrida Klasifikasi Kualitas Air WQD

Aplikasi Streamlit ini menggunakan **satu sistem klasifikasi hibrida** yang mengikuti rancangan pada `penelitian_hibrida.ipynb`:

**Input 14 fitur → preprocessing → QDA + MLP + Forward Chaining-Certainty Factor → normalisasi skor CF → Weighted Decision Fusion → satu prediksi akhir (Excellent / Good / Poor).**

Dataset `WQD.xlsx` memiliki 4.300 baris, 14 fitur, dan target `Water Quality` dengan label 0, 1, 2. Pemetaan kelas pada notebook: `0 = Excellent`, `1 = Good`, `2 = Poor`.

## Komponen metodologi

- **QDA:** `QuadraticDiscriminantAnalysis`, `reg_param = 0.00`.
- **MLP:** `MLPClassifier`, arsitektur `(128, 64)`, ReLU, Adam, early stopping.
- **Forward Chaining:** delapan aturan R1–R8 berbasis Temp, pH, dan DO.
- **Certainty Factor:** `CF = MB - MD`, Laplace smoothing `alpha = 1`, agregasi Maximum CF.
- **Weighted Decision Fusion:**

  `S(c) = w_QDA * P_QDA(c) + w_MLP * P_MLP(c) + w_FC_CF * P_CF(c)`

  Untuk sampel tanpa aturan FC aktif, bobot QDA dan MLP dinormalisasi ulang seperti di notebook.


## Cakupan dan keterbatasan dataset

WQD merupakan dataset sekunder publik dan belum terbukti berasal dari pengukuran kolam budidaya Kota Kendari atau khusus ikan lele. Label Excellent/Good/Poor adalah label yang disediakan dataset, bukan ambang baku kualitas air yang sudah divalidasi untuk spesies atau lokasi tertentu. Sejumlah nilai temperatur dan pH ekstrem tetap dipertahankan sesuai notebook. Hasil pengujian mengukur kemampuan model mereproduksi label WQD, bukan validitas lapangan di Kota Kendari.

## Pengujian kode

```powershell
pytest -q
```
