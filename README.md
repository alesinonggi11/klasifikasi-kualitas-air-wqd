# Sistem Hibrida Klasifikasi Kualitas Air WQD

Aplikasi Streamlit ini menggunakan **satu sistem klasifikasi hibrida** yang mengikuti rancangan pada `penelitian_hibrida.ipynb`:

**Input 14 fitur → preprocessing → QDA + MLP + Forward Chaining-Certainty Factor → normalisasi skor CF → Weighted Decision Fusion → satu prediksi akhir (Excellent / Good / Poor).**

Dataset `WQD.xlsx` memiliki 4.300 baris, 14 fitur, dan target `Water Quality` dengan label 0, 1, 2. Pemetaan kelas pada notebook: `0 = Excellent`, `1 = Good`, `2 = Poor`.

## Menjalankan aplikasi di Windows / VS Code

1. Ekstrak ZIP ini.
2. Buka folder `klasifikasi-kualitas-air-wqd` di VS Code.
3. (Disarankan) Buat virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```

4. Instal dependensi:

   ```powershell
   pip install -r requirements.txt
   ```

5. Jalankan aplikasi:

   ```powershell
   streamlit run app.py
   ```

Model siap pakai berada di `hasil/model/hybrid_wqd_model.pkl`. Jika model tidak ada atau tidak kompatibel, aplikasi akan melatih ulang komponen final dari `WQD.xlsx` menggunakan parameter yang telah dipilih di notebook.

## Melatih ulang model final

```powershell
python train_hybrid.py
```

Skrip ini melatih QDA, MLP, dan tabel CF final pada data pengembangan (3.440 baris) menggunakan parameter terpilih dari notebook. Optimasi out-of-fold untuk memilih parameter dan bobot lengkap terdapat di `penelitian_hibrida.ipynb`.

## Komponen metodologi

- **QDA:** `QuadraticDiscriminantAnalysis`, `reg_param = 0.00`.
- **MLP:** `MLPClassifier`, arsitektur `(128, 64)`, ReLU, Adam, early stopping.
- **Forward Chaining:** delapan aturan R1–R8 berbasis Temp, pH, dan DO.
- **Certainty Factor:** `CF = MB - MD`, Laplace smoothing `alpha = 1`, agregasi Maximum CF.
- **Weighted Decision Fusion:**

  `S(c) = w_QDA * P_QDA(c) + w_MLP * P_MLP(c) + w_FC_CF * P_CF(c)`

  Untuk sampel tanpa aturan FC aktif, bobot QDA dan MLP dinormalisasi ulang seperti di notebook.

## Catatan metodologis yang wajib diperhatikan

Optimasi OOF di notebook memilih `T = 0.05`, `w_QDA = 0.35`, `w_MLP = 0.65`, dan **`w_FC_CF = 0.00`**. Artinya komponen FC-CF tetap dijalankan, skor CF dihitung, dan jejak aturan tersedia, tetapi kontribusi numeriknya terhadap keputusan akhir adalah nol. Secara matematis, hasil fusi yang terpilih setara dengan gabungan QDA dan MLP. Ini bukan diubah diam-diam oleh aplikasi; nilai tersebut mengikuti hasil optimasi notebook. Jika tujuan penelitian mensyaratkan ketiga komponen memberi kontribusi positif, optimasi bobot harus dirancang ulang dengan kendala `w_FC_CF > 0`, lalu hasilnya dievaluasi ulang dan dilaporkan sebagai perubahan metodologi.

## Evaluasi

Aplikasi menampilkan evaluasi **satu sistem hibrida** pada 860 data uji: Accuracy, Macro Precision, Macro Recall, Macro F1, dan confusion matrix. Aplikasi tidak lagi menampilkan tiga prediksi independen QDA, MLP, dan FC-CF.

## Cakupan dan keterbatasan dataset

WQD merupakan dataset sekunder publik dan belum terbukti berasal dari pengukuran kolam budidaya Kota Kendari atau khusus ikan lele. Label Excellent/Good/Poor adalah label yang disediakan dataset, bukan ambang baku kualitas air yang sudah divalidasi untuk spesies atau lokasi tertentu. Sejumlah nilai temperatur dan pH ekstrem tetap dipertahankan sesuai notebook. Hasil pengujian mengukur kemampuan model mereproduksi label WQD, bukan validitas lapangan di Kota Kendari.

## Pengujian kode

```powershell
pytest -q
```
