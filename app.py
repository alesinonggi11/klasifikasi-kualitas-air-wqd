"""Aplikasi Streamlit untuk satu sistem hibrida QDA + MLP + Forward Chaining-CF."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import kualitas_air as ka

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "hasil" / "model" / "hybrid_wqd_model.pkl"
TABEL = BASE / "hasil" / "tabel"
st.set_page_config(page_title="Sistem Hibrida Kualitas Air", page_icon="💧", layout="wide")


@st.cache_resource(show_spinner="Memuat sistem hibrida QDA + MLP + FC-CF...")
def load_model():
    return ka.muat_model(MODEL_PATH, BASE / ka.FILE_DATASET)


@st.cache_data(show_spinner=False)
def load_dataset():
    X, y = ka.muat_data(BASE / ka.FILE_DATASET)
    split = ka.bagi_data(X, y)
    return X.agg(["min", "max", "median"]).T, split["X_test"], split["y_test"]


model, model_source = load_model()
stats, X_test, y_test = load_dataset()

st.title("💧 Klasifikasi Kualitas Air Budidaya Perikanan")
st.caption("Satu sistem hibrida: QDA + MLP + Forward Chaining-Certainty Factor")
st.warning(
    "**Batasan data:** WQD merupakan dataset sekunder publik dan belum terbukti berasal dari "
    "pengukuran kolam budidaya Kota Kendari atau khusus ikan lele. Hasil aplikasi mereproduksi "
    "label WQD (Excellent/Good/Poor), bukan validasi kualitas air lapangan."
)

wq, wm, wf = model["bobot_fusi"]
if wf == 0:
    st.info(
        "**Catatan metodologi dari notebook:** optimasi out-of-fold memilih bobot "
        f"QDA={wq:.2f}, MLP={wm:.2f}, FC-CF={wf:.2f}. Komponen Forward Chaining-CF tetap "
        "dihitung dan jejak aturannya ditampilkan, tetapi bobot FC-CF sebesar 0,00 berarti "
        "skor CF belum memberi pengaruh numerik pada keputusan akhir. Untuk benar-benar "
        "memastikan ketiga komponen berkontribusi, bobot perlu dioptimasi ulang dengan "
        "kendala bobot FC-CF positif dan hasilnya divalidasi kembali."
    )


tab_pred, tab_massal, tab_eval, tab_about = st.tabs(
    ["🔍 Prediksi Hibrida", "📄 Prediksi Massal", "📊 Evaluasi Hibrida", "ℹ️ Metodologi"]
)


def show_result(data, actual=None):
    result = ka.prediksi_hibrida(model, data)
    kelas = int(result["prediksi"][0])
    nama = ka.NAMA_KELAS[kelas]
    scores = result["skor_fusi"][0]
    st.subheader("Hasil klasifikasi akhir sistem hibrida")
    color = {0: "normal", 1: "normal", 2: "inverse"}.get(kelas, "normal")
    st.metric("Kualitas air terklasifikasi", nama)
    st.caption("Keputusan akhir diperoleh dari Weighted Decision Fusion QDA + MLP + FC-CF.")
    score_df = pd.DataFrame({"Skor keputusan hibrida": scores}, index=ka.URUTAN_KELAS)
    st.bar_chart(score_df, height=220)
    st.caption("Skor keputusan bukan probabilitas terkalibrasi dan bukan nilai Certainty Factor.")
    if actual is not None:
        st.write("✅ Prediksi sesuai label WQD" if kelas == int(actual) else "❌ Prediksi berbeda dari label WQD")
        st.caption(f"Label aktual dataset: **{ka.NAMA_KELAS[int(actual)]}**")

    with st.expander("Lihat proses internal QDA + MLP + Forward Chaining-CF"):
        left, right = st.columns(2)
        with left:
            st.markdown("**Kontribusi QDA dan MLP**")
            st.dataframe(pd.DataFrame({
                "QDA (posterior)": result["P_QDA"][0],
                "MLP (posterior)": result["P_MLP"][0],
            }, index=ka.URUTAN_KELAS).style.format("{:.5f}"), use_container_width=True)
        with right:
            st.markdown("**Skor CF per kelas**")
            st.dataframe(pd.DataFrame({
                "CF mentah": result["skor_CF_mentah"][0],
                "CF setelah Softmax": result["P_CF"][0],
            }, index=ka.URUTAN_KELAS).style.format("{:.5f}"), use_container_width=True)
            st.caption("CF mentah adalah MB − MD; Softmax hanya normalisasi skor untuk fusi, bukan probabilitas pakar.")
        st.markdown("**Forward Chaining — aturan yang aktif**")
        active = result["aktivasi"].iloc[0]["aturan_aktif"]
        if active == "-":
            st.info("Tidak ada aturan Forward Chaining yang aktif. Fusi menggunakan QDA dan MLP dengan bobot dinormalisasi ulang.")
        else:
            for rule in active.split(", "):
                st.write(f"- **{rule}:** {ka.DESKRIPSI_ATURAN[rule]}")
        st.markdown("**Bobot Weighted Decision Fusion**")
        st.write(f"QDA = {wq:.2f} · MLP = {wm:.2f} · FC-CF = {wf:.2f} · Temperature = {model['temperature']:.2f}")
        if wf == 0:
            st.warning("Bobot FC-CF = 0,00 sesuai hasil optimasi notebook; FC-CF belum memengaruhi skor keputusan akhir.")


with tab_pred:
    mode = st.radio("Sumber data", ["Input parameter manual", "Pilih sampel dari data uji"], horizontal=True)
    if mode == "Input parameter manual":
        st.write("Masukkan 14 parameter. Nilai awal diisi menggunakan median dataset WQD.")
        values = {}
        cols = st.columns(3)
        for i, feature in enumerate(ka.FITUR):
            low = float(stats.loc[feature, "min"])
            high = float(stats.loc[feature, "max"])
            median = float(stats.loc[feature, "median"])
            with cols[i % 3]:
                values[feature] = st.number_input(feature, min_value=low, max_value=high,
                    value=median, step=max((high-low)/500, 0.0001), format="%.5f", key=f"hy_{feature}")
        data = pd.DataFrame([values], columns=ka.FITUR)
        actual = None
    else:
        idx = st.number_input("Nomor sampel data uji", min_value=0, max_value=len(X_test)-1, value=0, step=1)
        data = X_test.iloc[[int(idx)]]
        actual = int(y_test.iloc[int(idx)])
        st.caption(f"Indeks dataset: {data.index[0]} | Label WQD aktual: {ka.NAMA_KELAS[actual]}")
        st.dataframe(data.T.rename(columns={data.index[0]: "Nilai"}), use_container_width=True)

    warnings_data = []
    if data["Temp"].iloc[0] > 40 or data["Temp"].iloc[0] < 5:
        warnings_data.append("Temperatur di luar rentang pemeriksaan 5–40 °C.")
    if data["pH`"].iloc[0] < 0 or data["pH`"].iloc[0] > 14:
        warnings_data.append("pH di luar skala 0–14.")
    if warnings_data:
        st.warning(" ".join(warnings_data) + " Nilai ekstrem seperti ini juga terdapat pada dataset WQD dan tidak dihapus dalam penelitian.")
    st.divider()
    show_result(data, actual)


with tab_massal:
    st.write("Unggah CSV atau Excel yang memiliki 14 kolom fitur dengan nama kolom persis seperti dataset WQD.")
    template = pd.DataFrame([stats["median"].to_dict()], columns=ka.FITUR)
    st.download_button("⬇️ Unduh templat CSV", template.to_csv(index=False).encode("utf-8"),
        file_name="template_input_kualitas_air.csv", mime="text/csv")
    upload = st.file_uploader("Pilih file CSV/XLSX", type=["csv", "xlsx"])
    if upload is not None:
        try:
            data = pd.read_csv(upload) if upload.name.lower().endswith(".csv") else pd.read_excel(upload)
            missing = [f for f in ka.FITUR if f not in data.columns]
            if missing:
                st.error("Kolom fitur tidak ditemukan: " + ", ".join(missing))
            else:
                numeric = data[ka.FITUR].apply(pd.to_numeric, errors="coerce")
                if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
                    st.error("Semua 14 fitur harus berisi angka yang valid dan tidak kosong.")
                else:
                    data = numeric.reset_index(drop=True)
                    result = ka.prediksi_hibrida(model, data)
                    out = data.copy()
                    out["Hasil_Klasifikasi_Hibrida"] = result["nama_prediksi"]
                    out["Skor_Excellent"] = result["skor_fusi"][:, 0]
                    out["Skor_Good"] = result["skor_fusi"][:, 1]
                    out["Skor_Poor"] = result["skor_fusi"][:, 2]
                    out["Aturan_Forward_Chaining_Aktif"] = result["aktivasi"]["aturan_aktif"].values
                    st.success(f"Berhasil mengklasifikasikan {len(out)} baris menggunakan satu sistem hibrida.")
                    st.dataframe(out, use_container_width=True)
                    st.download_button("⬇️ Unduh hasil klasifikasi hibrida", out.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_klasifikasi_hibrida.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"File tidak dapat diproses: {exc}")


with tab_eval:
    st.subheader("Evaluasi satu sistem hibrida")
    metrics_file = TABEL / "evaluasi_sistem_hibrida.csv"
    cm_file = TABEL / "confusion_matrix_hibrida.csv"
    if metrics_file.exists():
        metrics = pd.read_csv(metrics_file).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['Accuracy']*100:.2f}%")
        c2.metric("Macro Precision", f"{metrics['Macro Precision']*100:.2f}%")
        c3.metric("Macro Recall", f"{metrics['Macro Recall']*100:.2f}%")
        c4.metric("Macro F1", f"{metrics['Macro F1']*100:.2f}%")
        st.dataframe(pd.read_csv(metrics_file), use_container_width=True)
    else:
        st.info("Metrik evaluasi belum dibuat. Jalankan python train_hybrid.py terlebih dahulu.")
    if cm_file.exists():
        st.markdown("**Confusion Matrix — Sistem Hibrida**")
        cm = pd.read_csv(cm_file, index_col=0)
        fig, ax = plt.subplots(figsize=(6, 4))
        image = ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(3), labels=ka.URUTAN_KELAS, rotation=15)
        ax.set_yticks(range(3), labels=ka.URUTAN_KELAS)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title("Confusion Matrix Sistem Hibrida")
        for (i, j), value in np.ndenumerate(cm.values):
            ax.text(j, i, str(value), ha="center", va="center")
        fig.colorbar(image, ax=ax)
        st.pyplot(fig)
    cf = model["cf_tabel"].copy()
    cf.columns = ["CF Excellent", "CF Good", "CF Poor"]
    cf.insert(0, "Kondisi aturan", [ka.DESKRIPSI_ATURAN[r] for r in cf.index])
    with st.expander("Tabel Certainty Factor yang digunakan sistem"):
        st.dataframe(cf.style.format({c: "{:.5f}" for c in cf.columns if c != "Kondisi aturan"}), use_container_width=True)
    st.caption("Evaluasi dihitung pada 860 data uji yang dipisahkan sebelum pelatihan komponen final.")


with tab_about:
    st.subheader("Arsitektur sistem hibrida")
    st.markdown("""
    1. **Preprocessing:** imputasi median dan StandardScaler di dalam pipeline; parameter dipelajari dari data pengembangan.
    2. **QDA:** Quadratic Discriminant Analysis, `reg_param = 0.00`, menggunakan 14 fitur.
    3. **MLP:** Multilayer Perceptron, arsitektur `(128, 64)`, ReLU, Adam, early stopping.
    4. **Forward Chaining:** delapan aturan berbasis temperatur, pH, dan Dissolved Oxygen.
    5. **Certainty Factor:** `CF = MB − MD`, Laplace smoothing `alpha = 1`, agregasi Maximum CF.
    6. **Weighted Decision Fusion:** menggabungkan skor QDA, MLP, dan skor CF yang dinormalisasi Softmax.
    7. **Keputusan akhir:** kelas dengan skor fusi terbesar.
    """)
    st.write("**Bobot fusi terpilih:**", {"QDA": wq, "MLP": wm, "FC-CF": wf}, "| Temperature:", model["temperature"])
    st.caption(model_source)
    st.subheader("Keterbatasan penelitian")
    st.markdown("""
    - Dataset WQD adalah dataset sekunder; belum terbukti berasal dari kolam budidaya Kota Kendari atau khusus ikan lele.
    - Label Excellent, Good, dan Poor mengikuti label dataset WQD, bukan standar ambang kualitas air yang divalidasi untuk spesies tertentu.
    - Dataset memiliki sejumlah nilai ekstrem pada temperatur dan pH; notebook memeriksanya tetapi tidak menghapusnya.
    - Aturan FC hanya menggunakan temperatur, pH, dan DO. CF dihitung dari asosiasi empiris aturan dengan label WQD, bukan pendapat pakar.
    - Hasil evaluasi bukan pengganti validasi lapangan.
    """)
    for filename, title in [("RINGKASAN_HASIL_DAN_KETERBATASAN.md", "Dokumentasi hasil dan keterbatasan"),
                            ("AI_USAGE_STATEMENT.md", "Pernyataan penggunaan AI")]:
        path = BASE / "dokumentasi" / filename if filename.startswith("RINGKASAN") else BASE / filename
        if path.exists():
            with st.expander(title):
                st.markdown(path.read_text(encoding="utf-8"))
