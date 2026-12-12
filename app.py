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
st.set_page_config(page_title="AQUA INTEL | Hybrid Water Quality", page_icon="💧", layout="wide", initial_sidebar_state="collapsed")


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

# ── Futuristic Aqua Interface ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--cyan:#4de3df;--muted:#8fa9bd;--line:rgba(104,205,226,.16)}
.stApp{background:radial-gradient(ellipse at 8% 0%,rgba(23,144,173,.18),transparent 32%),radial-gradient(ellipse at 92% 8%,rgba(37,105,190,.16),transparent 30%),linear-gradient(160deg,#07111f 0%,#081827 48%,#07111d 100%);color:#e8f5ff;font-family:'Manrope',sans-serif}
[data-testid="stHeader"]{background:rgba(7,17,31,.78)}
.block-container{max-width:1440px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3,h4,p,label,[data-testid="stMarkdownContainer"]{font-family:'Manrope',sans-serif}
h1{letter-spacing:-.045em;font-weight:800!important;color:#f2fbff} h2,h3{letter-spacing:-.025em;color:#e9f8ff}
p,li,label{color:#c2d5e4} [data-testid="stCaptionContainer"]{color:var(--muted)!important} hr{border-color:var(--line)!important}
.aqua-hero{position:relative;overflow:hidden;padding:30px 34px 28px;border:1px solid rgba(77,227,223,.24);border-radius:24px;background:linear-gradient(115deg,rgba(13,39,57,.96),rgba(10,27,46,.90) 58%,rgba(17,52,72,.82));box-shadow:0 18px 60px rgba(0,0,0,.22),inset 0 1px 0 rgba(255,255,255,.04);margin:0 0 22px}
.aqua-hero:after{content:"";position:absolute;width:360px;height:360px;right:-90px;top:-190px;border-radius:50%;border:1px solid rgba(77,227,223,.24);box-shadow:0 0 0 28px rgba(77,227,223,.035),0 0 0 58px rgba(77,227,223,.025),0 0 90px rgba(77,227,223,.12)}
.aqua-kicker{color:#75eee3;font:500 11px 'DM Mono',monospace;letter-spacing:.18em;text-transform:uppercase}
.aqua-title{margin:10px 0 8px;color:#f3fbff;font-size:clamp(27px,4vw,43px);line-height:1.12;font-weight:800;letter-spacing:-.05em}.aqua-title span{color:#64e7df}
.aqua-sub{color:#a9c2d4;font-size:14px;max-width:760px;line-height:1.7}.aqua-pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.aqua-pill{border:1px solid rgba(105,229,222,.22);background:rgba(49,176,177,.09);color:#b5fff0;border-radius:99px;padding:6px 11px;font:11px 'DM Mono',monospace}
.aqua-orb{position:absolute;right:9%;top:28%;width:110px;height:110px;border-radius:50%;background:radial-gradient(circle at 35% 30%,rgba(140,255,239,.7),rgba(34,176,198,.17) 28%,rgba(32,106,168,.08) 62%,transparent 70%);filter:blur(1px);opacity:.8}
div[data-testid="stAlert"]{border-radius:14px;border:1px solid var(--line);background:rgba(13,31,48,.76)}
div[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(16,43,62,.92),rgba(10,27,43,.92));border:1px solid rgba(92,196,218,.17);border-radius:16px;padding:16px 18px;box-shadow:0 10px 28px rgba(0,0,0,.13)}
[data-testid="stMetricLabel"]{color:#9bb8cb!important;font-size:12px!important}[data-testid="stMetricValue"]{color:#78eee1!important;font-weight:800}
button[data-baseweb="tab"]{color:#9bb6c9;font-weight:700;border-radius:10px 10px 0 0;padding:13px 16px}button[data-baseweb="tab"][aria-selected="true"]{color:#7af0e4!important;background:rgba(52,183,184,.09)}
div[data-baseweb="tab-highlight"]{background:#59e5dc!important;height:3px}div[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px;border-bottom:1px solid var(--line)}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div,[data-testid="stFileUploader"] section{background:rgba(10,27,43,.9)!important;border-color:rgba(107,190,212,.24)!important;border-radius:11px!important;color:#eaf8ff!important}input,textarea{color:#eaf8ff!important}div[data-testid="stNumberInput"] button{color:#72e9df!important}
.stRadio label{color:#c4d9e8!important}.stButton>button,.stDownloadButton>button{border:1px solid rgba(93,230,220,.38);border-radius:11px;color:#eafffb;background:linear-gradient(110deg,rgba(26,145,151,.92),rgba(32,103,157,.92));font-weight:800;padding:.58rem 1rem;transition:all .18s ease;box-shadow:0 7px 22px rgba(16,148,157,.15)}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:#8affef;transform:translateY(-1px);box-shadow:0 10px 28px rgba(46,207,205,.22);color:white}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid var(--line);border-radius:13px;overflow:hidden}[data-testid="stExpander"]{border:1px solid var(--line);border-radius:13px;background:rgba(12,29,45,.55)}[data-testid="stExpander"] summary{color:#d9f5ff;font-weight:700}
.aqua-section{color:#73e9df;font:500 10px 'DM Mono',monospace;letter-spacing:.16em;text-transform:uppercase;margin:8px 0 5px}.aqua-foot{color:#7695aa;font:10px 'DM Mono',monospace;text-align:center;padding:24px 0 5px;letter-spacing:.08em}
@media(max-width:700px){.block-container{padding:1rem .8rem 2rem}.aqua-hero{padding:22px 20px;border-radius:18px}.aqua-orb{right:-15px;opacity:.35}button[data-baseweb="tab"]{padding:10px 8px;font-size:12px}}

/* ── Readability patch: all Streamlit form controls ───────────────────── */
:root { color-scheme: dark; }
html, body, [class*="css"], [data-testid="stAppViewContainer"] { color:#eaf6ff !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stMarkdownContainer"] p, [data-testid="stRadio"] label,
[data-testid="stCheckbox"] label, [data-testid="stToggle"] label,
[data-testid="stSlider"] label, [data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label, [data-testid="stNumberInput"] label,
[data-testid="stTextInput"] label, [data-testid="stTextArea"] label,
[data-testid="stFileUploader"] label { color:#e1f2ff !important; opacity:1 !important; }
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] div[data-baseweb="input"] > div {
 background:#10283b !important; border:1px solid #3b718c !important; border-radius:11px !important;
}
div[data-baseweb="input"] input, div[data-baseweb="textarea"] textarea,
div[data-testid="stNumberInput"] input, input[type="text"], input[type="number"],
input[type="date"], input[type="time"] {
 color:#f4fbff !important; -webkit-text-fill-color:#f4fbff !important;
 caret-color:#66eee4 !important; background:transparent !important; opacity:1 !important;
}
div[data-baseweb="input"] input::placeholder, div[data-baseweb="textarea"] textarea::placeholder,
input::placeholder, textarea::placeholder { color:#a9c3d5 !important; -webkit-text-fill-color:#a9c3d5 !important; opacity:1 !important; }
div[data-baseweb="select"] *, div[data-baseweb="popover"] *, ul[role="listbox"] *,
li[role="option"] *, div[role="option"] * { color:#edf8ff !important; }
div[data-baseweb="select"] span { color:#f4fbff !important; }
div[data-baseweb="select"] svg { fill:#8ceee5 !important; }
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
 background:#10283b !important; border:1px solid #3b718c !important;
}
li[role="option"]:hover, div[role="option"]:hover { background:#1b4960 !important; }
span[data-baseweb="tag"] { background:#155568 !important; border:1px solid #3b9ca0 !important; }
span[data-baseweb="tag"] * { color:#f0fffe !important; }
[data-testid="stRadio"] div[role="radiogroup"] label, [data-testid="stCheckbox"] label,
[data-testid="stToggle"] label, [data-testid="stRadio"] div[role="radiogroup"] p,
[data-testid="stCheckbox"] p, [data-testid="stToggle"] p { color:#e1f2ff !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { color:#c4d8e7 !important; }
[data-testid="stFileUploader"] section { background:#10283b !important; border:1px dashed #4a91a8 !important; }
[data-testid="stFileUploader"] section *, [data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span { color:#e5f5ff !important; opacity:1 !important; }
[data-testid="stFileUploader"] button { color:#f3ffff !important; background:#155568 !important; border:1px solid #4caeb1 !important; }
[data-testid="stDataFrame"] *, [data-testid="stTable"] *,
[data-testid="stExpander"] summary { color:#e8f5ff !important; }
[data-testid="stCaptionContainer"] *, small, .stCaption { color:#b2c9d9 !important; opacity:1 !important; }
div[data-baseweb="input"] > div:focus-within, div[data-baseweb="textarea"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
 border-color:#65e9df !important; box-shadow:0 0 0 2px rgba(101,233,223,.18) !important;
}

</style>
""", unsafe_allow_html=True)
st.markdown("""
<div class="aqua-hero"><div class="aqua-orb"></div>
<div class="aqua-kicker">AQUA INTEL / WATER QUALITY ANALYTICS</div>
<div class="aqua-title">Klasifikasi Kualitas Air<br><span>Sistem Hibrida Cerdas</span></div>
<div class="aqua-sub">Platform analitik kualitas air budidaya perikanan dengan integrasi Quadratic Discriminant Analysis, Multilayer Perceptron, Forward Chaining, dan Certainty Factor dalam satu keputusan klasifikasi.</div>
<div class="aqua-pills"><span class="aqua-pill">QDA ENGINE</span><span class="aqua-pill">MLP NEURAL NETWORK</span><span class="aqua-pill">FORWARD CHAINING</span><span class="aqua-pill">CERTAINTY FACTOR</span></div></div>
""", unsafe_allow_html=True)


st.markdown('<div class="aqua-section">LIVE CLASSIFICATION WORKSPACE · KOTA KENDARI RESEARCH</div>', unsafe_allow_html=True)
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


st.markdown('<div class="aqua-section">SYSTEM MODULES / NAVIGATION</div>', unsafe_allow_html=True)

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


st.markdown("""<div class="aqua-foot">AQUA INTEL · HYBRID QDA / MLP / FC-CF · RESEARCH PROTOTYPE</div>""", unsafe_allow_html=True)
