import streamlit as st
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# APLIKASI NAIVE BAYES KATEGORIKAL - PREDIKSI INVESTASI
# Model Naive Bayes dihitung manual dengan frekuensi langsung (ALPHA = 0, tanpa Laplace smoothing).
# scikit-learn hanya digunakan untuk metrik evaluasi.
# ============================================================

st.set_page_config(
    page_title="Naive Bayes | Prediksi Investasi",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -------------------- DESAIN --------------------
st.markdown(
    """
<style>
    .stApp { background: #F5F7FB; }
    [data-testid="stSidebar"] { background: #172554; }
    [data-testid="stSidebar"] * { color: #F8FAFC !important; }
    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(115deg, #172554 0%, #1D4ED8 100%);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 { color: white; margin: 0; font-size: 1.8rem; }
    .hero p { color: #DBEAFE; margin: .4rem 0 0 0; }
    div[data-testid="stMetric"] {
        background: white; padding: 14px 16px; border-radius: 12px;
        border: 1px solid #E2E8F0;
    }
    .section-note {
        color: #64748B; font-size: .9rem; margin-top: -.45rem;
    }
    .result-yes {
        background: #DCFCE7; color: #166534; padding: 14px;
        border-radius: 12px; font-weight: 700; font-size: 1.15rem;
    }
    .result-no {
        background: #FFEDD5; color: #9A3412; padding: 14px;
        border-radius: 12px; font-weight: 700; font-size: 1.15rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# -------------------- DATA TRAINING DOSEN --------------------
training_rows = [
    ["Muda", "Lajang", "Sedang", "Ya", "Tidak"],
    ["Muda", "Lajang", "Rendah", "Ya", "Tidak"],
    ["Muda", "Lajang", "Rendah", "Tidak", "Ya"],
    ["Muda", "Menikah", "Sedang", "Ya", "Ya"],
    ["Muda", "Menikah", "Rendah", "Ya", "Tidak"],
    ["Paruh Baya", "Lajang", "Tinggi", "Ya", "Tidak"],
    ["Paruh Baya", "Lajang", "Sedang", "Ya", "Tidak"],
    ["Paruh Baya", "Lajang", "Rendah", "Tidak", "Ya"],
    ["Paruh Baya", "Menikah", "Tinggi", "Ya", "Ya"],
    ["Paruh Baya", "Menikah", "Sedang", "Ya", "Ya"],
    ["Paruh Baya", "Menikah", "Sedang", "Tidak", "Ya"],
    ["Paruh Baya", "Menikah", "Rendah", "Ya", "Ya"],
    ["Tua", "Lajang", "Tinggi", "Ya", "Tidak"],
    ["Tua", "Lajang", "Tinggi", "Tidak", "Ya"],
    ["Tua", "Lajang", "Rendah", "Tidak", "Tidak"],
    ["Tua", "Menikah", "Tinggi", "Ya", "Ya"],
    ["Tua", "Menikah", "Sedang", "Ya", "Tidak"],
    ["Tua", "Menikah", "Sedang", "Tidak", "Ya"],
    ["Tua", "Menikah", "Rendah", "Ya", "Tidak"],
]

# -------------------- DATA TESTING DOSEN --------------------
# Label ??? tetap kosong sebagai target prediksi.
testing_rows = [
    ["Muda", "Lajang", "Tinggi", "Ya", "???"],
    ["Muda", "Lajang", "Tinggi", "Tidak", "???"],
    ["Muda", "Lajang", "Sedang", "Ya", "Tidak"],
    ["Muda", "Lajang", "Sedang", "Tidak", "???"],
    ["Muda", "Lajang", "Rendah", "Ya", "Tidak"],
    ["Muda", "Lajang", "Rendah", "Tidak", "Ya"],
    ["Muda", "Menikah", "Tinggi", "Ya", "???"],
    ["Muda", "Menikah", "Tinggi", "Tidak", "???"],
    ["Muda", "Menikah", "Sedang", "Ya", "Ya"],
    ["Muda", "Menikah", "Sedang", "Tidak", "???"],
    ["Muda", "Menikah", "Rendah", "Ya", "Tidak"],
    ["Muda", "Menikah", "Rendah", "Tidak", "???"],
    ["Paruh Baya", "Lajang", "Tinggi", "Ya", "Tidak"],
    ["Paruh Baya", "Lajang", "Tinggi", "Tidak", "Ya"],
    ["Paruh Baya", "Lajang", "Sedang", "Ya", "Tidak"],
    ["Paruh Baya", "Lajang", "Sedang", "Tidak", "???"],
    ["Paruh Baya", "Lajang", "Rendah", "Ya", "???"],
    ["Paruh Baya", "Lajang", "Rendah", "Tidak", "Ya"],
    ["Paruh Baya", "Menikah", "Tinggi", "Ya", "Ya"],
    ["Paruh Baya", "Menikah", "Tinggi", "Tidak", "???"],
    ["Paruh Baya", "Menikah", "Sedang", "Ya", "Ya"],
    ["Paruh Baya", "Menikah", "Sedang", "Tidak", "Ya"],
    ["Paruh Baya", "Menikah", "Rendah", "Ya", "Ya"],
    ["Paruh Baya", "Menikah", "Rendah", "Tidak", "???"],
    ["Tua", "Lajang", "Tinggi", "Ya", "Tidak"],
    ["Tua", "Lajang", "Tinggi", "Tidak", "Ya"],
    ["Tua", "Lajang", "Sedang", "Ya", "???"],
    ["Tua", "Lajang", "Sedang", "Tidak", "???"],
    ["Tua", "Lajang", "Rendah", "Ya", "???"],
    ["Tua", "Lajang", "Rendah", "Tidak", "Tidak"],
    ["Tua", "Menikah", "Tinggi", "Ya", "Ya"],
    ["Tua", "Menikah", "Tinggi", "Tidak", "???"],
    ["Tua", "Menikah", "Sedang", "Ya", "Tidak"],
    ["Tua", "Menikah", "Sedang", "Tidak", "Ya"],
    ["Tua", "Menikah", "Rendah", "Ya", "Tidak"],
    ["Tua", "Menikah", "Rendah", "Tidak", "???"],
]

FEATURES = ["Umur", "Status", "Penghasilan", "Hutang Konsumtif"]
TARGET = "Investasi"
CLASSES = ["Ya", "Tidak"]
CATEGORIES = {
    "Umur": ["Muda", "Paruh Baya", "Tua"],
    "Status": ["Lajang", "Menikah"],
    "Penghasilan": ["Tinggi", "Sedang", "Rendah"],
    "Hutang Konsumtif": ["Ya", "Tidak"],
}
ALPHA = 0

train_df = pd.DataFrame(training_rows, columns=FEATURES + [TARGET])
test_df = pd.DataFrame(testing_rows, columns=FEATURES + [TARGET])


# -------------------- NAIVE BAYES DARI NOL --------------------
class CategoricalNaiveBayes:
    def _init_(self, alpha=0):
        self.alpha = alpha
        self.class_counts = {}
        self.priors = {}
        self.likelihoods = {}

    def fit(self, data):
        self.class_counts = data[TARGET].value_counts().to_dict()
        total = len(data)
        self.priors = {
            cls: (self.class_counts.get(cls, 0) / total) if total else 0
            for cls in CLASSES
        }

        self.likelihoods = {}
        for feature in FEATURES:
            self.likelihoods[feature] = {}
            number_of_categories = len(CATEGORIES[feature])

            for value in CATEGORIES[feature]:
                self.likelihoods[feature][value] = {}
                for cls in CLASSES:
                    frequency = len(
                        data[(data[feature] == value) & (data[TARGET] == cls)]
                    )
                    class_count = self.class_counts.get(cls, 0)
                    denominator = class_count + self.alpha * number_of_categories
                    # Ketika alpha = 0: likelihood = frequency / class_count
                    self.likelihoods[feature][value][cls] = (
                        (frequency + self.alpha) / denominator if denominator else 0
                    )

        return self

    def predict_one(self, row):
        scores = {}
        for cls in CLASSES:
            score = self.priors[cls]
            for feature in FEATURES:
                score *= self.likelihoods[feature][row[feature]][cls]
            scores[cls] = score

        total_score = sum(scores.values())
        probabilities = {
            cls: scores[cls] / total_score if total_score else 0
            for cls in CLASSES
        }
        prediction = max(probabilities, key=probabilities.get)
        return prediction, probabilities, scores

    def predict_dataframe(self, data):
        predictions = []
        prob_ya = []
        prob_tidak = []
        for _, row in data.iterrows():
            pred, probs, _ = self.predict_one(row)
            predictions.append(pred)
            prob_ya.append(probs["Ya"])
            prob_tidak.append(probs["Tidak"])
        return predictions, prob_ya, prob_tidak


model = CategoricalNaiveBayes(alpha=ALPHA).fit(train_df)

# -------------------- SIDEBAR NAVIGATION --------------------
st.sidebar.markdown("## 📊 Data Mining")
st.sidebar.caption("Prototype klasifikasi Naive Bayes")
page = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Prediksi Investasi",
        "Data Testing",
        "Evaluasi Model",
        "Teori & Rumus",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Metode: Naive Bayes Kategorikal")
st.sidebar.caption("Smoothing: Tanpa Laplace (α = 0)")
st.sidebar.caption("Dataset: Studi kasus dosen")

# -------------------- HEADER --------------------
st.markdown(
    """
<div class="hero">
  <h1>Naive Bayes — Prediksi Investasi</h1>
  <p>Sistem klasifikasi keputusan investasi berdasarkan karakteristik calon investor.</p>
</div>
""",
    unsafe_allow_html=True,
)

# -------------------- DASHBOARD --------------------
if page == "Dashboard":
    st.subheader("Dashboard")
    st.markdown(
        '<p class="section-note">Ringkasan dataset dan model klasifikasi.</p>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data Training", len(train_df))
    c2.metric("Data Testing", len(test_df))
    c3.metric("Kelas Investasi Ya", int((train_df[TARGET] == "Ya").sum()))
    c4.metric("Kelas Investasi Tidak", int((train_df[TARGET] == "Tidak").sum()))

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Distribusi kelas training")
        dist = (
            train_df[TARGET]
            .value_counts()
            .reindex(CLASSES)
            .rename_axis("Kelas")
            .reset_index(name="Jumlah")
        )
        st.bar_chart(dist.set_index("Kelas"))
        st.dataframe(dist, use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Informasi model")
        st.write("*Algoritma:* Naive Bayes Kategorikal")
        st.write("*Atribut prediktor:* 4")
        st.write("*Target:* Investasi (Ya/Tidak)")
        st.write("*Jumlah kategori:* 3, 2, 3, dan 2")
        st.write("*Smoothing:* Tidak digunakan (α = 0, frekuensi langsung)")
        st.info(
            "Data training digunakan untuk membangun model. Data testing tidak ikut menghitung probabilitas model."
        )

    st.markdown("#### Preview data pelatihan")
    st.dataframe(train_df, use_container_width=True, hide_index=True)

# -------------------- PREDIKSI INTERAKTIF --------------------
elif page == "Prediksi Investasi":
    st.subheader("Prediksi Investasi")
    st.markdown(
        '<p class="section-note">Pilih karakteristik calon investor, lalu jalankan klasifikasi.</p>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            umur = st.selectbox("Umur", CATEGORIES["Umur"])
            status = st.selectbox("Status", CATEGORIES["Status"])
        with col2:
            penghasilan = st.selectbox("Penghasilan", CATEGORIES["Penghasilan"])
            hutang = st.selectbox("Hutang Konsumtif", CATEGORIES["Hutang Konsumtif"])
        submitted = st.form_submit_button(
            "🔍 Prediksi Investasi", use_container_width=True
        )

    if submitted:
        input_row = {
            "Umur": umur,
            "Status": status,
            "Penghasilan": penghasilan,
            "Hutang Konsumtif": hutang,
        }
        prediction, probabilities, scores = model.predict_one(input_row)

        st.markdown("### Hasil klasifikasi")
        if prediction == "Ya":
            st.markdown(
                '<div class="result-yes">Prediksi: YA — calon investor diperkirakan melakukan investasi.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-no">Prediksi: TIDAK — calon investor diperkirakan tidak melakukan investasi.</div>',
                unsafe_allow_html=True,
            )

        p1, p2 = st.columns(2)
        p1.metric("Probabilitas Investasi Ya", f"{probabilities['Ya']*100:.2f}%")
        p2.metric("Probabilitas Investasi Tidak", f"{probabilities['Tidak']*100:.2f}%")

        with st.expander("Lihat rincian perhitungan"):
            st.write("*Prior:*")
            st.json(model.priors)
            likelihood_rows = []
            for feature in FEATURES:
                value = input_row[feature]
                likelihood_rows.append(
                    {
                        "Atribut": feature,
                        "Nilai input": value,
                        "P(nilai | Ya)": model.likelihoods[feature][value]["Ya"],
                        "P(nilai | Tidak)": model.likelihoods[feature][value]["Tidak"],
                    }
                )
            st.dataframe(
                pd.DataFrame(likelihood_rows), use_container_width=True, hide_index=True
            )
            st.write("*Skor sebelum normalisasi posterior:*")
            st.json(scores)
            st.caption(
                "Posterior diperoleh dengan membagi skor masing-masing kelas dengan jumlah kedua skor."
            )

# -------------------- DATA TESTING --------------------
elif page == "Data Testing":
    st.subheader("Hasil klasifikasi data testing")
    st.markdown(
        '<p class="section-note">Semua 36 baris diprediksi menggunakan model yang dibangun dari 19 data training.</p>',
        unsafe_allow_html=True,
    )

    predictions, p_yes, p_no = model.predict_dataframe(test_df[FEATURES])
    output = test_df.copy()
    output.insert(0, "No", range(1, len(output) + 1))
    output["Prediksi Naive Bayes"] = predictions
    output["Probabilitas Ya"] = p_yes
    output["Probabilitas Tidak"] = p_no
    output["Status Data"] = output[TARGET].apply(
        lambda x: (
            "Label belum diketahui" if x == "???" else "Label tersedia untuk evaluasi"
        )
    )
    output["Kecocokan"] = output.apply(
        lambda r: (
            "Belum dapat dibandingkan"
            if r[TARGET] == "???"
            else ("Sesuai" if r[TARGET] == r["Prediksi Naive Bayes"] else "Tidak sesuai")
        ),
        axis=1,
    )

    st.metric("Label ??? yang diprediksi", int((output[TARGET] == "???").sum()))
    st.dataframe(output, use_container_width=True, hide_index=True)
    csv = output.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Unduh hasil prediksi (CSV)",
        data=csv,
        file_name="hasil_prediksi_naive_bayes.csv",
        mime="text/csv",
    )
    st.warning(
        "Prediksi untuk label ??? adalah hasil model, bukan label aktual yang telah diverifikasi."
    )

# -------------------- EVALUASI --------------------
elif page == "Evaluasi Model":
    st.subheader("Evaluasi Model")
    st.markdown(
        '<p class="section-note">Evaluasi hanya menggunakan baris testing yang memiliki label aktual Ya/Tidak. '
        "Baris ??? tidak dimasukkan ke Confusion Matrix.</p>",
        unsafe_allow_html=True,
    )

    predictions, p_yes, p_no = model.predict_dataframe(test_df[FEATURES])
    evaluation = test_df.copy()
    evaluation["Prediksi"] = predictions
    known = evaluation[evaluation[TARGET].isin(CLASSES)].copy()

    y_true = known[TARGET].tolist()
    y_pred = known["Prediksi"].tolist()
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )
    f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)

    st.caption(
        f"Data berlabel yang dievaluasi: {len(known)} dari {len(test_df)} baris testing."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy*100:.2f}%")
    m2.metric("Macro Precision", f"{precision*100:.2f}%")
    m3.metric("Macro Recall", f"{recall*100:.2f}%")
    m4.metric("Macro F1-score", f"{f1*100:.2f}%")

    st.markdown("#### Confusion Matrix")
    cm_df = pd.DataFrame(
        cm,
        index=["Aktual: Ya", "Aktual: Tidak"],
        columns=["Prediksi: Ya", "Prediksi: Tidak"],
    )
    st.dataframe(cm_df, use_container_width=True)

    tn = int(cm[1, 1])
    fp = int(cm[1, 0])
    fn = int(cm[0, 1])
    tp = int(cm[0, 0])
    st.caption(
        f"TP (Ya diprediksi Ya): {tp}  |  FN (Ya diprediksi Tidak): {fn}  |  FP (Tidak diprediksi Ya): {fp}  |  TN (Tidak diprediksi Tidak): {tn}"
    )

    st.markdown("#### Rincian baris yang dievaluasi")
    st.dataframe(
        known[FEATURES + [TARGET, "Prediksi"]], use_container_width=True, hide_index=True
    )
    st.info(
        "Catatan akademik: metrik ini adalah evaluasi pada subset data testing yang labelnya tersedia di lembar dosen. Karena ukuran data kecil, hasilnya belum dapat dianggap sebagai bukti performa generalisasi yang kuat."
    )

# -------------------- TEORI --------------------
elif page == "Teori & Rumus":
    st.subheader("Dasar teori Naive Bayes")
    st.write(
        "Naive Bayes merupakan algoritma klasifikasi probabilistik yang menggunakan Teorema Bayes dengan asumsi setiap atribut saling independen bersyarat terhadap kelas."
    )
    st.latex(r"P(C\mid X) \propto P(C)\prod_{i=1}^{n}P(X_i\mid C)")
    st.markdown("*Prior*")
    st.latex(r"P(C)=\frac{N_C}{N}")
    st.markdown("*Likelihood (frekuensi langsung tanpa Laplace smoothing, α = 0)*")
    st.latex(r"P(X_i=v\mid C)=\frac{N_{v,C}}{N_C}")
    st.markdown("*Keputusan klasifikasi*")
    st.write(
        "Bandingkan posterior kelas Ya dan Tidak. Kelas dengan nilai posterior terbesar menjadi hasil prediksi."
    )
    st.markdown("*Keterangan variabel*")
    st.write("- C: kelas Investasi (Ya atau Tidak)")
    st.write("- Xᵢ: atribut input (Umur, Status, Penghasilan, Hutang Konsumtif)")
    st.write("- Nᶜ: jumlah data training pada kelas C")
    st.write("- Nᵥ,ᶜ: frekuensi nilai atribut v pada kelas C")
    st.write("- α: konstanta smoothing, pada prototype ini α = 0 (tanpa Laplace smoothing)")
    st.info(
        "Perhitungan menggunakan frekuensi biasa (frequency / class_count) sesuai contoh kategorikal pada materi dosen."
    )

st.sidebar.divider()
st.sidebar.caption("Dibuat untuk tugas implementasi Data Mining")