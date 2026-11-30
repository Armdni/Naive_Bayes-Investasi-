
import streamlit as st
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Naive Bayes - Prediksi Investasi",
    page_icon="📊",
    layout="wide"
)

ALPHA = 0  # Tanpa Laplace Smoothing

FEATURES = [
    "Umur",
    "Status",
    "Penghasilan",
    "Hutang Konsumtif"
]

TARGET = "Investasi"
CLASSES = ["Ya", "Tidak"]

CATEGORIES = {
    "Umur": ["Muda", "Paruh Baya", "Tua"],
    "Status": ["Lajang", "Menikah"],
    "Penghasilan": ["Tinggi", "Sedang", "Rendah"],
    "Hutang Konsumtif": ["Ya", "Tidak"]
}

# =====================================================
# DATA TRAINING (19 DATA DARI DOSEN)
# =====================================================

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
    ["Tua", "Menikah", "Rendah", "Ya", "Tidak"]
]

train_df = pd.DataFrame(
    training_rows,
    columns=FEATURES + [TARGET]
)

# =====================================================
# DATA TESTING (36 DATA DARI DOSEN)
# ??? = TARGET BELUM DIKETAHUI
# =====================================================

testing_rows = [
    ["Paruh Baya", "Menikah", "Rendah", "Tidak", "???"],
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
    ["Tua", "Menikah", "Rendah", "Tidak", "???"]
]

test_df = pd.DataFrame(
    testing_rows,
    columns=FEATURES + [TARGET]
)

# =====================================================
# ALGORITMA NAIVE BAYES KATEGORIKAL
# =====================================================

class NaiveBayesCategorical:

    def fit(self, data):

        self.data = data
        total = len(data)

        # Menghitung jumlah data setiap kelas
        self.class_counts = {
            cls: int((data[TARGET] == cls).sum())
            for cls in CLASSES
        }

        # Menghitung prior probability
        self.priors = {
            cls: self.class_counts[cls] / total
            for cls in CLASSES
        }

        # Menghitung likelihood
        self.likelihoods = {}

        for feature in FEATURES:

            self.likelihoods[feature] = {}

            for value in CATEGORIES[feature]:

                self.likelihoods[feature][value] = {}

                k = len(CATEGORIES[feature])

                for cls in CLASSES:

                    numerator = len(
                        data[
                            (data[feature] == value) &
                            (data[TARGET] == cls)
                        ]
                    )

                    denominator = self.class_counts[cls]

                    # Alpha = 0: tanpa Laplace Smoothing
                    probability = (
                        (numerator + ALPHA) /
                        (denominator + ALPHA * k)
                    )

                    self.likelihoods[feature][value][cls] = probability

        return self

    def predict_one(self, row):

        scores = {}

        for cls in CLASSES:

            score = self.priors[cls]

            for feature in FEATURES:

                value = row[feature]

                likelihood = self.likelihoods[feature][value][cls]

                score *= likelihood

            scores[cls] = score

        total_score = sum(scores.values())

        # Menangani kondisi kedua skor bernilai nol
        if total_score == 0:

            return (
                "Tidak dapat ditentukan",
                {"Ya": 0.0, "Tidak": 0.0},
                scores
            )

        # Menghitung posterior probability
        posterior = {
            cls: scores[cls] / total_score
            for cls in CLASSES
        }

        prediction = max(posterior, key=posterior.get)

        return prediction, posterior, scores


model = NaiveBayesCategorical().fit(train_df)

# =====================================================
# DESAIN APLIKASI
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #F4F6FA;
}

[data-testid="stSidebar"] {
    background-color: #172554;
}

[data-testid="stSidebar"] * {
    color: white;
}

.hero {
    background: linear-gradient(120deg, #172554, #2563EB);
    padding: 25px;
    border-radius: 15px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    margin-bottom: 5px;
}

.hero p {
    color: #DBEAFE;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>📊 Naive Bayes — Prediksi Investasi</h1>
    <p>
    Sistem klasifikasi keputusan investasi menggunakan
    algoritma Naive Bayes kategorikal.
    </p>
</div>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("📊 DATA MINING")
st.sidebar.caption("Prototype Naive Bayes")

menu = st.sidebar.radio(
    "Navigasi",
    [
        "Dashboard",
        "Perhitungan Naive Bayes",
        "Prediksi Investasi",
        "Data Testing",
        "Evaluasi Model",
        "Teori dan Rumus"
    ]
)

st.sidebar.divider()
st.sidebar.write("Algoritma: Naive Bayes")
st.sidebar.write("Jenis: Kategorikal")
st.sidebar.write("Alpha:", ALPHA)

# =====================================================
# 1. DASHBOARD
# =====================================================

if menu == "Dashboard":

    st.subheader("Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Data Training", len(train_df))
    c2.metric("Data Testing", len(test_df))
    c3.metric(
        "Investasi Ya",
        model.class_counts["Ya"]
    )
    c4.metric(
        "Investasi Tidak",
        model.class_counts["Tidak"]
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### Distribusi Kelas")

        distribution = (
            train_df[TARGET]
            .value_counts()
            .reindex(CLASSES)
        )

        st.bar_chart(distribution)

    with right:

        st.markdown("### Informasi Model")

        st.write("**Algoritma:** Naive Bayes")
        st.write("**Jenis:** Kategorikal")
        st.write("**Atribut:** 4")
        st.write("**Target:** Investasi")
        st.write("**Laplace Smoothing:** Tidak digunakan")

    st.markdown("### Dataset Training")

    st.dataframe(
        train_df,
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# 2. PERHITUNGAN NAIVE BAYES
# =====================================================

elif menu == "Perhitungan Naive Bayes":

    st.subheader("Perhitungan Prior dan Likelihood")

    st.markdown("### A. Prior Probability")

    prior_rows = []

    for cls in CLASSES:

        prior_rows.append({
            "Kelas": cls,
            "Jumlah Data": model.class_counts[cls],
            "Total Data": len(train_df),
            "Prior": model.priors[cls]
        })

    st.dataframe(
        pd.DataFrame(prior_rows),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### B. Likelihood")

    selected_feature = st.selectbox(
        "Pilih atribut",
        FEATURES
    )

    likelihood_rows = []

    for value in CATEGORIES[selected_feature]:

        for cls in CLASSES:

            frequency = len(
                train_df[
                    (train_df[selected_feature] == value) &
                    (train_df[TARGET] == cls)
                ]
            )

            likelihood_rows.append({
                "Nilai Atribut": value,
                "Kelas": cls,
                "Frekuensi": frequency,
                "Jumlah Kelas": model.class_counts[cls],
                "Likelihood": model.likelihoods[
                    selected_feature
                ][value][cls]
            })

    st.dataframe(
        pd.DataFrame(likelihood_rows),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Likelihood dihitung menggunakan frekuensi nilai atribut "
        "dibagi jumlah data pada kelas terkait."
    )

# =====================================================
# 3. PREDIKSI INVESTASI
# =====================================================

elif menu == "Prediksi Investasi":

    st.subheader("Prediksi Data Calon Investor")

    st.write(
        "Masukkan karakteristik calon investor "
        "untuk mengetahui hasil klasifikasinya."
    )

    with st.form("form_prediksi"):

        col1, col2 = st.columns(2)

        with col1:

            umur = st.selectbox(
                "Umur",
                CATEGORIES["Umur"]
            )

            status = st.selectbox(
                "Status",
                CATEGORIES["Status"]
            )

        with col2:

            penghasilan = st.selectbox(
                "Penghasilan",
                CATEGORIES["Penghasilan"]
            )

            hutang = st.selectbox(
                "Hutang Konsumtif",
                CATEGORIES["Hutang Konsumtif"]
            )

        submit = st.form_submit_button(
            "🔍 Proses Prediksi",
            use_container_width=True
        )

    if submit:

        input_data = {
            "Umur": umur,
            "Status": status,
            "Penghasilan": penghasilan,
            "Hutang Konsumtif": hutang
        }

        result, posterior, scores = model.predict_one(
            input_data
        )

        st.markdown("### Hasil Klasifikasi")

        if result == "Ya":

            st.success(
                "Hasil Prediksi: YA — diperkirakan melakukan investasi."
            )

        elif result == "Tidak":

            st.warning(
                "Hasil Prediksi: TIDAK — diperkirakan tidak melakukan investasi."
            )

        else:

            st.error(
                "Klasifikasi tidak dapat ditentukan karena kedua skor bernilai nol."
            )

        col1, col2 = st.columns(2)

        col1.metric(
            "Probabilitas Investasi Ya",
            f"{posterior['Ya'] * 100:.2f}%"
        )

        col2.metric(
            "Probabilitas Investasi Tidak",
            f"{posterior['Tidak'] * 100:.2f}%"
        )

        with st.expander("Lihat Detail Perhitungan"):

            st.write("**Data Input:**")
            st.json(input_data)

            st.write("**Skor Sebelum Normalisasi:**")
            st.json(scores)

            detail = []

            for feature in FEATURES:

                value = input_data[feature]

                detail.append({
                    "Atribut": feature,
                    "Nilai": value,
                    "Likelihood Ya": model.likelihoods[
                        feature
                    ][value]["Ya"],
                    "Likelihood Tidak": model.likelihoods[
                        feature
                    ][value]["Tidak"]
                })

            st.dataframe(
                pd.DataFrame(detail),
                use_container_width=True,
                hide_index=True
            )

# =====================================================
# 4. DATA TESTING
# =====================================================

elif menu == "Data Testing":

    st.subheader("Hasil Prediksi Data Testing")

    predictions = []
    posterior_yes = []
    posterior_no = []

    for _, row in test_df.iterrows():

        result, posterior, scores = model.predict_one(row)

        predictions.append(result)
        posterior_yes.append(posterior["Ya"])
        posterior_no.append(posterior["Tidak"])

    result_df = test_df.copy()

    result_df.insert(
        0,
        "No",
        range(1, len(result_df) + 1)
    )

    result_df["Hasil Prediksi"] = predictions
    result_df["Posterior Ya"] = posterior_yes
    result_df["Posterior Tidak"] = posterior_no

    result_df["Keterangan"] = result_df[TARGET].apply(
        lambda x: (
            "Belum diketahui"
            if x == "???"
            else "Label tersedia"
        )
    )

    st.metric(
        "Jumlah Data Testing",
        len(result_df)
    )

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "Data dengan target ??? merupakan data yang belum diketahui "
        "dan harus diprediksi. Data tersebut tidak digunakan sebagai "
        "label aktual dalam evaluasi."
    )

    st.download_button(
        "⬇️ Unduh Hasil Prediksi CSV",
        data=result_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="hasil_prediksi_investasi.csv",
        mime="text/csv"
    )

# =====================================================
# 5. EVALUASI MODEL
# =====================================================

elif menu == "Evaluasi Model":

    st.subheader("Evaluasi Model Naive Bayes")

    predictions = []

    for _, row in test_df.iterrows():

        result, posterior, scores = model.predict_one(row)

        predictions.append(result)

    evaluation_df = test_df.copy()
    evaluation_df["Prediksi"] = predictions

    # Hanya data yang mempunyai label aktual
    # dan hasil prediksi yang dapat ditentukan.

    valid_df = evaluation_df[
        evaluation_df[TARGET].isin(CLASSES) &
        evaluation_df["Prediksi"].isin(CLASSES)
    ].copy()

    unresolved_df = evaluation_df[
        evaluation_df[TARGET].isin(CLASSES) &
        (
            evaluation_df["Prediksi"]
            == "Tidak dapat ditentukan"
        )
    ]

    st.write(
        f"Data testing berlabel: "
        f"{int(evaluation_df[TARGET].isin(CLASSES).sum())}"
    )

    st.write(
        f"Data yang dapat dievaluasi: {len(valid_df)}"
    )

    st.write(
        f"Data berlabel dengan prediksi tidak dapat ditentukan: "
        f"{len(unresolved_df)}"
    )

    if len(valid_df) > 0:

        y_true = valid_df[TARGET]
        y_pred = valid_df["Prediksi"]

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=CLASSES
        )

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        c2.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

        c3.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

        c4.metric(
            "F1-Score",
            f"{f1 * 100:.2f}%"
        )

        st.markdown("### Confusion Matrix")

        cm_df = pd.DataFrame(
            cm,
            index=["Aktual Ya", "Aktual Tidak"],
            columns=["Prediksi Ya", "Prediksi Tidak"]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        tp = int(cm[0, 0])
        fn = int(cm[0, 1])
        fp = int(cm[1, 0])
        tn = int(cm[1, 1])

        st.write(f"TP: {tp}")
        st.write(f"FN: {fn}")
        st.write(f"FP: {fp}")
        st.write(f"TN: {tn}")

        st.markdown("### Detail Evaluasi")

        st.dataframe(
            valid_df[
                FEATURES + [TARGET, "Prediksi"]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.error(
            "Tidak tersedia data valid untuk evaluasi."
        )

    st.info(
        "Evaluasi hanya menggunakan data yang memiliki label aktual. "
        "Data dengan target ??? tidak dimasukkan ke Confusion Matrix."
    )

# =====================================================
# 6. TEORI DAN RUMUS
# =====================================================

elif menu == "Teori dan Rumus":

    st.subheader("Teori Naive Bayes")

    st.write(
        "Naive Bayes merupakan algoritma klasifikasi "
        "yang menggunakan Teorema Bayes dengan asumsi "
        "antaratribut saling independen bersyarat terhadap kelas."
    )

    st.markdown("### 1. Prior Probability")

    st.latex(
        r"P(C)=\frac{N_C}{N}"
    )

    st.markdown("### 2. Likelihood")

    st.latex(
        r"P(X_i|C)=\frac{N_{X_i,C}}{N_C}"
    )

    st.markdown("### 3. Posterior Probability")

    st.latex(
        r"P(C|X)\propto P(C)\prod_{i=1}^{n}P(X_i|C)"
    )

    st.markdown("### 4. Keputusan Klasifikasi")

    st.write(
        "Kelas dengan nilai posterior terbesar "
        "menjadi hasil klasifikasi."
    )

    st.markdown("### Keterangan")

    st.write("- C: kelas target.")
    st.write("- N: jumlah seluruh data training.")
    st.write("- NC: jumlah data pada kelas C.")
    st.write("- NXi,C: frekuensi nilai atribut pada kelas C.")
    st.write("- Xi: atribut prediktor.")

    st.warning(
        "Program ini menggunakan Alpha = 0, sehingga tidak "
        "menerapkan Laplace Smoothing. Apabila kedua skor "
        "klasifikasi bernilai nol, sistem tidak memaksakan "
        "hasil prediksi."
    )

# =====================================================
# FOOTER
# =====================================================

st.sidebar.divider()
st.sidebar.caption("Prototype Tugas Data Mining")
st.sidebar.caption("Naive Bayes Kategorikal")
