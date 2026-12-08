import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# =====================================================================
# KONFIGURASI HALAMAN & INTERPRETASI KELAS
# =====================================================================
st.set_page_config(
    page_title="Dasbor Deteksi Screen Time & Penggunaan HP",
    layout="wide",
)

ARTIFACT_PATH = "model_artifacts.joblib"
DATA_PATH = "user_behavior_dataset.csv"
TARGET_COL = "User Behavior Class"
CAT_COLS = ["Device Model", "Operating System", "Gender"]

CLASS_INFO = {
    1: {
        "label": "Kelas 1 — Sangat Rendah",
        "status": "Aman / Terkendali",
        "delta_color": "normal",
        "ringkasan": "Durasi layar menyala (sekitar 1–2 jam/hari) dan pemakaian aplikasi sangat rendah.",
        "rekomendasi": "Pertahankan pola penggunaan perangkat yang sehat dan seimbang.",
    },
    2: {
        "label": "Kelas 2 — Rendah",
        "status": "Normal / Wajar",
        "delta_color": "normal",
        "ringkasan": "Pemakaian ponsel harian berada pada batas wajar untuk komunikasi dan aktivitas produktif.",
        "rekomendasi": "Jaga konsistensi durasi layar agar tidak meningkat pada waktu istirahat.",
    },
    3: {
        "label": "Kelas 3 — Sedang",
        "status": "Waspada Ringan",
        "delta_color": "off",
        "ringkasan": "Durasi menatap layar berada di kisaran menengah (sekitar 4–6 jam/hari).",
        "rekomendasi": "Mulai batasi notifikasi aplikasi hiburan dan terapkan jeda istirahat mata.",
    },
    4: {
        "label": "Kelas 4 — Tinggi",
        "status": "Risiko Ketergantungan",
        "delta_color": "inverse",
        "ringkasan": "Intensitas penggunaan perangkat tinggi (sekitar 6–8 jam/hari) dengan konsumsi baterai dan data besar.",
        "rekomendasi": "Aktifkan fitur pembatas waktu aplikasi (App Timer) dan kurangi pemakaian sebelum tidur.",
    },
    5: {
        "label": "Kelas 5 — Sangat Tinggi",
        "status": "Risiko Kecanduan Berat",
        "delta_color": "inverse",
        "ringkasan": "Intensitas pemakaian berada pada level tertinggi (di atas 8 jam/hari) dan berisiko tinggi menimbulkan ketergantungan.",
        "rekomendasi": "Lakukan pembatasan ketat durasi media sosial/game serta jadwalkan waktu bebas gawai harian.",
    },
}


# =====================================================================
# FUNGSI PEMUATAN MODEL (COLAB ARTIFACT + CADANGAN OTOMATIS CSV)
# =====================================================================
def build_artifacts_from_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    X_raw = df.drop(columns=["User ID", TARGET_COL])
    y = df[TARGET_COL]

    X_encoded = pd.get_dummies(X_raw, columns=CAT_COLS, drop_first=False, dtype=int)
    feature_columns = list(X_encoded.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN (k=5 + StandardScaler)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    metrics_rows = []
    confusion_matrices = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_encoded, y, cv=cv, scoring="accuracy")

        metrics_rows.append({
            "Algoritma": name,
            "Test Accuracy (%)": round(float(accuracy_score(y_test, y_pred) * 100), 2),
            "Macro Precision (%)": round(float(precision_score(y_test, y_pred, average="macro") * 100), 2),
            "Macro Recall (%)": round(float(recall_score(y_test, y_pred, average="macro") * 100), 2),
            "Macro F1-Score (%)": round(float(f1_score(y_test, y_pred, average="macro") * 100), 2),
            "5-Fold CV (%)": round(float(cv_scores.mean() * 100), 2),
            "CV Std (%)": round(float(cv_scores.std() * 100), 2),
        })
        confusion_matrices[name] = confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4, 5])
        trained_models[name] = model

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values(by=["5-Fold CV (%)", "Macro F1-Score (%)"], ascending=False)
        .reset_index(drop=True)
    )

    rf_model = trained_models["Random Forest"]
    fi_df = (
        pd.DataFrame({
            "Fitur": feature_columns,
            "Importance": rf_model.feature_importances_,
        })
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "source_mode": "Pelatihan Ulang Otomatis dari CSV",
        "best_model_name": metrics_df.loc[0, "Algoritma"],
        "trained_models": trained_models,
        "feature_columns": feature_columns,
        "categorical_cols": CAT_COLS,
        "metrics_df": metrics_df,
        "confusion_matrices": confusion_matrices,
        "feature_importances": fi_df,
        "X_test_raw": X_raw.loc[X_test.index].reset_index(drop=True),
        "y_test_raw": y_test.reset_index(drop=True),
        "dataset_summary": {
            "total_rows": int(len(df)),
            "total_cols": int(df.shape[1]),
            "class_counts": df[TARGET_COL].value_counts().sort_index().to_dict(),
            "device_models": sorted(df["Device Model"].unique().tolist()),
            "operating_systems": sorted(df["Operating System"].unique().tolist()),
            "genders": sorted(df["Gender"].unique().tolist()),
        },
    }


@st.cache_resource
def load_system_bundle():
    if os.path.exists(ARTIFACT_PATH):
        try:
            bundle = joblib.load(ARTIFACT_PATH)
            bundle["source_mode"] = f"Model Google Colab ({ARTIFACT_PATH})"
            return bundle
        except Exception:
            if os.path.exists(DATA_PATH):
                return build_artifacts_from_csv(DATA_PATH)
            raise
    if os.path.exists(DATA_PATH):
        return build_artifacts_from_csv(DATA_PATH)
    return None


def predict_single(input_dict: dict, model, feature_cols: list, cat_cols: list):
    df_in = pd.DataFrame([input_dict])
    df_enc = pd.get_dummies(df_in, columns=cat_cols, drop_first=False, dtype=int)
    df_aligned = df_enc.reindex(columns=feature_cols, fill_value=0)
    pred_class = int(model.predict(df_aligned)[0])
    probs = model.predict_proba(df_aligned)[0]
    return pred_class, probs


def show_prediction_card(pred_class: int, probs: np.ndarray, actual_class=None):
    info = CLASS_INFO[pred_class]
    st.subheader("Hasil Klasifikasi Penggunaan Ponsel")

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.metric(
            label="Kategori Prediksi",
            value=info["label"],
            delta=info["status"],
            delta_color=info["delta_color"],
        )
        st.write(f"**Analisis:** {info['ringkasan']}")
        st.info(f"**Saran Tindak Lanjut:** {info['rekomendasi']}")

        if actual_class is not None:
            if pred_class == int(actual_class):
                st.success(f"Cocok dengan label asli dataset: Kelas {actual_class}")
            else:
                st.warning(
                    f"Label asli dataset: Kelas {actual_class} | Prediksi model: Kelas {pred_class}"
                )

    with col_right:
        prob_df = pd.DataFrame({
            "Kelas": [f"Kelas {i}" for i in range(1, 6)],
            "Probabilitas (%)": np.round(probs * 100, 1),
        })
        st.write("**Keyakinan Model per Kelas:**")
        st.dataframe(prob_df, hide_index=True, use_container_width=True)


# =====================================================================
# ANTARMUKA UTAMA DASBOR WEB
# =====================================================================
def main():
    bundle = load_system_bundle()
    if bundle is None:
        st.error(
            "File `model_artifacts.joblib` maupun `user_behavior_dataset.csv` tidak ditemukan "
            "di repositori. Unggah minimal salah satu file tersebut ke GitHub."
        )
        st.stop()

    models = bundle["trained_models"]
    metrics_df = bundle["metrics_df"]
    feature_cols = bundle["feature_columns"]
    cat_cols = bundle["categorical_cols"]
    summary = bundle["dataset_summary"]

    with st.sidebar:
        st.header("Pengaturan Model")
        selected_model_name = st.selectbox(
            "Pilih Algoritma Prediksi:",
            options=list(models.keys()),
            index=0,
        )
        st.divider()
        st.write(f"**Sumber Model:** {bundle['source_mode']}")
        st.write(f"**Dataset:** {summary['total_rows']} baris, {summary['total_cols']} kolom")
        st.write(f"**Versi scikit-learn:** `{sklearn.__version__}`")
        st.divider()
        st.caption(
            "Catatan: Kelas 1–5 merepresentasikan intensitas penggunaan perangkat sebagai "
            "indikator risiko ketergantungan layar, bukan diagnosis klinis medis."
        )

    st.title("Dasbor Deteksi Tingkat Penggunaan Ponsel (Screen Time)")
    st.write(
        "Aplikasi web interaktif untuk memprediksi kategori intensitas penggunaan HP harian "
        "dan membandingkan performa algoritma Kecerdasan Buatan."
    )

    tab_sim, tab_eval, tab_data = st.tabs([
        "1. Simulasi Deteksi Interaktif",
        "2. Perbandingan Performa Model",
        "3. Ringkasan Dataset & Fitur",
    ])

    # -----------------------------------------------------------------
    # TAB 1: SIMULASI DETEKSI REAL-TIME (MANUAL & RANDOM)
    # -----------------------------------------------------------------
    with tab_sim:
        mode = st.radio(
            "Pilih Sumber Input Data (Tanpa Sensor Fisik):",
            options=[
                "Input Manual (Geser Parameter Harian)",
                "Uji Sampel Acak dari Data Uji",
            ],
            horizontal=True,
        )
        st.divider()

        active_model = models[selected_model_name]

        if mode == "Input Manual (Geser Parameter Harian)":
            st.write("Geser parameter aktivitas harian di bawah ini untuk melihat hasil prediksi:")
            c1, c2, c3 = st.columns(3)

            with c1:
                app_usage = st.slider("Waktu Pakai Aplikasi (menit/hari)", 30, 600, 240, step=5)
                screen_on = st.slider("Screen On Time (jam/hari)", 1.0, 12.0, 5.0, step=0.1)

            with c2:
                battery = st.slider("Konsumsi Baterai (mAh/hari)", 300, 3000, 1500, step=25)
                num_apps = st.slider("Jumlah Aplikasi Terpasang", 10, 100, 50, step=1)

            with c3:
                data_usage = st.slider("Penggunaan Data Internet (MB/hari)", 100, 2500, 850, step=25)
                with st.expander("Profil Perangkat & Pengguna (Opsional)"):
                    device = st.selectbox("Model HP", summary["device_models"])
                    os_name = st.selectbox("Sistem Operasi", summary["operating_systems"])
                    age = st.slider("Usia (tahun)", 18, 60, 21)
                    gender = st.selectbox("Jenis Kelamin", summary["genders"])

            user_input = {
                "Device Model": device,
                "Operating System": os_name,
                "App Usage Time (min/day)": app_usage,
                "Screen On Time (hours/day)": screen_on,
                "Battery Drain (mAh/day)": battery,
                "Number of Apps Installed": num_apps,
                "Data Usage (MB/day)": data_usage,
                "Age": age,
                "Gender": gender,
            }
            pred_class, probs = predict_single(user_input, active_model, feature_cols, cat_cols)
            show_prediction_card(pred_class, probs)

        else:
            X_test_raw = bundle["X_test_raw"]
            y_test_raw = bundle["y_test_raw"]

            if "sample_idx" not in st.session_state:
                st.session_state.sample_idx = 0

            if st.button("Ambil Sampel Acak dari Data Uji", type="primary"):
                st.session_state.sample_idx = int(np.random.randint(0, len(X_test_raw)))

            idx = st.session_state.sample_idx
            sample_row = X_test_raw.iloc[idx]
            actual_label = int(y_test_raw.iloc[idx])

            st.write(f"**Sampel Data Uji #{idx + 1} (dari {len(X_test_raw)} data uji):**")
            st.dataframe(sample_row.to_frame(name="Nilai").T, hide_index=True, use_container_width=True)

            pred_class, probs = predict_single(
                sample_row.to_dict(), active_model, feature_cols, cat_cols
            )
            show_prediction_card(pred_class, probs, actual_class=actual_label)

    # -----------------------------------------------------------------
    # TAB 2: PERBANDINGAN PERFORMA 3 ALGORITMA
    # -----------------------------------------------------------------
    with tab_eval:
        st.subheader("Tabel Evaluasi Perbandingan Algoritma")
        st.dataframe(metrics_df, hide_index=True, use_container_width=True)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.subheader("Grafik Akurasi & Validasi Silang (5-Fold CV)")
            fig, ax = plt.subplots(figsize=(6.5, 4))
            x = np.arange(len(metrics_df))
            w = 0.35

            b1 = ax.bar(x - w / 2, metrics_df["Test Accuracy (%)"], w, label="Test Accuracy (%)", color="#2b5c8f")
            b2 = ax.bar(x + w / 2, metrics_df["5-Fold CV (%)"], w, label="5-Fold CV (%)", color="#5dade2")

            ax.set_ylim(85, 103)
            ax.set_ylabel("Skor (%)")
            ax.set_xticks(x)
            ax.set_xticklabels(metrics_df["Algoritma"], rotation=8)
            ax.legend(loc="lower right")
            ax.grid(axis="y", linestyle="--", alpha=0.5)

            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.annotate(
                        f"{h:.1f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        fontsize=8,
                    )
            fig.tight_layout()
            st.pyplot(fig)

        with col_g2:
            st.subheader("Confusion Matrix Data Uji")
            cm_choice = st.selectbox("Tampilkan Confusion Matrix untuk:", list(models.keys()))
            fig_cm, ax_cm = plt.subplots(figsize=(5.5, 3.8))
            sns.heatmap(
                bundle["confusion_matrices"][cm_choice],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=[1, 2, 3, 4, 5],
                yticklabels=[1, 2, 3, 4, 5],
                ax=ax_cm,
            )
            ax_cm.set_xlabel("Prediksi Model")
            ax_cm.set_ylabel("Label Aktual")
            fig_cm.tight_layout()
            st.pyplot(fig_cm)

    # -----------------------------------------------------------------
    # TAB 3: RINGKASAN DATASET & FEATURE IMPORTANCE
    # -----------------------------------------------------------------
    with tab_data:
        col_d1, col_d2 = st.columns([1, 2])
        with col_d1:
            st.subheader("Distribusi Kelas Latih + Uji")
            class_counts = summary["class_counts"]
            dist_df = pd.DataFrame({
                "Kelas": [f"Kelas {k}" for k in class_counts.keys()],
                "Jumlah Sampel": list(class_counts.values()),
            })
            st.dataframe(dist_df, hide_index=True, use_container_width=True)

        with col_d2:
            st.subheader("Tingkat Kepentingan Fitur (Random Forest)")
            fi_df = bundle["feature_importances"].head(6)
            fig_fi, ax_fi = plt.subplots(figsize=(6.5, 3))
            sns.barplot(
                data=fi_df,
                x="Importance",
                y="Fitur",
                hue="Fitur",
                palette="viridis",
                legend=False,
                ax=ax_fi,
            )
            ax_fi.set_xlabel("Bobot Kontribusi")
            ax_fi.set_ylabel("")
            ax_fi.grid(axis="x", linestyle="--", alpha=0.5)
            fig_fi.tight_layout()
            st.pyplot(fig_fi)

        st.subheader("Contoh Data Uji Tersimpan di dalam Sistem")
        preview_test = bundle["X_test_raw"].copy()
        preview_test["Label Aktual"] = bundle["y_test_raw"]
        st.dataframe(preview_test.head(15), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
