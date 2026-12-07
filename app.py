import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, silhouette_score
)

st.set_page_config(page_title="Housing Analytics | ML Studio", page_icon="🏠", layout="wide")

plt.rcParams.update({
    "figure.facecolor": "#263b35",
    "axes.facecolor": "#263b35",
    "axes.edgecolor": "#82988d",
    "axes.labelcolor": "#e1ebe5",
    "xtick.color": "#c5d5cc",
    "ytick.color": "#c5d5cc",
    "text.color": "#e1ebe5",
})

st.markdown("""
<style>
.stApp {
    --text-color:#e2ece6;
    --background-color:#1d302b;
    --secondary-background-color:#2a4038;
    background:linear-gradient(145deg,#1b2c28 0%,#263b35 52%,#1d322c 100%);
    color:#e2ece6;
}
.block-container {padding-top:1.5rem; padding-bottom:3rem; max-width:1440px}
.hero {padding:30px 34px; border-radius:22px; color:white;
background:linear-gradient(120deg,#10233f 0%,#174b70 58%,#267d83 100%);
margin-bottom:22px; box-shadow:0 12px 32px rgba(16,35,63,.16)}
.hero h1 {font-size:2.25rem; margin:0; letter-spacing:-.03em}
.hero p {color:#d8e8f7; margin:9px 0 0; font-size:1.02rem}
.metric-card {background:#2a4038; color:#e2ece6; border:1px solid #40594f; padding:18px; border-radius:16px;
box-shadow:0 5px 16px rgba(5,14,11,.16)}
.metric-card h3 {color:#e2ece6}
.small-note {color:#c1d1c8;font-size:0.92rem}
[data-testid="stMetric"] {background:#2a4038;border:1px solid #40594f;padding:14px 16px;border-radius:14px;color:#e2ece6}
[data-testid="stMetric"] * {color:#e2ece6 !important}
[data-testid="stTabs"] button {font-weight:600}
[data-testid="stSidebar"] {background:#20352f;color:#e2ece6}
[data-testid="stSidebar"] * {color:#e2ece6}
[data-testid="stDataFrame"] {background:#263b35;border-radius:12px}
[data-testid="stFileUploaderDropzone"] {background:#2a4038;border:1px dashed #82988d}
input, textarea {background:#30483f !important;color:#f0f5f2 !important}
.stApp h1,.stApp h2,.stApp h3,.stApp p,.stApp label {color:#e2ece6}
h1,h2,h3 {letter-spacing:-.02em}
</style>
<div class="hero">
<h1>California Housing Analytics</h1>
<p>ML Studio untuk eksplorasi data, penanganan missing value, modeling, peta, dan clustering.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("🏠 Navigasi Analisis")
    st.caption("Unggah dataset untuk menjalankan seluruh modul.")
    uploaded = st.file_uploader("Unggah dataset House.csv", type=["csv"])
    st.divider()
    st.markdown("**Modul tersedia**")
    st.markdown("1. Dataset, missing value & peta")
    st.markdown("2. Modeling & distribusi kelas")
    st.markdown("3. Random Forest")
    st.markdown("4. Data leakage")
    st.markdown("5. Algoritma + PCA")
    st.markdown("6. PCA + K-Means & elbow")

if uploaded is None:
    st.info("Silakan unggah file **House.csv** melalui panel di sebelah kiri untuk memulai analisis.")
    st.subheader("Isi project")
    cols = st.columns(4)
    for col, title, desc in zip(cols,
        ["Dataset", "Modeling", "Peta", "Missing value"],
        ["Eksplorasi dan ringkasan kualitas data", "Latih dan evaluasi classifier", "Lihat sebaran koordinat housing", "Bandingkan kondisi sebelum dan sesudah imputasi"]):
        with col:
            st.markdown(f'<div class="metric-card"><h3>{title}</h3><p class="small-note">{desc}</p></div>', unsafe_allow_html=True)
    st.warning("Dataset tidak disertakan dalam empat notebook. Aplikasi ini membaca CSV yang kamu unggah; tidak lagi membutuhkan Google Drive atau Google Colab.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
    df.columns = df.columns.str.strip()
except Exception as e:
    st.error(f"CSV tidak dapat dibaca: {e}")
    st.stop()

if df.empty:
    st.error("Dataset kosong.")
    st.stop()

st.success(f"Dataset berhasil dimuat: {len(df):,} baris × {len(df.columns)} kolom.")
tabs = st.tabs(["📊 Dataset", "🧠 Modeling", "🌲 Random Forest", "🛡️ Data Leakage", "🤖 3 Algoritma + PCA", "🧭 PCA + K-Means"])

# ---------------- DATASET ----------------
with tabs[0]:
    st.header("Eksplorasi California Housing")
    c1,c2,c3 = st.columns(3)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah fitur", len(df.columns))
    c3.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
    st.subheader("Preview data")
    st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Ringkasan statistik")
    st.dataframe(df.describe(include="all").T, use_container_width=True)
    st.subheader("Missing value per kolom")
    missing_by_column = df.isna().sum().sort_values(ascending=False)
    missing_summary = pd.DataFrame({
        "Missing value": missing_by_column,
        "Persentase": (missing_by_column / len(df) * 100).round(2)
    })
    st.dataframe(missing_summary, use_container_width=True)
    if missing_by_column.sum():
        fig, ax = plt.subplots(figsize=(10, 4))
        missing_by_column[missing_by_column > 0].plot(kind="bar", ax=ax, color="#e08b58")
        ax.set_title("Jumlah missing value per kolom")
        ax.set_ylabel("Jumlah baris")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=.2)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.success("Tidak ditemukan missing values.")

    st.subheader("Perbandingan sebelum dan sesudah penanganan")
    imputation = st.selectbox(
        "Metode penanganan",
        [
            "Median (numerik) + modus (kategori)",
            "Mean (numerik) + modus (kategori)",
            "Modus untuk semua kolom",
            "Hapus baris yang memiliki nilai kosong",
        ],
        key="missing_method",
    )
    cleaned = df.copy()
    if imputation == "Hapus baris yang memiliki nilai kosong":
        cleaned = cleaned.dropna()
    else:
        for column in cleaned.columns:
            if not cleaned[column].isna().any():
                continue
            if imputation == "Modus untuk semua kolom" or not pd.api.types.is_numeric_dtype(cleaned[column]):
                modes = cleaned[column].mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else "Tidak diketahui"
            elif imputation.startswith("Mean"):
                fill_value = cleaned[column].mean()
                if pd.isna(fill_value):
                    fill_value = 0
            else:
                fill_value = cleaned[column].median()
                if pd.isna(fill_value):
                    fill_value = 0
            cleaned[column] = cleaned[column].fillna(fill_value)
    after_missing = cleaned.isna().sum()
    comparison = pd.DataFrame({
        "Sebelum": df.isna().sum(),
        "Sesudah": after_missing,
        "Ditangani": df.isna().sum() - after_missing,
    })
    st.dataframe(comparison.sort_values("Sebelum", ascending=False), use_container_width=True)
    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric("Missing sebelum", f"{int(df.isna().sum().sum()):,}")
    metric_b.metric("Missing sesudah", f"{int(after_missing.sum()):,}")
    metric_c.metric("Baris tersisa", f"{len(cleaned):,}")

    st.subheader("Peta sebaran lokasi")
    if {"latitude", "longitude"}.issubset(df.columns):
        locations = df[["latitude", "longitude"]].copy()
        locations["latitude"] = pd.to_numeric(locations["latitude"], errors="coerce")
        locations["longitude"] = pd.to_numeric(locations["longitude"], errors="coerce")
        locations = locations.dropna()
        locations = locations[
            locations["latitude"].between(-90, 90)
            & locations["longitude"].between(-180, 180)
        ].rename(columns={"latitude": "lat", "longitude": "lon"})
        if locations.empty:
            st.info("Kolom koordinat tersedia, tetapi tidak memiliki nilai latitude/longitude yang valid.")
        else:
            if len(locations) > 5000:
                locations = locations.sample(n=5000, random_state=42)
                st.caption("Peta menampilkan sampel 5.000 titik agar tetap responsif.")
            st.map(locations, use_container_width=True)
            st.caption(f"Menampilkan {len(locations):,} titik dari data dengan koordinat valid.")
    else:
        st.info("Peta tersedia jika dataset memiliki kolom latitude dan longitude.")
    if "median_house_value" in df.columns:
        fig, ax = plt.subplots(figsize=(9,4))
        df["median_house_value"].dropna().plot(kind="hist", bins=30, ax=ax, color="#3977a8")
        ax.set_title("Distribusi Median House Value")
        ax.set_xlabel("Median house value")
        st.pyplot(fig)
        plt.close(fig)

# Common target/features
target_exists = "median_house_value" in df.columns

# ---------------- MODELING ----------------
with tabs[1]:
    st.header("Modeling dan distribusi kelas")
    st.caption("Pilih target dan algoritma untuk melatih classifier. Preprocessing fitur numerik/kategorikal dilakukan di dalam pipeline.")
    target_column = st.selectbox("Kolom target", list(df.columns), key="model_target")
    target_values = df[target_column]
    target_numeric = pd.to_numeric(target_values, errors="coerce")
    numeric_target = pd.api.types.is_numeric_dtype(target_values)
    valid_target = target_numeric.notna() if numeric_target else target_values.notna()
    if numeric_target and target_numeric.nunique(dropna=True) > 20:
        threshold = float(target_numeric.median())
        y_model = (target_numeric > threshold).astype(int).loc[valid_target]
        st.info(f"Target numerik dengan banyak nilai diubah menjadi dua kelas berdasarkan median ({threshold:,.3g}).")
    else:
        y_model = target_values.loc[valid_target].astype(str)

    distribution = y_model.value_counts().rename_axis("Kelas").rename("Jumlah").reset_index()
    if distribution.empty or y_model.nunique() < 2:
        st.error("Target harus memiliki minimal dua kelas dengan nilai yang valid.")
    else:
        st.subheader("Distribusi kelas")
        dist_col, chart_col = st.columns([1, 1.4])
        with dist_col:
            distribution["Persentase"] = (distribution["Jumlah"] / distribution["Jumlah"].sum() * 100).round(2)
            st.dataframe(distribution, hide_index=True, use_container_width=True)
        with chart_col:
            fig, ax = plt.subplots(figsize=(7, 3.8))
            ax.bar(distribution["Kelas"].astype(str), distribution["Jumlah"], color="#347d8b")
            ax.set_title("Distribusi kelas target")
            ax.set_ylabel("Jumlah baris")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", alpha=.2)
            st.pyplot(fig)
            plt.close(fig)

        model_name = st.selectbox(
            "Algoritma",
            ["Random Forest", "Logistic Regression", "K-Nearest Neighbors", "Decision Tree"],
            key="model_algorithm",
        )
        if st.button("Latih model", type="primary", key="train_model"):
            X_model = df.loc[valid_target].drop(columns=[target_column]).copy()
            X_model = X_model.loc[:, X_model.notna().any()]
            numeric_features = X_model.select_dtypes(include=[np.number]).columns.tolist()
            categorical_features = X_model.select_dtypes(exclude=[np.number]).columns.tolist()
            if X_model.shape[1] == 0:
                st.error("Tidak ada fitur yang dapat digunakan selain kolom target.")
            elif y_model.value_counts().min() < 2:
                st.error("Setiap kelas perlu memiliki minimal dua baris agar data dapat dibagi untuk training dan testing.")
            elif int(np.ceil(len(y_model) * .2)) < y_model.nunique():
                st.error("Jumlah data belum cukup untuk membagi semua kelas ke data testing. Tambahkan data atau pilih target dengan kelas lebih sedikit.")
            else:
                transformers = []
                if numeric_features:
                    transformers.append(("numeric", SimpleImputer(strategy="median"), numeric_features))
                if categorical_features:
                    transformers.append((
                        "categorical",
                        Pipeline([
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]),
                        categorical_features,
                    ))
                preprocessing = ColumnTransformer(transformers)
                classifiers = {
                    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1, class_weight="balanced"),
                    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
                    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=min(5, max(1, int(len(y_model) * .8)))),
                    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced"),
                }
                stratify = y_model
                X_train, X_test, y_train, y_test = train_test_split(
                    X_model, y_model, test_size=.2, random_state=42, stratify=stratify,
                )
                classifier = Pipeline([
                    ("preprocessing", preprocessing),
                    ("model", classifiers[model_name]),
                ])
                classifier.fit(X_train, y_train)
                prediction = classifier.predict(X_test)
                score_col, report_col = st.columns([1, 1.5])
                with score_col:
                    st.metric("Akurasi test", f"{accuracy_score(y_test, prediction):.2%}")
                    st.metric("Data train / test", f"{len(X_train):,} / {len(X_test):,}")
                with report_col:
                    st.subheader("Laporan klasifikasi")
                    report = classification_report(y_test, prediction, output_dict=True, zero_division=0)
                    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
                if len(np.unique(y_test)) == 2 and hasattr(classifier, "predict_proba"):
                    try:
                        st.metric("ROC-AUC", f"{roc_auc_score(y_test, classifier.predict_proba(X_test)[:, 1]):.4f}")
                    except ValueError as error:
                        st.warning(f"ROC-AUC tidak dapat dihitung untuk hasil ini: {error}")
                st.caption(f"Model: {model_name}. Data kosong pada fitur diimputasi dalam pipeline; fitur kategori di-encode otomatis.")

# ---------------- RANDOM FOREST ----------------
with tabs[2]:
    st.header("Random Forest Classifier")
    st.caption("Mengikuti notebook California Housing Prices: target harga dibagi menjadi kelas di bawah/sama median dan di atas median.")
    if not target_exists:
        st.error("Kolom median_house_value tidak ditemukan. Modul ini membutuhkan kolom tersebut.")
    else:
        work = df.copy()
        target = pd.to_numeric(work["median_house_value"], errors="coerce")
        valid = target.notna()
        y = (target.loc[valid] > target.median()).astype(int)
        X = work.drop(columns=["median_house_value"]).copy()
        X = X.loc[valid]
        if "ocean_proximity" in X.columns:
            X["ocean_proximity"] = X["ocean_proximity"].astype("category").cat.codes.replace(-1, np.nan)
        X = X.select_dtypes(include=[np.number])
        if X.shape[1] == 0 or y.nunique() < 2:
            st.error("Fitur numerik atau kelas target tidak mencukupi.")
        else:
            X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
            model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))])
            model.fit(X_train,y_train)
            pred = model.predict(X_test)
            acc = accuracy_score(y_test,pred)
            a,b,c = st.columns(3)
            a.metric("Akurasi", f"{acc*100:.2f}%")
            b.metric("Data latih", f"{len(X_train):,}")
            c.metric("Data uji", f"{len(X_test):,}")
            st.subheader("Classification report")
            report = classification_report(y_test,pred,target_names=["Murah/Sedang","Mahal"],output_dict=True,zero_division=0)
            st.dataframe(pd.DataFrame(report).T.round(3),use_container_width=True)
            st.subheader("Confusion matrix")
            cm=confusion_matrix(y_test,pred)
            fig,ax=plt.subplots()
            im=ax.imshow(cm,cmap="Blues")
            ax.set_xticks([0,1],["Murah/Sedang","Mahal"])
            ax.set_yticks([0,1],["Murah/Sedang","Mahal"])
            ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
            for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
            st.pyplot(fig); plt.close(fig)
            st.subheader("Feature importance")
            imp=pd.Series(model.named_steps["rf"].feature_importances_,index=X.columns).sort_values()
            fig,ax=plt.subplots(figsize=(8,5)); imp.tail(15).plot(kind="barh",ax=ax,color="#3977a8")
            ax.set_xlabel("Importance"); st.pyplot(fig); plt.close(fig)
            st.caption("Catatan integrasi: kolom kategorikal dikodekan otomatis dan missing values ditangani dalam pipeline agar model dapat berjalan pada CSV yang sesuai.")

# ---------------- DATA LEAKAGE ----------------
with tabs[3]:
    st.header("Demonstrasi Data Leakage")
    st.caption("Mengikuti notebook Kebocoran Data: simulasi data acak 1.000 sampel, 10.000 fitur, dan 500 data produksi.")
    if st.button("Jalankan simulasi data leakage", key="leak"):
        rng=np.random.RandomState(42)
        Xraw=rng.randn(1000,10000); yraw=rng.binomial(1,.5,1000)
        Xprod=rng.randn(500,10000); yprod=rng.binomial(1,.5,500)
        # intentionally leaky: feature selection before split
        sel=SelectKBest(f_classif,k=10); scl=StandardScaler()
        Xsel=sel.fit_transform(Xraw,yraw); Xs=scl.fit_transform(Xsel)
        Xtr,Xte,ytr,yte=train_test_split(Xs,yraw,test_size=.2,random_state=42)
        leaky=LogisticRegression(max_iter=1000).fit(Xtr,ytr)
        leaky_train=accuracy_score(ytr,leaky.predict(Xtr))
        leaky_test=accuracy_score(yte,leaky.predict(Xte))
        leaky_prod=accuracy_score(yprod,leaky.predict(scl.transform(sel.transform(Xprod))))
        # clean pipeline
        Xtr2,Xte2,ytr2,yte2=train_test_split(Xraw,yraw,test_size=.2,random_state=42)
        pipe=Pipeline([("select",SelectKBest(f_classif,k=10)),("scale",StandardScaler()),("model",LogisticRegression(max_iter=1000))])
        pipe.fit(Xtr2,ytr2)
        clean_train=accuracy_score(ytr2,pipe.predict(Xtr2))
        clean_test=accuracy_score(yte2,pipe.predict(Xte2))
        clean_prod=accuracy_score(yprod,pipe.predict(Xprod))
        res=pd.DataFrame({"Tahap":["Data latih","Data uji","Data produksi"],"Sebelum (leaky)":[leaky_train,leaky_test,leaky_prod],"Sesudah (pipeline)":[clean_train,clean_test,clean_prod]})
        st.subheader("Perbandingan akurasi")
        st.dataframe(res.set_index("Tahap").style.format("{:.2%}"),use_container_width=True)
        fig,ax=plt.subplots(figsize=(8,4)); res.set_index("Tahap").plot(kind="bar",ax=ax)
        ax.set_ylim(0,1); ax.set_ylabel("Accuracy"); ax.set_title("Sebelum vs sesudah penanganan")
        st.pyplot(fig); plt.close(fig)
        st.info("Pada skenario leaky, seleksi fitur mempelajari seluruh label sebelum pemisahan. Pipeline yang benar mempelajari seleksi fitur hanya dari data latih.")
    else:
        st.info("Tekan tombol untuk menjalankan simulasi. Modul ini memakai data sintetis sesuai notebook, bukan kolom House.csv.")

# ---------------- 3 ALGORITHMS + PCA ----------------
with tabs[4]:
    st.header("Perbandingan 3 Algoritma dengan PCA")
    st.caption("Mengikuti notebook Pekan 5: lima fitur numerik, injeksi missing value 5%, train-test split di awal, KNN imputer, standardisasi, PCA 90%, dan tiga classifier.")
    required=["longitude","latitude","housing_median_age","total_rooms","total_bedrooms"]
    if not target_exists or not all(c in df.columns for c in required):
        st.error("Modul ini membutuhkan kolom median_house_value dan lima fitur: "+", ".join(required))
    else:
        X=df[required].apply(pd.to_numeric,errors="coerce").copy()
        target=pd.to_numeric(df["median_house_value"],errors="coerce")
        valid=target.notna()
        y=(target.loc[valid] > target.median()).astype(int)
        X,y=X.loc[valid],y.loc[valid]
        # replicate 5% missing injection
        X.loc[X.sample(frac=.05,random_state=42).index,"total_bedrooms"]=np.nan
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
        prep=Pipeline([("imputer",KNNImputer(n_neighbors=5)),("scaler",StandardScaler())])
        # use independent pipeline instances to avoid shared fitted estimator
        models={
            "Logistic Regression":Pipeline([("prep",prep),("pca",PCA(n_components=.90,random_state=42)),("model",LogisticRegression(class_weight="balanced",max_iter=1000))]),
            "K-Nearest Neighbors":Pipeline([("prep",Pipeline([("imputer",KNNImputer(n_neighbors=5)),("scaler",StandardScaler())])),("pca",PCA(n_components=.90,random_state=42)),("model",KNeighborsClassifier(n_neighbors=5))]),
            "Decision Tree":Pipeline([("prep",Pipeline([("imputer",KNNImputer(n_neighbors=5)),("scaler",StandardScaler())])),("pca",PCA(n_components=.90,random_state=42)),("model",DecisionTreeClassifier(max_depth=5,class_weight="balanced",random_state=42))])
        }
        rows=[]
        for name,m in models.items():
            m.fit(Xtr,ytr); yp=m.predict(Xte)
            rows.append({"Algoritma":name,"ROC-AUC":roc_auc_score(yte,m.predict_proba(Xte)[:,1]),"Akurasi":accuracy_score(yte,yp),"Komponen PCA":m.named_steps["pca"].n_components_})
        st.dataframe(pd.DataFrame(rows).set_index("Algoritma").style.format({"ROC-AUC":"{:.4f}","Akurasi":"{:.2%}"}),use_container_width=True)
        st.subheader("Laporan klasifikasi")
        choice=st.selectbox("Pilih algoritma",list(models.keys()))
        yp=models[choice].predict(Xte)
        rep=classification_report(yte,yp,target_names=["Aman (0)","Risiko (1)"],output_dict=True,zero_division=0)
        st.dataframe(pd.DataFrame(rep).T.round(3),use_container_width=True)
        st.caption("Pemisahan data dilakukan sebelum imputasi, scaling, dan PCA agar statistik preprocessing tidak bocor dari data uji.")

# ---------------- PCA + KMEANS ----------------
with tabs[5]:
    st.header("PCA dan K-Means")
    st.caption("Mengikuti notebook Penerapan PCA: fitur numerik, standardisasi, ambang variansi kumulatif 80%, dan perbandingan silhouette K-Means.")
    excluded=[c for c in ["Sl_No","Customer Key"] if c in df.columns]
    num=df.drop(columns=excluded).select_dtypes(include=[np.number]).dropna()
    if num.shape[1] < 2 or len(num) < 4:
        st.error("PCA + K-Means membutuhkan minimal dua kolom numerik dan empat baris lengkap.")
    else:
        scaler=StandardScaler(); scaled=scaler.fit_transform(num)
        pca_all=PCA().fit(scaled)
        cum=np.cumsum(pca_all.explained_variance_ratio_)
        k=int(np.argmax(cum>=.80)+1) if np.any(cum>=.80) else len(cum)
        pca2=PCA(n_components=2); coords=pca2.fit_transform(scaled)
        reduced=PCA(n_components=k).fit_transform(scaled)
        km0=KMeans(n_clusters=3,random_state=42,n_init=10)
        cl0=km0.fit_predict(scaled)
        km1=KMeans(n_clusters=3,random_state=42,n_init=10)
        cl1=km1.fit_predict(reduced)
        s0=silhouette_score(scaled,cl0); s1=silhouette_score(reduced,cl1)
        a,b,c=st.columns(3)
        a.metric("Fitur numerik",num.shape[1]); b.metric("Komponen untuk ≥80%",k); c.metric("Variansi kumulatif",f"{cum[k-1]*100:.2f}%")
        d,e=st.columns(2); d.metric("Silhouette data asli",f"{s0:.4f}"); e.metric("Silhouette setelah PCA",f"{s1:.4f}")
        st.subheader("Scree plot variansi kumulatif")
        fig,ax=plt.subplots(figsize=(8,4))
        ax.plot(range(1,len(cum)+1),cum*100,marker="o")
        ax.axhline(80,color="red",linestyle="--",label="Target 80%")
        ax.set_xlabel("Komponen utama"); ax.set_ylabel("Variansi kumulatif (%)"); ax.legend(); ax.grid(alpha=.25)
        st.pyplot(fig); plt.close(fig)
        st.subheader("Elbow: data asli vs hasil PCA")
        max_clusters = min(10, len(num) - 1)
        cluster_range = range(2, max_clusters + 1)
        if max_clusters < 2:
            st.info("Elbow plot membutuhkan minimal tiga baris data.")
        else:
            original_inertia = []
            pca_inertia = []
            for cluster_count in cluster_range:
                original_model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
                reduced_model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
                original_model.fit(scaled)
                reduced_model.fit(reduced)
                original_inertia.append(original_model.inertia_)
                pca_inertia.append(reduced_model.inertia_)
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(list(cluster_range), original_inertia, marker="o", linewidth=2, label="Data asli")
            ax.plot(list(cluster_range), pca_inertia, marker="s", linewidth=2, label=f"Setelah PCA ({k} komponen)")
            ax.set_title("Perbandingan inertia untuk jumlah cluster")
            ax.set_xlabel("Jumlah cluster (k)")
            ax.set_ylabel("Inertia")
            ax.set_xticks(list(cluster_range))
            ax.grid(alpha=.25)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Nilai inertia yang lebih rendah menunjukkan cluster lebih rapat; gunakan titik siku sebagai referensi pemilihan k.")
        st.subheader("Proyeksi 2D PCA")
        fig,ax=plt.subplots(figsize=(8,5))
        scatter=ax.scatter(coords[:,0],coords[:,1],c=cl1,cmap="rainbow",alpha=.65,s=20)
        ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)")
        ax.set_title("Sebaran cluster pada proyeksi PCA 2D")
        fig.colorbar(scatter,ax=ax,label="Cluster")
        st.pyplot(fig); plt.close(fig)
        st.caption("Catatan: notebook asli menamai visualisasi sebagai klaster nasabah, tetapi dataset yang digunakan adalah California Housing. Di dashboard ini label disesuaikan menjadi cluster data housing.")
