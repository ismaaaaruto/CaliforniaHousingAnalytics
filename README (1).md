# California Housing Analytics

Dashboard ini mengintegrasikan empat notebook yang diberikan dan menambahkan modul eksplorasi/modeling:
1. California Housing Prices — eksplorasi data dan Random Forest Classifier.
2. Kebocoran Data — simulasi data leakage sebelum/sesudah pipeline.
3. Menerapkan Algoritma yang Cocok (Pekan 5) — Logistic Regression, KNN, Decision Tree dengan preprocessing dan PCA.
4. Penerapan PCA — PCA, variansi kumulatif, K-Means, silhouette score, dan elbow plot yang membandingkan data asli dengan hasil PCA.
5. Modul tambahan — perbandingan missing value sebelum/sesudah penanganan, rincian missing value per kolom, peta koordinat, modeling dengan pilihan classifier, dan distribusi kelas.

## Menjalankan di komputer

1. Install Python 3.10 atau lebih baru.
2. Ekstrak ZIP ini.
3. Buka terminal/CMD di folder project.
4. Jalankan:

```bash
python -m venv .venv
```

Aktifkan environment:
- Windows CMD: `.venv\\Scripts\\activate`
- Windows PowerShell: `.venv\\Scripts\\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install library dan jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
```

5. Browser akan membuka dashboard. Unggah `House.csv` melalui sidebar.

## Catatan penting
- Keempat file yang dikirim berupa notebook, tetapi dataset `House.csv` tidak termasuk dalam unggahan. Karena itu dashboard meminta CSV saat dijalankan.
- Kolom dataset yang diharapkan untuk modul Pekan 5: `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, dan `median_house_value`.
- Modul PCA + K-Means memakai semua kolom numerik yang lengkap.
- Notebook awal menggunakan Google Colab Drive. Bagian tersebut diganti dengan upload CSV agar aplikasi bisa berjalan lokal.
- Modul data leakage menggunakan data sintetis sesuai notebook aslinya.
- Pada tab Dataset, pilih metode imputasi untuk membandingkan jumlah missing value sebelum/sesudah. Peta ditampilkan jika tersedia kolom `latitude` dan `longitude`.
- Tab Modeling memungkinkan pemilihan target dan classifier. Target numerik dengan lebih dari 20 nilai unik otomatis dibagi menjadi dua kelas berdasarkan median.
- Pada notebook California Housing terdapat bagian eksperimen RandomForestRegressor pada target biner dan RandomizedSearchCV dengan estimator classifier serta scoring MSE. Bagian tersebut tidak ditampilkan sebagai hasil regresi terpisah di dashboard karena rancangan notebook tidak konsisten untuk interpretasi regresi. Modul utama Random Forest mempertahankan klasifikasi target harga dua kelas.
