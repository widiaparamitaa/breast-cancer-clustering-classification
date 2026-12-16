# Breast Cancer Analytics

## Menjalankan secara lokal (Python 3.12)
    cd breast_cancer_dashboard
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Buka http://localhost:8501. Jika model gagal dimuat, jalankan `python train.py`.

## Struktur
- app.py: dashboard
- core.py: split, K-Means, dan pipeline sesuai notebook
- train.py: membuat 5 file di model/
- data/dataset.csv: salinan scikit-learn (569 sampel, 8 fitur mean)
- assets/hero.svg: ilustrasi buatan sendiri, disimpan lokal

Dua varian "+ Cluster" tidak disimpan notebook, sehingga dilatih saat aplikasi dibuka (hanya data train).

## Deployment (Streamlit Community Cloud)
Unggah folder ini ke GitHub, buka share.streamlit.io, pilih repo dan app.py, lalu pilih Python 3.12.

Hanya untuk edukasi, bukan alat diagnosis medis.
