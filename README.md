# 🧠 Klasifikasi Citra MRI Tumor Otak — CNN Baseline vs DenseNet121

Dashboard evaluasi model *deep learning* dan demo prediksi *live* untuk klasifikasi citra MRI otak ke dalam **4 kelas** (*glioma*, *meningioma*, *notumor*, *pituitary*). Proyek ini membandingkan **CNN Baseline** yang dilatih dari awal dengan **DenseNet121 Transfer Learning (2 tahap)**, dilengkapi audit anti *data leakage*, analisis risiko klinis (*False Negative*), kurva ROC, visualisasi **Grad-CAM**, serta aplikasi web interaktif berbasis **NiceGUI**.

---

## Ringkasan Hasil Evaluasi (Test Set · 1.584 Citra)

| Metrik | CNN Baseline | DenseNet121 (Usulan) | Selisih |
| :--- | :---: | :---: | :---: |
| **Accuracy** | `0.9167` | `0.9116` | `-0.51 pp` |
| **Macro Precision** | `0.9184` | `0.9145` | `-0.39 pp` |
| **Macro Recall** | `0.9158` | `0.9103` | `-0.55 pp` |
| **Macro F1-Score** | `0.9154` | `0.9092` | `-0.62 pp` |
| **ROC-AUC (OvR)** | `0.9652` | **`0.9793`** | **`+0.0141`** |
| **False Negative Kritis (tumor → notumor)** | `53 kasus` | **`27 kasus`** | **`−49%`** |
| **Jumlah Parameter** | `583.204` | `7.041.604` | `12×` |
| **Waktu Inferensi (GPU)** | `2,63 ms/citra` | `19,00 ms/citra` | `7×` |

> **Mengapa DenseNet121 dipilih sebagai model usulan?**  
> Dalam konteks skrining/triase medis, melewatkan pasien tumor (*False Negative*: tumor terbaca `notumor`) jauh lebih fatal daripada salah alarm. Meskipun akurasi DenseNet121 lebih rendah `0,51 pp`, **ROC-AUC naik ke `0,9793`** dan **False Negative kritis turun hampir separuh (53 → 27 kasus, −49%)** sehingga 26 pasien tumor tambahan berhasil terdeteksi. Recall *pituitary* mencapai **`0,9925`** dengan **0 kasus** terbaca `notumor`.
>
> **Keterbatasan yang dicatat:** Recall *glioma* menurun dari `0,8238` (CNN) menjadi `0,7694` (DenseNet121) akibat kemiripan morfologis dengan *meningioma*, serta ukuran model lebih besar (`12×`) dan inferensi lebih lambat (`7×`).

![Confusion Matrix CNN Baseline vs DenseNet121](05_confusion_matrix.png)

---

## Dataset & Integritas Data (Anti *Data Leakage*)

| Pemeriksaan | Hasil |
| :--- | :--- |
| Total citra awal | **7.200** (Training 5.600 · Testing 1.600; seimbang 1.400 & 400 per kelas) |
| Audit duplikat (MD5 hash) | 340 baris dalam grup duplikat (153 citra unik) |
| Konflik label (*same image, different label*) | **0** |
| *Train–test overlap* | **0** (evaluasi bebas *data leakage*) |
| Duplikat intra-split dibuang | 187 citra → tersisa **7.013 citra bersih** |
| Pembagian data (*stratified 80:20*) | **4.343 Train / 1.086 Val / 1.584 Test** |
| Augmentasi (*on-the-fly*) | `RandomFlip` · `RandomRotation(0.05)` · `RandomZoom(0.10)` |

![Sampel Citra MRI per Kelas](01_eda_samples.png)

---

## Model & Arsitektur yang Digunakan

Semua model menerima input citra RGB berukuran **`224 × 224 × 3`**, *batch size* **`32`** (`136 step/epoch`), *loss function* **`SparseCategoricalCrossentropy`**, dan output **`Dense(4, activation='softmax')`**.

### 1. CNN Baseline — `best_cnn_baseline.keras` (`583.204` parameter)
- Dilatih dari awal (*from scratch*) dengan layer internal `Rescaling`.
- 4 blok ekstraksi fitur (`Conv2D + ReLU + MaxPooling2D`, total 7 layer `Conv2D`) → `GlobalAveragePooling2D` → `Dropout` → `Dense(4, softmax)`.
- Optimizer `Adam(lr=1e-3)`, maksimum 50 epoch, `EarlyStopping(patience=7)` → bobot terbaik di **epoch 47** (`val_loss = 0,1860`).

### 2. DenseNet121 Tahap 1 (*Feature Extraction*) — `best_densenet_stage1.keras`
- Menggunakan *backbone* `DenseNet121` pretrained ImageNet dengan layer internal `Lambda(densenet.preprocess_input)`.
- Seluruh *backbone* dibeku (*frozen*), hanya *classifier head* (`GlobalAveragePooling2D → Dropout → Dense(4, softmax)`) yang dilatih dengan `Adam(lr=1e-3)` → berhenti di **epoch 23/30** (`val_loss = 0,2873`).

### 3. DenseNet121 Tahap 2 (*Fine-Tuning* · Model Usulan) — `best_densenet_finetuned.keras` (`7.041.604` parameter)
- Membuka hanya blok **`conv5`** (mulai `conv5_block1_0_bn`) sambil menjaga **seluruh `BatchNormalization` tetap `trainable=False`** agar statistik ImageNet tidak rusak.
- Dilatih dengan `Adam(lr=1e-5)` + `ReduceLROnPlateau` → berhenti di **epoch 19/26** (`val_loss = 0,1623`).
- Peta aktivasi **Grad-CAM** diambil dari layer `relu` (`7 × 7 × 1024`) untuk DenseNet121 dan `conv2d_6` untuk CNN Baseline.

![Contoh Grad-CAM Prediksi Benar](06_gradcam_benar.png)

---

## Fitur Dashboard Interaktif (`app.py`)

Dibangun menggunakan **NiceGUI** + **Apache ECharts** dengan mode **Terang & Gelap**, animasi grafik saat *hover* maupun perpindahan tab, serta *lightbox* klik-untuk-perbesar pada seluruh gambar.

| Tab | Isi & Fitur |
| :--- | :--- |
| **1. Ringkasan** | 5 KPI utama, tabel perbandingan kuantitatif, justifikasi pemilihan model usulan, dan **Confusion Matrix Interaktif** (bisa beralih ke gambar output notebook). |
| **2. Dataset & EDA** | KPI audit MD5, grafik batang distribusi kelas interaktif, ringkasan integritas data, sampel 4×4 per kelas, hasil augmentasi, dan pasangan duplikat. |
| **3. Arsitektur & Training** | Ringkasan lapisan arsitektur CNN vs DenseNet121, tabel hyperparameter lengkap, kurva **Akurasi & Loss** interaktif dengan *zoom slider* + pin *best epoch*, dan catatan strategi pelatihan. |
| **4. ROC & Risiko Klinis** | **Kurva ROC (OvR)** + titik operasi `(FPR, TPR)` aktual, grafik **Sensitivitas vs Spesifisitas**, **Recall per Kelas Tumor** (dengan ambang 90%), cincin **Total False Negative (−49%)**, tabel detail per kelas, dan keterbatasan model. |
| **5. Grad-CAM** | Inspeksi visual Grad-CAM untuk contoh prediksi **benar** dan **salah (*misclassified*)**. |
| **6. Uji Prediksi** | **Demo Live:** unggah 1 citra MRI (`.jpg/.png/.bmp/.webp`) → memilih model `.keras` & *preprocessing* otomatis → menampilkan **kelas prediksi**, **confidence score (grafik probabilitas 4 kelas)**, status triase klinis, dan **Grad-CAM Live** (*Citra Input*, *Heatmap*, *Overlay*). |

---

## Cara Menjalankan dari Awal

### Prasyarat
- **Python 3.11** (direkomendasikan agar kompatibel penuh dengan TensorFlow di Windows/Linux/macOS).
- *(Opsional)* **[uv](https://docs.astral.sh/uv/)** untuk manajemen environment cepat.

### 1. Clone Repository
```bash
git clone https://github.com/<USERNAME_ANDA>/DEEP-LEARNING-KELOMPOK-4.git
cd DEEP-LEARNING-KELOMPOK-4
```

### 2. Instalasi & Jalankan — Mode Lengkap (Dashboard + Uji Prediksi Live & Grad-CAM)

**Opsi A — Menggunakan `venv` + `pip` (Windows PowerShell):**
```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

**Opsi A — macOS / Linux:**
```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install -r requirements.txt
python app.py
```

**Opsi B — Menggunakan `uv` (otomatis & cepat):**
```powershell
uv venv .venv311 --python 3.11
uv pip install --python .venv311 -r requirements.txt
.\.venv311\Scripts\python.exe app.py
```

### 3. Mode Ringan (Hanya Visualisasi Dashboard, Tanpa TensorFlow)
```powershell
uv run --with nicegui app.py
```

### 4. Akses Dashboard
- Browser otomatis terbuka di **`http://localhost:8080`**.
- Tekan **`Ctrl + C`** di terminal untuk menghentikan server.
- Jika port `8080` sedang dipakai aplikasi lain, jalankan pada port berbeda:
  ```powershell
  $env:MRI_PORT="8081"; .\.venv311\Scripts\python.exe app.py
  ```
- Pastikan file checkpoint `.keras` (`best_densenet_finetuned.keras`, `best_densenet_stage1.keras`, `best_cnn_baseline.keras`) berada di folder utama proyek (atau di subfolder `models/`) agar tab **Uji Prediksi** otomatis mendeteksi modelnya.

---

## Struktur Proyek

```text
DEEP-LEARNING-KELOMPOK-4/
├── app.py                          # Aplikasi dashboard interaktif (NiceGUI + ECharts)
├── inference.py                    # Engine inferensi TensorFlow/Keras & Grad-CAM live
├── data.json                       # Metrik evaluasi & histori pelatihan dari notebook
├── requirements.txt                # Daftar dependensi Python
├── MRI_Visualisasi_Dashboard.ipynb # Notebook visualisasi & evaluasi lengkap
├── best_densenet_finetuned.keras   # Model usulan: DenseNet121 Fine-Tuned (conv5)
├── best_densenet_stage1.keras      # Model DenseNet121 Tahap 1 (Feature Extraction)
├── best_cnn_baseline.keras         # Model pembanding: CNN Baseline
├── 01_eda_samples.png              # Sampel citra MRI 4×4 per kelas
├── 02_duplicate_pairs.png          # Contoh pasangan duplikat (MD5 hash)
├── 03_augmentation.png             # Contoh hasil augmentasi data
├── 04_training_curves*.png         # Kurva akurasi & loss pelatihan
├── 05_confusion_matrix.png         # Confusion matrix CNN vs DenseNet121
├── 06_gradcam_benar.png            # Visualisasi Grad-CAM prediksi benar
└── 07_gradcam_salah.png            # Visualisasi Grad-CAM prediksi salah
```

---

## Catatan Klinis
Dashboard dan model ini dibuat untuk tujuan **akademik dan penelitian (Tugas Besar)**. Prediksi model dan peta aktivasi Grad-CAM berfungsi sebagai alat bantu inspeksi/skrining awal dan **bukan pengganti diagnosis dokter spesialis radiologi**.
