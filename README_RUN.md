"""
====================================================================================
 CARA MENJALANKAN DASHBOARD EVALUASI MODEL MRI (NiceGUI)
====================================================================================

0. PERSIAPAN (cukup sekali)
   Buka Terminal / Command Prompt di folder ini:

       cd C:\Users\benta\Downloads\MRI_Dashboard

   Cek uv sudah ada:
       uv --version

   Kalau belum ada, install:  powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

   Dependensi TIDAK perlu di-install manual — uv akan mengunduh otomatis saat pertama
   kali dijalankan (~15 detik, hanya nicegui).


1. CARA UTAMA — STANDALONE (paling stabil & paling bagus tampilannya)
   ------------------------------------------------------------------
       uv run app.py

   atau eksplisit:
       uv run --with nicegui python app.py

   Browser akan terbuka otomatis di  →  http://localhost:8080
   (kalau tidak terbuka, buka manual alamat itu)

   Berhenti: tekan Ctrl+C di terminal.

   Catatan: `uv run` otomatis membuat virtualenv dan menginstal nicegui,
   sehingga tidak perlu pip install dan tidak merusak Python utama.
   Kalau ingin pakai pip biasa:
       pip install nicegui
       python app.py


2. DARI DALAM JUPYTER NOTEBOOK (ada dua pola)
   ------------------------------------------------------------------

   2A. Paling sederhana - jalankan skrip dari sebuah sel notebook

       Tambahkan 1 sel di akhir MRI_Brain_Tumor.ipynb:

           import subprocess, sys, os
           os.chdir(r"C:\Users\benta\Downloads\MRI_Dashboard")
           subprocess.Popen([sys.executable, "app.py"])   # app.py memuat nicegui sendiri

       atau kalau notebook sudah dikelola uv:

           !uv run --with nicegui app.py &

       Dashboard muncul sebagai tab browser baru di http://localhost:8080.

   2B. Menyisipkan kode UI langsung ke dalam sel notebook

       NiceGUI membutuhkan event loop sendiri (asyncio). Di dalam Jupyter,
       gunakan trik thread agar sel tidak memblokir kernel:

           # --- SEL 1 ---
           import threading, os
           os.chdir(r"C:\Users\benta\Downloads\MRI_Dashboard")
           from nicegui import ui, app   # app dipakai untuk mematikan server

           threading.Thread(
               target=lambda: ui.run(port=8080, reload=False, show=True),
               daemon=True,
           ).start()

           # --- SEL 2 : bangun UI (bisa dijalankan ulang berkali-kali) ---
           ui.label("Dashboard MRI - mode notebook")
           # salin isi bagian tab yang diinginkan dari app.py ke sini

           # --- SEL 3 : kalau mau mematikan server ---
           app.shutdown()

       PENTING: NiceGUI belum mendukung render inline di dalam output cell
       (belum ada dukungan _repr_mimebundle_ seperti ipywidgets). UI akan tampil
       di browser terpisah (tab sebelah). Untuk tampilan benar-benar inline di
       dalam output cell notebook, gunakan Gradio:

           # Gradio - tampil inline di output cell
           import gradio as gr
           demo = gr.Blocks()          # isi sama, komponen gr.*
           ...
           demo.launch(inline=True)    # <- tampil di dalam notebook
           # demo.launch(share=True)   # <- dapat link publik gratis 72 jam

       Kapan memilih apa:
         - Mau visual paling rapi & interaktif  -> NiceGUI  (cara 1 / 2A / 2B)
         - Harus tampil di dalam cell notebook  -> Gradio dengan inline=True
         - Mau dikirim link ke dosen            -> Gradio dengan share=True


3. MODE ONLINE (link publik, gratis)
   ------------------------------------------------------------------
   NiceGUI punya mode native/desktop & hosting sendiri, tetapi untuk link publik
   gratis paling cepat pakai Gradio (lihat 2B) atau:

       - Upload folder ini ke GitHub
       - Import ke Hugging Face Spaces (SDK: Docker) lalu jalankan: uv run app.py

   Untuk presentasi/sidang offline, tetap pakai cara 1 (localhost) — tidak butuh
   internet sama sekali karena semua gambar & angka sudah tersimpan lokal.


4. STRUKTUR FOLDER
   ------------------------------------------------------------------
   app.py                     aplikasi dashboard (single file)
   data.json                  semua metrik + history training hasil ekstraksi notebook
   01_eda_samples.png         sampel 4x4 citra MRI per kelas
   02_duplicate_pairs.png     bukti duplikasi (MD5 hash)
   03_augmentation.png        contoh hasil augmentasi
   04_training_curves*.png    kurva training/validasi (4 figure)
   05_confusion_matrix.png    confusion matrix kedua model
   06_gradcam_benar.png       Grad-CAM prediksi benar
   07_gradcam_salah.png       Grad-CAM prediksi salah (misclassified)

   Semua file PNG dan angka diambil LANGSUNG dari output MRI_Brain_Tumor.ipynb,
   jadi tidak ada satupun nilai yang dikarang.


5. TROUBLESHOOTING
   ------------------------------------------------------------------
   - Port 8080 dipakai aplikasi lain -> ubah baris terakhir app.py: ui.run(port=8081)
   - "uv not found"                  -> install uv (lihat bagian 0), atau pakai pip
   - Browser tidak terbuka otomatis  -> buka manual http://localhost:8080
   - Gambar tidak muncul             -> pastikan menjalankan app.py dari folder ini
                                       (NiceGUI menyajikan file relatif terhadap app.py)
"""
