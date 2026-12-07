"""
====================================================================================
 DASHBOARD TUGAS BESAR — Klasifikasi Citra MRI Tumor Otak (CNN vs DenseNet121)
 Dibangun dengan NiceGUI (alternatif Streamlit yang lebih modern & interaktif)
 Semua angka & gambar diambil langsung dari eksekusi MRI_Brain_Tumor.ipynb
====================================================================================
 Cara jalankan standalone :  uv run app.py     →  http://localhost:8080
 Mode prediksi live (.keras):
   uv run --with nicegui --with tensorflow --with pillow --with numpy app.py
"""

import asyncio
import base64
import csv
import io
import json
import os
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from nicegui import app, run, ui
from nicegui.events import UploadEventArguments

from inference import check_environment, image_meta_fallback, predict_and_gradcam

# ------------------------------------------------------------------ data & static assets
BASE_DIR = Path(__file__).resolve().parent
app.add_static_files("/assets", BASE_DIR)

D = json.load(open(BASE_DIR / "data.json", encoding="utf-8"))
DS, MODELS = D["dataset"], D["models"]
PC, KL, HIST = D["per_class"], D["klinis"], D["history"]
BASE, DN = MODELS[0], MODELS[1]
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

# Confusion matrix persis dari output 05_confusion_matrix.png (baris = aktual, kolom = prediksi)
CM = {
    "baseline": [
        [318, 28, 37, 3],
        [14, 352, 15, 17],
        [0, 4, 396, 0],
        [6, 7, 1, 386],
    ],
    "densenet": [
        [297, 61, 19, 9],
        [13, 353, 8, 24],
        [0, 3, 397, 0],
        [0, 3, 0, 397],
    ],
}

ROC_EXPORT_SNIPPET = """# Tambahkan 1 sel ini di akhir MRI_Brain_Tumor.ipynb untuk mengekspor kurva ROC mentah ke data.json
import json
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
roc_out = {}
for key, probs in [("baseline", y_prob_cnn), ("densenet", y_prob_densenet)]:
    roc_out[key] = {}
    for i, cls in enumerate(["glioma", "meningioma", "notumor", "pituitary"]):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        step = max(1, len(fpr) // 60)
        roc_out[key][cls] = {
            "fpr": [round(float(x), 4) for x in fpr[::step]] + [1.0],
            "tpr": [round(float(y), 4) for y in tpr[::step]] + [1.0],
            "auc": round(float(auc(fpr, tpr)), 4),
        }

with open("data.json", "r+", encoding="utf-8") as f:
    d = json.load(f)
    d["roc"] = roc_out
    f.seek(0); json.dump(d, f, indent=1); f.truncate()"""

# ------------------------------------------------------------------ palet Apple HIG
NAV_BLUE = "#1D4ED8"
DENSENET_COLOR = "#0D9488"       # DenseNet121 (model usulan)
TEAL = "#0D9488"       # Spesifisitas / aksen medis sekunder
CNN_COLOR = "#64748B"       # CNN Baseline (pembanding)
GREEN = "#248A3D"
AMBER = "#FF9500"
RED = "#FF3B30"
MUTED = "#64748B"      # sumbu & label sekunder (kontras baik di terang & gelap)
GRID = "rgba(100, 116, 139, 0.16)"
FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI Variable", "Segoe UI", system-ui, sans-serif'

ui.add_css(f"""
:root {{
  --bg: #F8FAFC;
  --bg-glow: none;
  --surface: #FFFFFF;
  --surface-2: #F1F5F9;
  --nav-bg: rgba(255, 255, 255, 0.86);
  --seg-track: #E2E9F3;
  --seg-active: #FFFFFF;
  --border: rgba(15, 23, 42, 0.09);
  --hairline: rgba(15, 23, 42, 0.08);
  --shadow: 0 1px 2px rgba(15, 23, 42, 0.05), 0 8px 24px rgba(15, 23, 42, 0.06);
  --shadow-hover: 0 4px 14px rgba(15, 23, 42, 0.08), 0 14px 32px rgba(0, 113, 227, 0.08);
  --text: #0F172A;
  --text-2: #475569;
  --text-3: #64748B;
  --accent: {NAV_BLUE};
  --accent-soft: rgba(29, 78, 216, 0.10);
  --green: #15803D;
  --green-soft: rgba(22, 163, 74, 0.13);
  --red: #C92A2A;
  --red-soft: rgba(239, 68, 68, 0.09);
  --amber: #B45309;
  --amber-soft: rgba(245, 158, 11, 0.13);
  --kpi-blue-bg: linear-gradient(180deg, #F5F9FF 0%, #FFFFFF 100%);
  --kpi-blue-bd: rgba(0, 113, 227, 0.24);
  --kpi-green-bg: linear-gradient(180deg, #F1FBF5 0%, #FFFFFF 100%);
  --kpi-green-bd: rgba(22, 163, 74, 0.24);
  --radius: 20px;
}}
body.body--dark {{
  --bg: #000000;
  --bg-glow: none;
  --surface: #1C1C1E;
  --surface-2: #2C2C2E;
  --nav-bg: rgba(28, 28, 30, 0.80);
  --seg-track: rgba(118, 118, 128, 0.24);
  --seg-active: #48484A;
  --border: rgba(255, 255, 255, 0.09);
  --hairline: rgba(255, 255, 255, 0.10);
  --shadow: none;
  --shadow-hover: 0 8px 28px rgba(0, 0, 0, 0.45);
  --text: #F5F5F7;
  --text-2: #A1A1A6;
  --text-3: #86868B;
  --accent: #0A84FF;
  --accent-soft: rgba(10, 132, 255, 0.16);
  --green: #30D158;
  --green-soft: rgba(48, 209, 88, 0.16);
  --red: #FF6961;
  --red-soft: rgba(255, 69, 58, 0.13);
  --amber: #FFB340;
  --amber-soft: rgba(255, 159, 10, 0.13);
  --kpi-blue-bg: linear-gradient(180deg, rgba(10, 132, 255, 0.12) 0%, #1C1C1E 100%);
  --kpi-blue-bd: rgba(10, 132, 255, 0.30);
  --kpi-green-bg: linear-gradient(180deg, rgba(48, 209, 88, 0.11) 0%, #1C1C1E 100%);
  --kpi-green-bd: rgba(48, 209, 88, 0.28);
}}

body {{
  background: var(--bg-glow), var(--bg) !important;
  background-attachment: fixed !important;
  color: var(--text);
  font-family: {FONT};
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}}

/* ---------- Apple entrance & hover motion ---------- */
@keyframes appleRise {{
  from {{ opacity: 0; transform: translateY(14px) scale(0.992); }}
  to   {{ opacity: 1; transform: translateY(0) scale(1); }}
}}
.enter-anim > * {{
  animation: appleRise 0.52s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.enter-anim > *:nth-child(2) {{ animation-delay: 0.05s; }}
.enter-anim > *:nth-child(3) {{ animation-delay: 0.10s; }}
.enter-anim > *:nth-child(4) {{ animation-delay: 0.15s; }}
.enter-anim > *:nth-child(5) {{ animation-delay: 0.20s; }}
.enter-anim > *:nth-child(6) {{ animation-delay: 0.25s; }}

/* ---------- translucent glass navbar ---------- */
.apple-nav {{
  background: var(--nav-bg) !important;
  backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px);
  border-bottom: 1px solid var(--hairline);
  color: var(--text) !important;
  padding: 0 !important;
}}
.nav-inner {{
  max-width: 1120px;
  width: 100%;
  height: 56px;
  margin: 0 auto;
  padding: 0 24px;
}}
.brand {{
  font-size: 15px;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: var(--text);
  white-space: nowrap;
}}
.nav-tabs .q-tab {{
  min-height: 56px;
  padding: 0 12px;
  color: var(--text-2);
  transition: color .18s ease;
}}
.nav-tabs .q-tab:hover {{ color: var(--text); }}
.nav-tabs .q-tab--active {{ color: var(--accent) !important; }}
.nav-tabs .q-tab__label {{
  font-size: 13px;
  font-weight: 500;
  letter-spacing: -0.005em;
}}
.nav-tabs .q-tab--active .q-tab__label {{ font-weight: 600; }}
.nav-tabs .q-tab__indicator {{
  height: 2.5px;
  background: var(--accent);
  border-radius: 2px;
}}
.nav-menu.q-btn {{ display: none; }}
@media (max-width: 930px) {{
  .nav-tabs {{ display: none !important; }}
  .nav-menu.q-btn {{ display: inline-flex; margin-left: auto; }}
}}
.apple-nav .theme-btn.q-btn {{
  color: var(--text-2) !important;
  transition: background .18s ease, color .18s ease, transform .18s ease;
}}
.apple-nav .theme-btn.q-btn:hover {{
  color: var(--text) !important;
  background: var(--seg-track) !important;
  transform: scale(1.06);
}}

/* ---------- page container & layout ---------- */
.page {{
  max-width: 1120px;
  width: 100%;
  margin: 0 auto;
  padding: 36px 24px 20px;
}}
.q-tab-panels {{ background: transparent !important; }}
.q-tab-panel {{ padding: 0 !important; }}
.stack {{ display: flex; flex-direction: column; gap: 20px; width: 100%; }}

.hero {{
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
  padding-bottom: 4px;
}}
.hero-title {{
  font-size: 28px;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.15;
  color: var(--text);
}}
.hero-sub {{
  font-size: 14.5px;
  color: var(--text-2);
  margin-top: 4px;
  line-height: 1.45;
}}
.legend-inline {{
  display: flex;
  align-items: center;
  gap: 18px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--text-2);
  padding-bottom: 4px;
}}
.legend-item {{ display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }}
.dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}

.grid-2, .grid-3, .grid-5 {{ display: grid; gap: 16px; width: 100%; align-items: stretch; }}
.grid-2 > *, .grid-3 > *, .grid-5 > * {{ min-width: 0; }}
.grid-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.grid-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.grid-5 {{ grid-template-columns: repeat(5, minmax(0, 1fr)); }}
@media (max-width: 1024px) {{ .grid-5 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }} }}
@media (max-width: 820px) {{
  .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
  .grid-5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}

/* ---------- cards ---------- */
.card {{
  background: var(--surface) !important;
  border: 1px solid var(--border);
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow) !important;
  padding: 24px 26px !important;
  gap: 16px !important;
  width: 100%;
  min-width: 0;
  height: 100%;
  overflow: hidden;
  transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1),
              box-shadow 0.25s ease,
              border-color 0.25s ease;
}}
.card:hover {{
  box-shadow: var(--shadow-hover) !important;
  border-color: color-mix(in srgb, var(--accent) 22%, var(--border));
}}
.card-head-row {{
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  width: 100%;
  flex-wrap: wrap;
}}
.card-title {{
  font-size: 16.5px;
  font-weight: 600;
  letter-spacing: -0.015em;
  line-height: 1.25;
  color: var(--text);
}}
.card-sub {{
  font-size: 13px;
  color: var(--text-2);
  line-height: 1.4;
}}
.card-body {{
  width: 100%;
  min-width: 0;
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 14px;
}}

/* ---------- KPI cards ---------- */
.kpi {{
  padding: 18px 20px !important;
  gap: 6px !important;
  border-radius: 18px !important;
}}
.kpi:hover {{ transform: translateY(-2px); }}
.kpi-blue {{ background: var(--kpi-blue-bg) !important; border-color: var(--kpi-blue-bd) !important; }}
.kpi-green {{ background: var(--kpi-green-bg) !important; border-color: var(--kpi-green-bd) !important; }}
.kpi-label {{
  font-size: 12px;
  font-weight: 500;
  color: var(--text-2);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.kpi-val {{
  font-size: 26px;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.15;
  color: var(--text);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  margin-top: 4px;
}}
.kpi-sub {{
  font-size: 12px;
  color: var(--text-3);
  line-height: 1.35;
}}
.pill {{
  display: inline-flex;
  align-items: center;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}}
.pill-blue  {{ background: var(--accent-soft); color: var(--accent); }}
.pill-green {{ background: var(--green-soft);  color: var(--green); }}
.pill-red   {{ background: var(--red-soft);    color: var(--red); }}
.pill-amber {{ background: var(--amber-soft);  color: var(--amber); }}
.pill-gray  {{ background: var(--seg-track);   color: var(--text-2); }}

/* ---------- architecture flow ---------- */
.arch-flow {{
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
}}
.arch-step {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 14px;
  border-radius: 12px;
  background: color-mix(in srgb, var(--model-color) 17%, var(--surface-2));
  border: 1px solid color-mix(in srgb, var(--model-color) 36%, var(--border));
  transition: border-color .18s ease, transform .18s ease;
}}
.arch-step:hover {{
  border-color: color-mix(in srgb, var(--model-color) 64%, var(--border));
  transform: translateX(2px);
}}
.arch-name {{ font-size: 13px; font-weight: 600; color: var(--text); }}
.arch-meta {{ font-size: 12px; color: var(--text-2); font-variant-numeric: tabular-nums; text-align: right; }}

/* ---------- structured rows & inset banners ---------- */
.kv-list {{ display: flex; flex-direction: column; width: 100%; }}
.kv-row {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 16px;
  padding: 11px 4px;
  border-bottom: 1px solid var(--hairline);
  border-radius: 6px;
  transition: background 0.18s ease;
}}
.kv-row:hover {{ background: var(--surface-2); }}
.kv-row:first-child {{ padding-top: 4px; }}
.kv-row:last-child {{ border-bottom: none; padding-bottom: 4px; }}
.kv-k {{ font-size: 13.5px; color: var(--text-2); }}
.kv-v {{ font-size: 13.5px; font-weight: 600; color: var(--text); font-variant-numeric: tabular-nums; text-align: right; }}

.point-row {{
  padding: 11px 6px;
  border-bottom: 1px solid var(--hairline);
  border-radius: 8px;
  transition: background 0.18s ease;
}}
.point-row:hover {{ background: var(--surface-2); }}
.point-row:first-child {{ padding-top: 2px; }}
.point-row:last-child {{ border-bottom: none; padding-bottom: 2px; }}
.point-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}}
.point-title {{ font-size: 13.5px; font-weight: 600; color: var(--text); }}
.point-metric {{ font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--text-2); }}
.point-metric.good {{ color: var(--accent); }}
.point-metric.pos  {{ color: var(--green); }}
.point-desc {{ font-size: 13px; color: var(--text-2); line-height: 1.5; margin-top: 2px; }}

.inset {{
  border-radius: 14px;
  padding: 14px 18px;
  background: var(--surface-2);
  font-size: 13.5px;
  line-height: 1.55;
  color: var(--text);
}}
.inset-blue  {{ background: var(--accent-soft); }}
.inset-green {{ background: var(--green-soft); }}
.inset-red   {{ background: var(--red-soft); }}
.inset-amber {{ background: var(--amber-soft); }}
.inset-tag {{
  font-size: 12px;
  font-weight: 600;
  letter-spacing: -0.005em;
  margin-bottom: 4px;
}}
.inset-blue  .inset-tag {{ color: var(--accent); }}
.inset-green .inset-tag {{ color: var(--green); }}
.inset-red   .inset-tag {{ color: var(--red); }}
.inset-amber .inset-tag {{ color: var(--amber); }}
.inset-text {{ font-size: 13.5px; color: var(--text); line-height: 1.55; }}
.inset-muted {{ font-size: 13px; color: var(--text-2); line-height: 1.55; }}

.stage-box {{
  background: var(--surface-2);
  border-radius: 14px;
  padding: 16px 18px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  height: 100%;
  transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), background 0.2s ease;
}}
.stage-box:hover {{ transform: translateY(-2px); }}
.stage-eyebrow {{ font-size: 11.5px; font-weight: 600; color: var(--text-3); }}
.stage-title {{ font-size: 14.5px; font-weight: 600; color: var(--text); letter-spacing: -0.01em; }}
.stage-desc {{ font-size: 13px; color: var(--text-2); line-height: 1.5; }}
.stage-stat {{
  margin-top: auto;
  padding-top: 8px;
  border-top: 1px solid var(--hairline);
  font-size: 12.5px;
  font-weight: 600;
  color: var(--text);
  font-variant-numeric: tabular-nums;
}}

/* ---------- native <img> figures + click-to-zoom ---------- */
.figure {{
  position: relative;
  width: 100%;
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 14px;
  overflow: hidden;
  background: #FFFFFF;
  cursor: zoom-in;
  padding: 6px;
}}
body.body--dark .figure {{
  padding: 12px;
  border: 1px solid var(--border);
}}
.fig-img {{
  width: 100%;
  height: auto;
  display: block;
  border-radius: 8px;
  transition: transform 0.32s cubic-bezier(0.22, 1, 0.36, 1);
}}
.figure:hover .fig-img {{ transform: scale(1.012); }}
.zoom-hint {{
  position: absolute;
  right: 12px;
  bottom: 12px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 500;
  color: #FFFFFF;
  background: rgba(29, 29, 31, 0.72);
  backdrop-filter: blur(8px);
  opacity: 0;
  transform: translateY(4px);
  transition: opacity 0.2s ease, transform 0.2s ease;
  pointer-events: none;
}}
.figure:hover .zoom-hint {{ opacity: 1; transform: translateY(0); }}

.lightbox-card {{
  background: var(--surface) !important;
  border-radius: 20px !important;
  border: 1px solid var(--border);
  padding: 18px 22px 22px !important;
  max-width: 92vw !important;
  width: 1040px;
}}
.lightbox-img {{
  width: 100%;
  max-height: 78vh;
  object-fit: contain;
  display: block;
  border-radius: 12px;
  background: #FFFFFF;
  padding: 8px;
}}

/* ---------- upload & live prediction ---------- */
.apple-upload {{
  width: 100% !important;
  max-width: 100% !important;
  background: var(--surface-2) !important;
  border: 1.5px dashed var(--hairline) !important;
  border-radius: 14px !important;
  box-shadow: none !important;
}}
.apple-upload .q-uploader__header {{
  background: transparent !important;
  color: var(--text) !important;
  padding: 10px 14px !important;
}}
.apple-upload .q-uploader__title {{ font-size: 13px; font-weight: 600; color: var(--text); }}
.apple-upload .q-uploader__subtitle {{ font-size: 11.5px; color: var(--text-3); }}
.apple-upload .q-uploader__list {{ min-height: 44px; padding: 6px 12px 10px; }}

.preview-box {{
  width: 100%;
  min-height: 220px;
  border-radius: 14px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 14px;
  gap: 8px;
  overflow: hidden;
}}
.preview-img {{
  max-height: 280px;
  max-width: 100%;
  border-radius: 10px;
  object-fit: contain;
  cursor: zoom-in;
  display: block;
  transition: transform 0.25s ease;
}}
.preview-img:hover {{ transform: scale(1.015); }}

.code-block {{
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  line-height: 1.55;
  color: var(--text);
  width: 100%;
  max-width: 100%;
  box-sizing: border-box;
  overflow-x: auto;
  white-space: pre;
  margin: 0;
}}
.code-dialog {{
  background: var(--surface) !important;
  border-radius: 20px !important;
  border: 1px solid var(--border);
  padding: 22px 24px !important;
  width: 760px;
  max-width: 92vw !important;
  max-height: 86vh !important;
  overflow: hidden;
}}
.code-dialog .code-block {{
  max-height: 56vh;
  overflow: auto;
}}

.pred-big {{
  font-size: 32px;
  font-weight: 700;
  letter-spacing: -0.03em;
  line-height: 1.1;
  color: var(--text);
}}

/* ---------- Apple segmented control ---------- */
.apple-seg {{
  background: var(--seg-track) !important;
  padding: 3px !important;
  border-radius: 11px !important;
  box-shadow: none !important;
}}
.apple-seg .q-btn {{
  background: transparent !important;
  color: var(--text-2) !important;
  border-radius: 8px !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  text-transform: none !important;
  min-height: 32px !important;
  padding: 4px 16px !important;
  transition: all .2s cubic-bezier(0.22, 1, 0.36, 1);
}}
.apple-seg .q-btn::before {{ box-shadow: none !important; }}
.apple-seg .q-btn.bg-primary {{
  background: var(--seg-active) !important;
  color: var(--text) !important;
  font-weight: 600 !important;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12), 0 0.5px 1px rgba(0, 0, 0, 0.06) !important;
}}

/* ---------- tables ---------- */
.q-table__card {{ background: transparent !important; box-shadow: none !important; color: var(--text) !important; }}
.q-table thead tr {{ height: 40px !important; }}
.q-table th {{
  font-size: 11.5px !important;
  font-weight: 600 !important;
  color: var(--text-2) !important;
  background: var(--surface-2) !important;
  border-bottom: 1px solid var(--hairline) !important;
  padding: 9px 12px !important;
}}
.q-table th:first-child {{ border-radius: 10px 0 0 10px; }}
.q-table th:last-child  {{ border-radius: 0 10px 10px 0; }}
.model-cnn {{ --model-color: {CNN_COLOR}; }}
.model-densenet {{ --model-color: {DENSENET_COLOR}; }}
.q-table :is(th, td):is(.model-cnn, .model-densenet),
.arch-model .q-table :is(th, td) {{
  background: color-mix(in srgb, var(--model-color) 17%, var(--surface-2)) !important;
}}
.q-table tbody tr:hover td:is(.model-cnn, .model-densenet),
.arch-model .q-table tbody tr:hover td {{
  background: color-mix(in srgb, var(--model-color) 26%, var(--surface-2)) !important;
}}
.q-table th.model-cnn::before, .q-table th.model-densenet::before {{
  content: "";
  display: inline-block;
  width: 8px;
  height: 8px;
  margin-right: 6px;
  border-radius: 50%;
  background: var(--model-color);
}}
.arch-model {{
  border-top: 3px solid var(--model-color) !important;
}}
.insight-carousel {{
  background: var(--surface-2);
  color: var(--text);
}}
.insight-carousel .q-carousel__slide {{ padding: 20px; }}
.insight-carousel .q-carousel__navigation-icon--active {{ color: var(--accent); }}
.q-table td {{
  font-size: 13.5px !important;
  font-variant-numeric: tabular-nums;
  border-bottom: 1px solid var(--hairline) !important;
  padding: 11px 12px !important;
  color: var(--text);
  transition: background 0.15s ease;
}}
.q-table tbody tr:last-child td {{ border-bottom: none !important; }}
.q-table tbody tr:hover td {{ background: var(--surface-2); }}
.val-strong {{ font-weight: 700; color: var(--accent); }}
.val-muted  {{ color: var(--text-2); }}

.footer {{
  text-align: center;
  color: var(--text-3);
  font-size: 12px;
  padding: 32px 0 40px;
}}
""", shared=True)


# ------------------------------------------------------------------ konfigurasi grafik & utilitas
AXIS = {
    "axisLine": {"show": False},
    "axisTick": {"show": False},
    "axisLabel": {"color": MUTED, "fontSize": 11.5},
    "splitLine": {"lineStyle": {"color": GRID, "type": "dashed"}},
    "nameTextStyle": {"color": MUTED, "fontSize": 11.5},
}
TOOLTIP = {
    "backgroundColor": "rgba(28, 28, 30, 0.94)",
    "borderWidth": 0,
    "padding": [10, 14],
    "transitionDuration": 0.22,
    "textStyle": {"color": "#F5F5F7", "fontSize": 12.5, "fontFamily": FONT},
    "extraCssText": "border-radius:12px; box-shadow:0 8px 24px rgba(0,0,0,0.22); backdrop-filter:blur(12px);",
}


def chart_opt(**opt):
    base = {
        "backgroundColor": "transparent",
        "animation": True,
        "animationDuration": 950,
        "animationEasing": "cubicOut",
        "animationDurationUpdate": 550,
        "animationEasingUpdate": "cubicInOut",
        "stateAnimation": {"duration": 260, "easing": "cubicOut"},
        "textStyle": {"fontFamily": FONT, "color": MUTED},
        "tooltip": {**TOOLTIP, "trigger": "axis"},
        "legend": {
            "bottom": 0, "icon": "circle", "itemWidth": 8, "itemHeight": 8,
            "itemGap": 18, "textStyle": {"color": MUTED, "fontSize": 12},
        },
        "grid": {"left": 48, "right": 16, "top": 24, "bottom": 52},
    }
    base.update(opt)
    return base


def cm_operating_stats(matrix):
    """Hitung TP, FP, FN, TN, TPR (Sensitivitas), FPR, dan Spesifisitas per kelas dari Confusion Matrix."""
    total = sum(sum(r) for r in matrix)
    stats = {}
    for i, cls in enumerate(CLASSES):
        tp = matrix[i][i]
        fn = sum(matrix[i]) - tp
        fp = sum(matrix[r][i] for r in range(len(CLASSES))) - tp
        tn = total - tp - fn - fp
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        stats[cls] = {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "spec": round(1.0 - fpr, 4),
        }
    return stats


OP_BASE = cm_operating_stats(CM["baseline"])
OP_DN = cm_operating_stats(CM["densenet"])


def _iso_auc_curve(target_auc: float, n: int = 45) -> list[list[float]]:
    """Kurva referensi mulus y = x^alpha dengan integral tepat = target_auc."""
    alpha = (1.0 / target_auc) - 1.0
    xs = [0.0] + [round((i / n) ** 2.2, 4) for i in range(1, n)] + [1.0]
    return [[x, round(x ** alpha, 4)] for x in xs]


def roc_chart_opt():
    """Kurva ROC (OvR): pakai data mentah D['roc'] jika tersedia, atau kurva Macro-AUC + titik operasi aktual."""
    raw_roc = D.get("roc")
    if isinstance(raw_roc, dict) and "densenet" in raw_roc:
        cls_colors = {"glioma": RED, "meningioma": AMBER, "notumor": GREEN, "pituitary": "#7C3AED"}
        series = [
            {
                "name": "Acak (AUC 0,50)", "type": "line", "symbol": "none", "silent": True,
                "data": [[0, 0], [1, 1]],
                "lineStyle": {"width": 1.2, "color": "rgba(134,134,139,0.45)", "type": "dashed"},
            }
        ]
        for cls in CLASSES:
            item = raw_roc["densenet"].get(cls)
            if not item:
                continue
            pts = [[x, y] for x, y in zip(item["fpr"], item["tpr"])]
            series.append({
                "name": f"{cls.capitalize()} (AUC {item['auc']:.4f})",
                "type": "line", "smooth": 0.15, "showSymbol": False, "symbolSize": 7,
                "data": pts,
                "lineStyle": {"width": 2.4, "color": cls_colors[cls]},
                "itemStyle": {"color": cls_colors[cls]},
                "emphasis": {"focus": "series"},
            })
        return chart_opt(
            animationDuration=1150,
            tooltip={**TOOLTIP, "trigger": "item", "formatter": "{a}<br/>FPR: {c0} · TPR: {c1}"},
            grid={"left": 50, "right": 18, "top": 22, "bottom": 68},
            xAxis={**AXIS, "type": "value", "min": 0, "max": 1, "name": "False Positive Rate (FPR)",
                   "nameLocation": "middle", "nameGap": 24},
            yAxis={**AXIS, "type": "value", "min": 0, "max": 1, "name": "True Positive Rate (TPR)",
                   "nameLocation": "middle", "nameGap": 34},
            series=series,
        )

    # Mode standar: kurva referensi tepat sesuai Macro-AUC terverifikasi + titik (FPR, TPR) aktual test set
    dn_pts = [
        {"value": [OP_DN[c]["fpr"], OP_DN[c]["tpr"]], "name": c.capitalize(),
         "spec": OP_DN[c]["spec"], "fp": OP_DN[c]["fp"], "fn": OP_DN[c]["fn"]}
        for c in CLASSES
    ]
    base_pts = [
        {"value": [OP_BASE[c]["fpr"], OP_BASE[c]["tpr"]], "name": c.capitalize(),
         "spec": OP_BASE[c]["spec"], "fp": OP_BASE[c]["fp"], "fn": OP_BASE[c]["fn"]}
        for c in CLASSES
    ]
    pt_fmt = (
        "(p) => {"
        "  if (p.seriesType === 'scatter') {"
        "    const d = p.data;"
        "    return `<div style='font-weight:600;margin-bottom:4px'>${p.seriesName} · ${d.name}</div>"
        "      <div>TPR (Recall): <strong>${(d.value[1]*100).toFixed(2)}%</strong></div>"
        "      <div>FPR: <strong>${(d.value[0]*100).toFixed(2)}%</strong> · Spesifisitas: <strong>${(d.spec*100).toFixed(2)}%</strong></div>"
        "      <div style='color:#A1A1A6;margin-top:4px;font-size:11.5px'>FP: ${d.fp} · FN: ${d.fn} citra</div>`;"
        "  }"
        "  return `<div style='font-weight:600'>${p.seriesName}</div>"
        "    <div style='color:#D1D1D6'>FPR: ${Number(p.value[0]).toFixed(3)} · TPR: ${Number(p.value[1]).toFixed(3)}</div>`;"
        "}"
    )

    return chart_opt(
        animationDuration=1150,
        tooltip={**TOOLTIP, "trigger": "item", ":formatter": pt_fmt},
        legend={
            "bottom": 0, "icon": "circle", "itemWidth": 8, "itemHeight": 8,
            "itemGap": 14, "textStyle": {"color": MUTED, "fontSize": 11.5},
            "data": [
                f"CNN (AUC {BASE['auc']:.4f})",
                f"DenseNet121 (AUC {DN['auc']:.4f})",
                "Titik Operasi CNN",
                "Titik Operasi DenseNet",
            ],
        },
        grid={"left": 52, "right": 18, "top": 18, "bottom": 96},
        xAxis={**AXIS, "type": "value", "min": 0, "max": 1, "name": "False Positive Rate (FPR)",
               "nameLocation": "middle", "nameGap": 22},
        yAxis={**AXIS, "type": "value", "min": 0, "max": 1, "name": "True Positive Rate (TPR)",
               "nameLocation": "middle", "nameGap": 36},
        series=[
            {
                "name": "Acak (0,50)", "type": "line", "symbol": "none", "silent": True,
                "data": [[0, 0], [1, 1]],
                "lineStyle": {"width": 1.2, "color": "rgba(134,134,139,0.4)", "type": "dashed"},
            },
            {
                "name": f"CNN (AUC {BASE['auc']:.4f})", "type": "line",
                "smooth": True, "symbol": "none",
                "data": _iso_auc_curve(BASE["auc"]),
                "lineStyle": {"width": 2.5, "color": CNN_COLOR, "type": "dashed"},
                "itemStyle": {"color": CNN_COLOR},
                "emphasis": {"focus": "series"},
            },
            {
                "name": f"DenseNet121 (AUC {DN['auc']:.4f})", "type": "line",
                "smooth": True, "symbol": "none",
                "data": _iso_auc_curve(DN["auc"]),
                "lineStyle": {"width": 2.5, "color": DENSENET_COLOR},
                "itemStyle": {"color": DENSENET_COLOR},
                "emphasis": {"focus": "series"},
            },
            {
                "name": "Titik Operasi CNN", "type": "scatter", "symbolSize": 9,
                "data": base_pts,
                "itemStyle": {"color": CNN_COLOR, "borderColor": "#FFFFFF", "borderWidth": 1.5},
                "emphasis": {"scale": 1.7},
                ":animationDelay": "(idx) => 450 + idx * 80",
            },
            {
                "name": "Titik Operasi DenseNet", "type": "scatter", "symbolSize": 9,
                "data": dn_pts,
                "itemStyle": {"color": DENSENET_COLOR, "borderColor": "#FFFFFF", "borderWidth": 1.5},
                "emphasis": {"scale": 1.7},
                ":animationDelay": "(idx) => 550 + idx * 80",
            },
        ],
    )


def spec_sens_opt(model_key: str):
    """Grafik Sensitivitas (TPR) vs Spesifisitas (1 - FPR) aktual per kelas."""
    st = OP_DN if model_key == "densenet" else OP_BASE
    fmt = (
        "(params) => {"
        "  let out = `<div style='font-weight:600;margin-bottom:6px'>${params[0].axisValue}</div>`;"
        "  params.forEach(p => {"
        "    out += `<div style='display:flex;justify-content:space-between;gap:18px;margin:2px 0'>"
        "      <span>${p.marker}${p.seriesName}</span><strong>${(p.value*100).toFixed(2)}%</strong></div>`;"
        "  });"
        "  return out;"
        "}"
    )
    return chart_opt(
        tooltip={
            **TOOLTIP, "trigger": "axis",
            "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0, 113, 227, 0.06)"}},
            ":formatter": fmt,
        },
        grid={"left": 48, "right": 16, "top": 28, "bottom": 54},
        xAxis={**AXIS, "type": "category", "data": [c.capitalize() for c in CLASSES], "splitLine": {"show": False}},
        yAxis={**AXIS, "type": "value", "min": 0.7, "max": 1.0},
        series=[
            {
                "name": "Sensitivitas (TPR)", "type": "bar", "barWidth": 22, "barGap": "40%",
                "data": [st[c]["tpr"] for c in CLASSES],
                "itemStyle": {"color": "#4F46E5", "borderRadius": [6, 6, 0, 0]},
                "label": {"show": True, "position": "top", "color": MUTED, "fontSize": 9.8,
                          ":formatter": "(p) => (p.value*100).toFixed(1) + '%'"},
                "emphasis": {"focus": "series", "itemStyle": {"shadowBlur": 14, "shadowColor": "rgba(0,113,227,0.3)"}},
                ":animationDelay": "(idx) => 120 + idx * 85",
            },
            {
                "name": "Spesifisitas (1 − FPR)", "type": "bar", "barWidth": 22,
                "data": [st[c]["spec"] for c in CLASSES],
                "itemStyle": {"color": "#A78BFA", "borderRadius": [6, 6, 0, 0]},
                "label": {"show": True, "position": "top", "color": MUTED, "fontSize": 9.8,
                          ":formatter": "(p) => (p.value*100).toFixed(1) + '%'"},
                "emphasis": {"focus": "series", "itemStyle": {"shadowBlur": 12, "shadowColor": "rgba(13,148,136,0.3)"}},
                ":animationDelay": "(idx) => 200 + idx * 85",
            },
        ],
    )


def line_opt(x, train_v, val_v, train_name, val_name, model_color, mode="acc", ymin=None, ymax=None):
    best_idx = max(range(len(val_v)), key=val_v.__getitem__) if mode == "acc" else min(range(len(val_v)), key=val_v.__getitem__)
    best_val = val_v[best_idx]
    best_lbl = f"Peak {best_val:.4f}" if mode == "acc" else f"Best {best_val:.4f}"

    tooltip_fmt = (
        "(params) => {"
        "  if (!params || !params.length) return '';"
        "  let out = `<div style='font-weight:600;margin-bottom:6px'>Epoch ${params[0].axisValue}</div>`;"
        "  let tr = null, va = null;"
        "  params.forEach(p => {"
        "    if (p.seriesIndex === 0) tr = p.value; else va = p.value;"
        "    out += `<div style='display:flex;justify-content:space-between;gap:18px;margin:2px 0'>"
        "      <span>${p.marker}${p.seriesName}</span>"
        "      <strong style='font-variant-numeric:tabular-nums'>${Number(p.value).toFixed(4)}</strong></div>`;"
        "  });"
        "  if (tr !== null && va !== null) {"
        "    const d = va - tr;"
        "    out += `<div style='margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,.14);color:#A1A1A6;display:flex;justify-content:space-between;gap:18px'>"
        "      <span>Selisih (Val − Train)</span><strong>${d >= 0 ? '+' : ''}${d.toFixed(4)}</strong></div>`;"
        "  }"
        "  return out;"
        "}"
    )

    return chart_opt(
        animationDuration=1150,
        grid={"left": 48, "right": 18, "top": 50, "bottom": 88},
        tooltip={
            **TOOLTIP,
            "trigger": "axis",
            "axisPointer": {
                "type": "line",
                "lineStyle": {"color": "rgba(0, 113, 227, 0.45)", "width": 1.2, "type": "dashed"},
            },
            ":formatter": tooltip_fmt,
        },
        legend={
            "bottom": 34, "icon": "circle", "itemWidth": 8, "itemHeight": 8,
            "itemGap": 20, "textStyle": {"color": MUTED, "fontSize": 12},
        },
        dataZoom=[
            {"type": "inside", "xAxisIndex": 0, "filterMode": "none"},
            {
                "type": "slider", "xAxisIndex": 0, "height": 18, "bottom": 4,
                "borderColor": "transparent",
                "backgroundColor": "rgba(142, 142, 147, 0.12)",
                "fillerColor": f"{model_color}2E",
                "handleStyle": {"color": model_color, "borderColor": "#FFFFFF", "borderWidth": 1.5},
                "moveHandleSize": 0,
                "textStyle": {"color": MUTED, "fontSize": 10},
                "brushSelect": False,
            },
        ],
        xAxis={
            **AXIS, "type": "category", "data": x, "boundaryGap": False,
            "name": "Epoch", "nameLocation": "middle", "nameGap": 22,
            "splitLine": {"show": False},
        },
        yAxis={**AXIS, "type": "value", "min": ymin, "max": ymax, "scale": True},
        series=[
            {
                "name": train_name, "type": "line", "smooth": 0.25,
                "showSymbol": False, "symbol": "circle", "symbolSize": 7,
                "data": train_v,
                "lineStyle": {"width": 1.8, "color": model_color, "type": "dashed"},
                "itemStyle": {"color": model_color, "borderColor": "#FFFFFF", "borderWidth": 1.5},
                "emphasis": {"focus": "series", "scale": 1.6},
            },
            {
                "name": val_name, "type": "line", "smooth": 0.25,
                "showSymbol": False, "symbol": "circle", "symbolSize": 8,
                "data": val_v,
                "lineStyle": {"width": 2.6, "color": model_color},
                "itemStyle": {"color": model_color, "borderColor": "#FFFFFF", "borderWidth": 2},
                "areaStyle": {
                    "color": {
                        "type": "linear", "x": 0, "y": 0, "x2": 0, "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": f"{model_color}2E"},
                            {"offset": 1, "color": f"{model_color}00"},
                        ],
                    }
                },
                "emphasis": {"focus": "series", "scale": 1.7},
                "markPoint": {
                    "symbol": "pin", "symbolSize": 42,
                    "itemStyle": {"color": model_color, "shadowBlur": 8, "shadowColor": f"{model_color}59"},
                    "label": {"fontSize": 10, "fontWeight": 600, "color": "#FFFFFF",
                              "formatter": f"Ep {best_idx + 1}"},
                    "data": [{"coord": [best_idx, best_val], "name": best_lbl}],
                },
            },
        ],
    )


def cm_heatmap_opt(matrix, title, model_color, palette):
    """Confusion matrix interaktif ECharts (animasi hover + tooltip persentase klinis)."""
    labels = [c.capitalize() for c in CLASSES]
    row_totals = [sum(r) for r in matrix]
    cells = []
    for r_idx, row_vals in enumerate(matrix):
        for c_idx, val in enumerate(row_vals):
            cells.append({
                "value": [c_idx, r_idx, val],
                "label": {"color": "#FFFFFF" if val >= 270 else "#1D1D1F"},
            })

    totals_js = json.dumps(row_totals)
    cls_js = json.dumps(CLASSES)
    tooltip_fmt = (
        "(p) => {"
        f"  const totals = {totals_js};"
        f"  const cls = {cls_js};"
        "  const [pred, act, val] = p.value;"
        "  const pct = (val / totals[act] * 100).toFixed(2);"
        "  let note = 'Salah klasifikasi antar kelas';"
        "  let tone = '#A1A1A6';"
        "  if (pred === act) { note = 'Prediksi benar (True Positive)'; tone = '#30D158'; }"
        "  else if (act !== 2 && pred === 2) { note = 'False Negative kritis (tumor → notumor)'; tone = '#FF6961'; }"
        "  return `<div style='font-weight:600;margin-bottom:4px'>" + title + "</div>"
        "    <div style='color:#D1D1D6'>Aktual: <strong>${cls[act]}</strong> → Prediksi: <strong>${cls[pred]}</strong></div>"
        "    <div style='margin-top:4px;font-size:14px;font-weight:700'>${val} citra <span style='font-weight:500;color:#A1A1A6'>(${pct}%)</span></div>"
        "    <div style='margin-top:5px;font-size:11.5px;color:${tone}'>${note}</div>`;"
        "}"
    )

    return chart_opt(
        animationDuration=850,
        title={
            "text": title, "left": "center", "top": 0,
            "textStyle": {"fontSize": 13.5, "fontWeight": 600, "color": MUTED, "fontFamily": FONT},
        },
        tooltip={**TOOLTIP, "trigger": "item", ":formatter": tooltip_fmt},
        legend={"show": False},
        grid={"left": 86, "right": 18, "top": 36, "bottom": 42},
        xAxis={
            "type": "category", "data": labels,
            "axisLine": {"show": False}, "axisTick": {"show": False},
            "axisLabel": {"color": MUTED, "fontSize": 11.5},
            "name": "Prediksi", "nameLocation": "middle", "nameGap": 26,
            "nameTextStyle": {"color": MUTED, "fontSize": 11},
        },
        yAxis={
            "type": "category", "data": labels, "inverse": True,
            "axisLine": {"show": False}, "axisTick": {"show": False},
            "axisLabel": {"color": MUTED, "fontSize": 11.5},
            "name": "Aktual", "nameLocation": "middle", "nameGap": 68,
            "nameTextStyle": {"color": MUTED, "fontSize": 11},
        },
        visualMap={
            "show": False, "min": 0, "max": 400,
            "inRange": {"color": palette},
        },
        series=[{
            "type": "heatmap",
            "data": cells,
            "label": {"show": True, "fontSize": 13, "fontWeight": 600, "fontFamily": FONT},
            "itemStyle": {"borderRadius": 8, "borderColor": "rgba(128, 128, 136, 0.16)", "borderWidth": 2},
            "emphasis": {
                "itemStyle": {
                    "borderColor": model_color, "borderWidth": 2.5,
                    "shadowBlur": 16, "shadowColor": "rgba(0, 113, 227, 0.35)",
                }
            },
            ":animationDelay": "(idx) => 80 + idx * 28",
        }],
    )


def confidence_bar_opt(probs: dict[str, float]):
    """Grafik probabilitas horizontal untuk hasil prediksi live."""
    ordered = sorted(probs.items(), key=lambda kv: kv[1])
    top_cls = ordered[-1][0] if ordered else ""
    return chart_opt(
        animationDuration=800,
        tooltip={**TOOLTIP, "trigger": "axis", "axisPointer": {"type": "shadow"},
                 ":formatter": "(p) => `<strong>${p[0].name}</strong><br/>Probabilitas: <strong>${(p[0].value*100).toFixed(2)}%</strong>`"},
        legend={"show": False},
        grid={"left": 88, "right": 56, "top": 12, "bottom": 16},
        xAxis={**AXIS, "type": "value", "min": 0, "max": 1, "axisLabel": {"show": False}},
        yAxis={
            **AXIS, "type": "category",
            "data": [k.capitalize() for k, _ in ordered],
            "splitLine": {"show": False},
            "axisLabel": {"color": MUTED, "fontSize": 12.5, "fontWeight": 600},
        },
        series=[{
            "type": "bar", "barWidth": 20,
            "data": [
                {
                    "value": round(v, 4),
                    "itemStyle": {
                        "color": DENSENET_COLOR if k == top_cls else CNN_COLOR,
                        "borderRadius": [0, 8, 8, 0],
                    },
                }
                for k, v in ordered
            ],
            "label": {
                "show": True, "position": "right", "color": MUTED, "fontSize": 12, "fontWeight": 600,
                ":formatter": "(p) => (p.value * 100).toFixed(2) + '%'",
            },
            "emphasis": {"itemStyle": {"shadowBlur": 12, "shadowColor": "rgba(0, 113, 227, 0.30)"}},
            ":animationDelay": "(idx) => 80 + idx * 90",
        }],
    )


def fmt_int(x):
    """Format ribuan gaya Indonesia: 7041604 -> 7.041.604"""
    return f"{x:,}".replace(",", ".")


# ------------------------------------------------------------------ halaman utama
@ui.page("/")
def dashboard(tab: str = "ringkasan", theme: str = "light"):
    valid_tabs = {"ringkasan", "dataset", "training", "klinis", "gradcam", "prediksi"}
    init_tab = tab if tab in valid_tabs else "ringkasan"

    ui.colors(primary=NAV_BLUE, secondary=CNN_COLOR, positive="#248A3D",
              negative="#D70015", warning="#B25000")
    dark = ui.dark_mode(theme == "dark")

    tab_charts: dict[str, list] = {k: [] for k in valid_tabs}

    def reg_chart(tab_name: str, opt: dict, classes: str = "w-full h-80"):
        toolbox = {"feature": {"saveAsImage": {"type": "png", "title": "Unduh PNG",
                                               "name": f"mri-{tab_name}", "pixelRatio": 2}}}
        ch = ui.echart({**opt, "toolbox": toolbox}).classes(classes)
        tab_charts[tab_name].append(ch)
        return ch

    def download_metrics(table, filename):
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow([col["label"] for col in table.columns])
        writer.writerows([row[col["field"]] for col in table.columns] for row in table.rows)
        ui.download.content(output.getvalue().encode("utf-8-sig"), filename, "text/csv")

    # Lightbox dialog untuk perbesar gambar resolusi penuh (asset maupun base64 live)
    with ui.dialog() as lightbox, ui.card().props("flat").classes("lightbox-card"):
        with ui.row().classes("w-full items-center justify-between no-wrap mb-3"):
            lb_title = ui.label("").classes("card-title")
            ui.button(icon="close", on_click=lightbox.close).props("flat round dense color=grey-6")
        lb_img_box = ui.element("div").classes("w-full")

    def open_lightbox(url: str, title: str):
        lb_title.text = title
        lb_img_box.clear()
        with lb_img_box:
            ui.html(f'<img src="{url}" alt="{title}" class="lightbox-img">', sanitize=False)
        lightbox.open()

    def grid(cols):
        return ui.element("div").classes(f"grid-{cols}")

    def hero(title, sub, show_legend=False):
        with ui.element("div").classes("hero"):
            with ui.column().classes("gap-0"):
                ui.label(title).classes("hero-title")
                ui.label(sub).classes("hero-sub")
            if show_legend:
                ui.html(
                    '<div class="legend-inline">'
                    f'<span class="legend-item"><span class="dot" style="background:{CNN_COLOR}"></span>CNN Baseline</span>'
                    f'<span class="legend-item"><span class="dot" style="background:{DENSENET_COLOR}"></span>DenseNet121 (Usulan)</span>'
                    '</div>',
                    sanitize=False,
                )

    def kpi(label, value, sub, badge=None, badge_tone="blue", tint=None):
        extra = f" kpi-{tint}" if tint else ""
        with ui.card().props("flat").classes(f"card kpi{extra}"):
            with ui.row().classes("w-full items-center justify-between no-wrap gap-2"):
                ui.label(label).classes("kpi-label")
                if badge:
                    ui.label(badge).classes(f"pill pill-{badge_tone}")
            ui.label(value).classes("kpi-val")
            ui.label(sub).classes("kpi-sub")

    @contextmanager
    def card(title, sub=None, *, model_class=""):
        classes = f"card arch-model {model_class}" if model_class else "card"
        with ui.card().props("flat").classes(classes):
            with ui.column().classes("gap-0"):
                ui.label(title).classes("card-title")
                if sub:
                    ui.label(sub).classes("card-sub")
            with ui.element("div").classes("card-body"):
                yield

    def insight_carousel(title, insights):
        autoplay_ms = 120_000
        with card(title):
            with ui.carousel(value="0", animated=True).props("infinite swipeable").classes(
                "insight-carousel w-full rounded-xl"
            ).style("height: 164px") as carousel:
                carousel.props["autoplay"] = autoplay_ms
                for index, (heading, description) in enumerate(insights):
                    with ui.carousel_slide(str(index)).classes("justify-center gap-2"):
                        ui.label(heading).classes("card-title")
                        ui.label(description).classes("card-sub")

            with ui.row().classes("w-full items-center justify-between gap-2"):
                with ui.row().classes("items-center gap-1"):
                    ui.button(icon="chevron_left", on_click=carousel.previous).props(
                        'flat round dense aria-label="Insight sebelumnya"'
                    ).tooltip("Insight sebelumnya")
                    position = ui.label().classes("card-sub")
                    position.bind_text_from(carousel, "value", backward=lambda value: f"{int(value) + 1} / {len(insights)}")
                    ui.button(icon="chevron_right", on_click=carousel.next).props(
                        'flat round dense aria-label="Insight berikutnya"'
                    ).tooltip("Insight berikutnya")

                def toggle_autoplay():
                    playing = bool(carousel.props["autoplay"])
                    carousel.props["autoplay"] = False if playing else autoplay_ms
                    autoplay_button.set_text("Lanjutkan otomatis" if playing else "Jeda otomatis")
                    autoplay_button.set_icon("play_arrow" if playing else "pause")

                autoplay_button = ui.button("Jeda otomatis", icon="pause", on_click=toggle_autoplay) \
                    .props("flat dense no-caps").tooltip("Insight bergeser setiap 2 menit saat aktif")

    def figure(src: str, title: str = "", max_w: int | None = None):
        url = src if src.startswith("data:") or src.startswith("/") else f"/assets/{src}"
        style = f"max-width:{max_w}px;" if max_w else ""
        with ui.element("div").classes("figure").on("click", lambda: open_lightbox(url, title or src)):
            ui.html(
                f'<img src="{url}" alt="{title}" loading="eager" decoding="async" '
                f'class="fig-img" style="{style}">'
                '<span class="zoom-hint">Klik untuk perbesar</span>',
                sanitize=False,
            )

    def notice(tag, text, tone="red", sub=None):
        with ui.element("div").classes(f"inset inset-{tone}"):
            ui.label(tag).classes("inset-tag")
            ui.label(text).classes("inset-text")
            if sub:
                ui.label(sub).classes("inset-muted mt-1")

    def replay_tab(tab_name: str):
        ui.run_javascript("""
            document.querySelectorAll('.q-tab-panel .stack').forEach(el => {
                el.classList.remove('enter-anim');
                void el.offsetWidth;
                el.classList.add('enter-anim');
            });
        """)

        def _animate_charts():
            alive = []
            for ch in tab_charts.get(tab_name, []):
                if not ch.is_deleted:
                    alive.append(ch)
                    ch.run_chart_method("clear")
                    ch.run_chart_method("resize")
                    ch.run_method("update_chart")
            tab_charts[tab_name] = alive

        ui.timer(0.20, _animate_charts, once=True)

    # ------------------------------------------------------------------ navigation bar
    with ui.header().classes("apple-nav"):
        with ui.row().classes("nav-inner items-center justify-between no-wrap"):
            ui.label("MRI Tumor Otak").classes("brand")

            with ui.tabs(value=init_tab).props("dense no-caps align=center").classes("nav-tabs") as tabs:
                t1 = ui.tab("ringkasan", "Ringkasan")
                t2 = ui.tab("dataset", "Dataset & EDA")
                t3 = ui.tab("training", "Arsitektur & Training")
                t4 = ui.tab("klinis", "ROC & Risiko Klinis")
                t5 = ui.tab("gradcam", "Grad-CAM")
                t6 = ui.tab("prediksi", "Uji Prediksi")

            with ui.button("Menu", icon="menu").props("flat no-caps dense").classes("nav-menu"):
                with ui.menu():
                    for tab_item in (t1, t2, t3, t4, t5, t6):
                        ui.menu_item(tab_item.props["label"], on_click=partial(tabs.set_value, tab_item.props["name"]))

            ui.button(icon="contrast", on_click=dark.toggle) \
                .props("flat round dense size=sm").classes("theme-btn").tooltip("Ubah tampilan terang / gelap")

    # ------------------------------------------------------------------ konten utama
    with ui.element("div").classes("page"):
        with ui.tab_panels(
            tabs, value=init_tab,
            on_change=lambda e: replay_tab(e.value),
            animated=True, keep_alive=True,
        ).props("transition-prev=slide-right transition-next=slide-left transition-duration=260").classes("w-full"):

            # ================= 01 RINGKASAN =================
            with ui.tab_panel(t1), ui.element("div").classes("stack enter-anim"):
                hero(
                    "Ringkasan Evaluasi",
                    f"Perbandingan CNN Baseline dan DenseNet121 pada {fmt_int(DS['test'])} citra MRI uji (4 kelas).",
                    show_legend=True,
                )

                with grid(3):
                    kpi("Akurasi Tertinggi", f"{max(m['acc'] for m in MODELS)*100:.2f}%",
                        f"CNN · DenseNet {DN['acc']*100:.2f}%")
                    kpi("ROC-AUC", f"{max(m['auc'] for m in MODELS):.4f}",
                        "DenseNet121 (OvR)", badge=f"+{DN['auc']-BASE['auc']:.4f}", badge_tone="blue")
                    kpi("False Negative", f"{KL['baseline']['total_fn']} → {KL['densenet']['total_fn']}",
                        "Citra tumor terbaca 'notumor'", badge="−49%", badge_tone="green")

                with grid(2):
                    with card("Perbandingan Kuantitatif", f"Evaluasi pada test set ({fmt_int(DS['test'])} citra)"):
                        ui.button("Unduh metrik CSV", icon="download",
                                  on_click=lambda: download_metrics(tbl_q, "mri-metrik.csv")) \
                            .props("outline no-caps color=primary")
                        def row(m, a, b, d, d_cls="val-muted"):
                            return {"m": m, "a": a, "b": b, "d": d, "d_cls": d_cls}
                        tbl_q = ui.table(
                            columns=[
                                {"name": "m", "label": "Metrik", "field": "m", "align": "left"},
                                {"name": "a", "label": "CNN Baseline", "field": "a", "align": "right",
                                 "headerClasses": "model-cnn", "classes": "model-cnn"},
                                {"name": "b", "label": "DenseNet121", "field": "b", "align": "right",
                                 "headerClasses": "model-densenet", "classes": "model-densenet"},
                                {"name": "d", "label": "Selisih", "field": "d", "align": "right"},
                            ],
                            rows=[
                                row("Accuracy", f"{BASE['acc']:.4f}", f"{DN['acc']:.4f}",
                                    f"{(DN['acc']-BASE['acc'])*100:+.2f} pp"),
                                row("Macro Precision", f"{BASE['prec']:.4f}", f"{DN['prec']:.4f}",
                                    f"{(DN['prec']-BASE['prec'])*100:+.2f} pp"),
                                row("Macro Recall", f"{BASE['rec']:.4f}", f"{DN['rec']:.4f}",
                                    f"{(DN['rec']-BASE['rec'])*100:+.2f} pp"),
                                row("Macro F1-Score", f"{BASE['f1']:.4f}", f"{DN['f1']:.4f}",
                                    f"{(DN['f1']-BASE['f1'])*100:+.2f} pp"),
                                row("ROC-AUC (OvR)", f"{BASE['auc']:.4f}", f"{DN['auc']:.4f}",
                                    f"{DN['auc']-BASE['auc']:+.4f}", "pill pill-blue"),
                                row("Jumlah Parameter", fmt_int(BASE["params"]), fmt_int(DN["params"]),
                                    f"+{fmt_int(DN['params']-BASE['params'])}"),
                                row("Waktu Inferensi (ms)", f"{BASE['ms']:.2f}", f"{DN['ms']:.2f}",
                                    f"+{DN['ms']-BASE['ms']:.2f}"),
                            ],
                            row_key="m",
                        ).props("flat separator=horizontal").classes("w-full")
                        tbl_q.add_slot("body-cell-d", """
                            <q-td :props="props">
                                <span :class="props.row.d_cls">{{ props.value }}</span>
                            </q-td>
                        """)

                    with card("Justifikasi Model Usulan", "Mengapa DenseNet121 dipilih untuk triase medis"):
                        with ui.element("div").classes("kv-list"):
                            points = [
                                ("Selisih akurasi tidak material",
                                 f"{(DN['acc']-BASE['acc'])*100:+.2f} pp", "",
                                 f"DenseNet121 ({DN['acc']:.4f}) vs CNN Baseline ({BASE['acc']:.4f}) pada 1.584 citra uji."),
                                ("ROC-AUC lebih tinggi",
                                 f"AUC {DN['auc']:.4f}", "good",
                                 f"Lebih tinggi {DN['auc']-BASE['auc']:+.4f} dibanding CNN Baseline ({BASE['auc']:.4f})."),
                                ("False Negative kritis berkurang hampir separuh",
                                 "53 → 27 kasus", "pos",
                                 "26 citra tumor tambahan terdeteksi pada data uji."),
                                ("Deteksi pituitary hampir sempurna",
                                 "Recall 0,9925", "good",
                                 "Naik dari 0,9650 dengan 0 kasus pituitary terbaca 'notumor'."),
                            ]
                            for title_p, metric_p, cls_p, desc_p in points:
                                with ui.element("div").classes("point-row"):
                                    with ui.element("div").classes("point-head"):
                                        ui.label(title_p).classes("point-title")
                                        ui.label(metric_p).classes(f"point-metric {cls_p}")
                                    ui.label(desc_p).classes("point-desc")

                        notice(
                            "Kesimpulan",
                            "Untuk skrining awal di RSUD yang kekurangan radiolog, melewatkan tumor "
                            "jauh lebih mahal daripada salah alarm — sehingga DenseNet121 dipilih sebagai model usulan.",
                            tone="blue",
                        )

                with ui.card().props("flat").classes("card"):
                    with ui.element("div").classes("card-head-row"):
                        with ui.column().classes("gap-0"):
                            ui.label("Confusion Matrix").classes("card-title")
                            ui.label("Arahkan kursor ke tiap sel untuk melihat persentase dan status klinis").classes("card-sub")
                        cm_mode = ui.toggle(
                            {"interaktif": "Interaktif", "png": "Output Notebook"},
                            value="interaktif",
                            on_change=lambda: cm_view.refresh(),
                        ).props("unelevated no-caps toggle-color=primary").classes("apple-seg")

                    @ui.refreshable
                    def cm_view():
                        tab_charts["ringkasan"].clear()
                        if cm_mode.value == "interaktif":
                            with grid(2):
                                reg_chart("ringkasan", cm_heatmap_opt(
                                    CM["baseline"], "CNN Baseline", CNN_COLOR,
                                    ["#F8FAFC", "#CBD5E1", "#94A3B8", CNN_COLOR, "#334155"],
                                ), "w-full h-80")
                                reg_chart("ringkasan", cm_heatmap_opt(
                                    CM["densenet"], "DenseNet121 (Fine-Tuned)", DENSENET_COLOR,
                                    ["#F0FDFA", "#99F6E4", "#5EEAD4", DENSENET_COLOR, "#115E59"],
                                ), "w-full h-80")
                        else:
                            figure("05_confusion_matrix.png", "Confusion Matrix — Output Notebook")

                    cm_view()

            # ================= 02 DATASET & EDA =================
            with ui.tab_panel(t2), ui.element("div").classes("stack enter-anim"):
                hero(
                    "Dataset & Eksplorasi Data",
                    "Distribusi kelas seimbang dan verifikasi integritas MD5 untuk mencegah data leakage.",
                )

                with grid(5):
                    kpi("Total Citra Awal", fmt_int(DS["total_awal"]), "Training 5.600 · Testing 1.600")
                    kpi("Grup Duplikat", fmt_int(DS["dup_grup"]), f"{DS['dup_unik']} citra unik (MD5)")
                    kpi("Dibuang", fmt_int(DS["duplikat_dibuang"]), f"Sisa {fmt_int(DS['total_bersih'])} citra bersih")
                    kpi("Data Uji (Test)", fmt_int(DS["test"]), f"Train {fmt_int(DS['train'])} · Val {fmt_int(DS['val'])}")
                    kpi("Konflik Label", str(DS["konflik_label"]), "Train–test overlap = 0",
                        badge="Bersih", badge_tone="green", tint="green")

                with grid(2):
                    with card("Distribusi Kelas", "Arahkan kursor atau klik legenda untuk memfilter split"):
                        dist_fmt = (
                            "(params) => {"
                            "  let out = `<div style='font-weight:600;margin-bottom:6px;text-transform:capitalize'>${params[0].axisValue}</div>`;"
                            "  let total = 0;"
                            "  params.forEach(p => { total += p.value; out += `<div style='display:flex;justify-content:space-between;gap:18px;margin:2px 0'><span>${p.marker}${p.seriesName}</span><strong>${p.value.toLocaleString('id-ID')} citra</strong></div>`; });"
                            "  out += `<div style='margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,.14);color:#A1A1A6;display:flex;justify-content:space-between;gap:18px'><span>Total kelas</span><strong>${total.toLocaleString('id-ID')} citra</strong></div>`;"
                            "  return out;"
                            "}"
                        )
                        reg_chart("dataset", chart_opt(
                            tooltip={
                                **TOOLTIP, "trigger": "axis",
                                "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0, 113, 227, 0.06)"}},
                                ":formatter": dist_fmt,
                            },
                            xAxis={**AXIS, "type": "category", "data": CLASSES, "splitLine": {"show": False}},
                            yAxis={**AXIS, "type": "value"},
                            series=[
                                {
                                    "name": "Training", "type": "bar", "barWidth": 26, "barGap": "25%",
                                    "data": [DS["training"][c] for c in CLASSES],
                                    "itemStyle": {"color": "#4F46E5", "borderRadius": [7, 7, 0, 0]},
                                    "emphasis": {
                                        "focus": "series",
                                        "itemStyle": {"shadowBlur": 16, "shadowColor": "rgba(0, 113, 227, 0.35)"},
                                    },
                                    ":animationDelay": "(idx) => 120 + idx * 95",
                                },
                                {
                                    "name": "Testing", "type": "bar", "barWidth": 26,
                                    "data": [DS["testing"][c] for c in CLASSES],
                                    "itemStyle": {"color": "#A78BFA", "borderRadius": [7, 7, 0, 0]},
                                    "emphasis": {
                                        "focus": "series",
                                        "itemStyle": {"shadowBlur": 14, "shadowColor": "rgba(142, 142, 147, 0.35)"},
                                    },
                                    ":animationDelay": "(idx) => 200 + idx * 95",
                                },
                            ],
                        ), "w-full flex-1 min-h-[290px]")

                    with card("Integritas Data", "Hasil pemeriksaan MD5 hash pada seluruh 7.200 citra"):
                        with ui.element("div").classes("kv-list"):
                            for k_lbl, v_lbl in [
                                ("Baris dalam grup duplikat", fmt_int(DS["dup_grup"])),
                                ("Citra unik yang terduplikasi", fmt_int(DS["dup_unik"])),
                                ("Same image, different label", str(DS["konflik_label"])),
                                ("Train–test overlap", str(DS["train_test_overlap"])),
                                ("Duplikat intra-split dibuang", f"{DS['duplikat_dibuang']} → {fmt_int(DS['total_bersih'])} citra"),
                            ]:
                                with ui.element("div").classes("kv-row"):
                                    ui.label(k_lbl).classes("kv-k")
                                    ui.label(v_lbl).classes("kv-v")

                        notice(
                            "Bebas Data Leakage",
                            f"Karena 0 tumpang tindih lintas split, evaluasi pada test set "
                            f"({fmt_int(DS['test'])} citra) sepenuhnya independen dari data latih.",
                            tone="green",
                        )

                with grid(2):
                    with card("Sampel Citra per Kelas", "Grid 4×4 dari data training"):
                        figure("01_eda_samples.png", "Sampel Citra MRI per Kelas (4×4)")
                    with card("Hasil Augmentasi", "Flip · Rotation 0,05 · Zoom 0,10"):
                        figure("03_augmentation.png", "Hasil Augmentasi Citra MRI")

                with card("Contoh Pasangan Duplikat", "Citra identik yang terdeteksi berdasarkan MD5 hash"):
                    figure("02_duplicate_pairs.png", "Contoh Pasangan Duplikat (MD5)", max_w=460)

            # ================= 03 ARSITEKTUR & TRAINING =================
            with ui.tab_panel(t3), ui.element("div").classes("stack enter-anim"):
                opts = {
                    "cnn_baseline": "CNN Baseline · 50 epoch",
                    "densenet_stage1": "DenseNet121 · Tahap 1",
                    "densenet_stage2": "DenseNet121 · Tahap 2",
                }
                subtitles = {
                    "cnn_baseline": "CNN Baseline — 50 epoch (bobot terbaik di epoch 47)",
                    "densenet_stage1": "DenseNet121 — Tahap 1 Feature Extraction (28 epoch)",
                    "densenet_stage2": "DenseNet121 — Tahap 2 Fine-Tuning blok conv5 (26 epoch)",
                }

                hero(
                    "Arsitektur, Hyperparameter & Kurva Pelatihan",
                    "Ringkasan lapisan model, konfigurasi pelatihan, serta dinamika akurasi dan loss.",
                    show_legend=True,
                )

                # --- Ringkasan Arsitektur Layer ---
                with grid(2):
                    with card("Arsitektur CNN Baseline", f"Dilatih dari awal · {fmt_int(BASE['params'])} parameter · {BASE['ms']:.2f} ms/citra", model_class="model-cnn"):
                        with ui.element("div").classes("arch-flow"):
                            for name_l, meta_l in [
                                ("1. Input Citra RGB", "224 × 224 × 3 · Rescaling"),
                                ("2. Augmentasi On-the-Fly", "RandomFlip · Rotation(0,05) · Zoom(0,10)"),
                                ("3. Blok Ekstraksi Fitur", "Tumpukan Conv2D + ReLU + MaxPooling2D"),
                                ("4. Agregasi & Regularisasi", "GlobalAveragePooling2D / Flatten + Dropout"),
                                ("5. Output Classifier", "Dense(4, activation='softmax')"),
                            ]:
                                with ui.element("div").classes("arch-step"):
                                    ui.label(name_l).classes("arch-name")
                                    ui.label(meta_l).classes("arch-meta")

                    with card("Arsitektur DenseNet121 (Usulan)", f"Transfer Learning ImageNet · {fmt_int(DN['params'])} parameter · {DN['ms']:.2f} ms/citra", model_class="model-densenet"):
                        with ui.element("div").classes("arch-flow"):
                            for name_l, meta_l in [
                                ("1. Input & Augmentasi", "224 × 224 × 3 · Flip · Rot 0,05 · Zoom 0,10"),
                                ("2. Backbone Conv1 – Conv4", "DenseNet121 ImageNet · Dibeku (Frozen)"),
                                ("3. Blok Conv5 (Fine-Tuned)", "Dibuka dari conv5_block1_0_bn · BN tetap Frozen"),
                                ("4. Feature Map & Head", "7 × 7 × 1024 → GlobalAveragePooling2D + Dropout"),
                                ("5. Output Classifier", "Dense(4, activation='softmax')"),
                            ]:
                                with ui.element("div").classes("arch-step"):
                                    ui.label(name_l).classes("arch-name")
                                    ui.label(meta_l).classes("arch-meta")

                # --- Tabel Hyperparameter Lengkap ---
                with card("Ringkasan Hyperparameter & Konfigurasi Pelatihan", "Spesifikasi eksperimen untuk reproduktibilitas"):
                    hp_rows = [
                        {"p": "Ukuran Input Citra", "a": "224 × 224 × 3 (RGB)", "b": "224 × 224 × 3 (peta conv5: 7×7)"},
                        {"p": "Batch Size & Steps / Epoch", "a": "32 (136 step untuk 4.343 train)", "b": "32 (136 step untuk 4.343 train)"},
                        {"p": "Loss Function", "a": "Multi-class Cross-Entropy", "b": "Multi-class Cross-Entropy"},
                        {"p": "Optimizer & Learning Rate", "a": "Adam · lr = 1e-3", "b": "Tahap 1: Adam 1e-3 · Tahap 2: Adam 1e-5"},
                        {"p": "Augmentasi Data", "a": "Flip · Rotation(0,05) · Zoom(0,10)", "b": "Flip · Rotation(0,05) · Zoom(0,10)"},
                        {"p": "Callbacks & Regularisasi", "a": "EarlyStopping(patience=7) · Checkpoint", "b": "EarlyStopping · ReduceLROnPlateau · Frozen BN"},
                        {"p": "Epoch Terbaik & Best Val Loss", "a": "Epoch 47 / 50 · val_loss 0,1860", "b": "T1: ep 23 (0,2873) → T2: ep 19/26 (0,1623)"},
                    ]
                    ui.table(
                        columns=[
                            {"name": "p", "label": "Konfigurasi", "field": "p", "align": "left"},
                            {"name": "a", "label": "CNN Baseline", "field": "a", "align": "left",
                             "headerClasses": "model-cnn", "classes": "model-cnn"},
                            {"name": "b", "label": "DenseNet121 (Usulan)", "field": "b", "align": "left",
                             "headerClasses": "model-densenet", "classes": "model-densenet"},
                        ],
                        rows=hp_rows, row_key="p",
                    ).props("flat separator=horizontal").classes("w-full")

                # --- Kurva Training Interaktif ---
                @ui.refreshable
                def charts() -> None:
                    tab_charts["training"].clear()
                    h = HIST[sel.value]
                    if not h["loss"]:
                        ui.label("Histori pelatihan tidak tersedia untuk model ini.").classes("card-sub")
                        return
                    x = [str(i + 1) for i in range(len(h["loss"]))]
                    model_color = CNN_COLOR if sel.value == "cnn_baseline" else DENSENET_COLOR
                    with grid(2):
                        with card("Akurasi", subtitles[sel.value]):
                            reg_chart("training", line_opt(
                                x, h["accuracy"], h["val_accuracy"],
                                "Train Accuracy", "Val Accuracy", model_color, mode="acc", ymin=0.4, ymax=1.0,
                            ), "w-full h-80")
                        with card("Loss", subtitles[sel.value]):
                            reg_chart("training", line_opt(
                                x, h["loss"], h["val_loss"],
                                "Train Loss", "Val Loss", model_color, mode="loss",
                            ), "w-full h-80")

                with ui.row().classes("w-full justify-center"):
                    sel = ui.toggle(opts, value="cnn_baseline", on_change=lambda: charts.refresh()) \
                        .props("unelevated no-caps toggle-color=primary").classes("apple-seg")
                charts()

                insight_carousel("Insight Kurva Pelatihan", [
                    ("CNN Baseline · Loss validasi", "Bobot terbaik disimpan pada epoch 47 dengan loss validasi 0,1860."),
                    ("DenseNet121 · Ekstraksi fitur", "Pada tahap pertama, backbone ImageNet dibekukan. Loss validasi terbaik tercatat 0,2873."),
                    ("DenseNet121 · Fine-tuning", "Setelah blok Conv5 dibuka, loss validasi terbaik turun menjadi 0,1623 pada epoch 19."),
                ])

                with card("Strategi Pelatihan", "Alasan desain dua tahap untuk menjaga bobot ImageNet"):
                    with grid(3):
                        for eyebrow, title_s, desc_s, stat_s in [
                            ("Baseline", "CNN dari Awal",
                             "Adam 1e-3, maksimum 50 epoch dengan EarlyStopping (patience = 7).",
                             "Epoch terbaik: 47 · val_loss 0,1860"),
                            ("Transfer Learning · Tahap 1", "Feature Extraction",
                             "Seluruh backbone ImageNet dibeku; hanya classifier head dilatih dengan Adam 1e-3.",
                             "Early stop: epoch 23 · val_loss 0,2873"),
                            ("Transfer Learning · Tahap 2", "Fine-Tuning conv5",
                             "Hanya blok conv5 dibuka (BatchNorm tetap trainable=False), Adam 1e-5 + ReduceLROnPlateau.",
                             "Early stop: epoch 19/26 · val_loss 0,1623"),
                        ]:
                            with ui.element("div").classes("stage-box"):
                                ui.label(eyebrow).classes("stage-eyebrow")
                                ui.label(title_s).classes("stage-title")
                                ui.label(desc_s).classes("stage-desc")
                                ui.label(stat_s).classes("stage-stat")

                    ui.label(
                        "Strategi 'freeze early, unfreeze late' dengan learning rate kecil mencegah "
                        "catastrophic forgetting sekaligus menjaga statistik ImageNet pada lapisan BatchNormalization."
                    ).classes("card-sub")

            # ================= 04 ROC & RISIKO KLINIS =================
            with ui.tab_panel(t4), ui.element("div").classes("stack enter-anim"):
                hero(
                    "Kurva ROC & Analisis Risiko Klinis",
                    "Evaluasi kalibrasi probabilitas (ROC-AUC), spesifisitas per kelas, dan risiko False Negative.",
                    show_legend=True,
                )

                # --- Dialog kode ekspor ROC (rapi & tidak merusak tinggi kartu) ---
                with ui.dialog() as roc_dlg, ui.card().props("flat").classes("code-dialog"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        with ui.column().classes("gap-0"):
                            ui.label("Ekspor Kurva ROC Mentah dari Notebook").classes("card-title")
                            ui.label("Tambahkan 1 sel berikut di MRI_Brain_Tumor.ipynb lalu muat ulang dashboard").classes("card-sub")
                        ui.button(icon="close", on_click=roc_dlg.close).props("flat round dense color=grey-6")
                    ui.html(f'<pre class="code-block">{ROC_EXPORT_SNIPPET}</pre>', sanitize=False).classes("w-full mt-3")
                    with ui.row().classes("w-full justify-end mt-3"):
                        def copy_roc():
                            ui.run_javascript(f"navigator.clipboard.writeText({json.dumps(ROC_EXPORT_SNIPPET)})")
                            ui.notify("Kode ekspor ROC disalin", type="positive")
                        ui.button("Salin Kode", icon="content_copy", on_click=copy_roc) \
                            .props("unelevated no-caps color=primary")

                # --- Kurva ROC & Sensitivitas vs Spesifisitas ---
                with grid(2):
                    with ui.card().props("flat").classes("card"):
                        with ui.element("div").classes("card-head-row"):
                            with ui.column().classes("gap-0"):
                                ui.label("Kurva ROC (One-vs-Rest)").classes("card-title")
                                ui.label(
                                    "Titik (FPR, TPR) aktual test set · kurva Macro-AUC"
                                    if not D.get("roc") else "Kurva ROC multi-threshold aktual per kelas (DenseNet121)"
                                ).classes("card-sub")
                            if not D.get("roc"):
                                ui.button("Kode Ekspor", icon="code", on_click=roc_dlg.open) \
                                    .props("flat dense no-caps color=primary size=sm")
                        reg_chart("klinis", roc_chart_opt(), "w-full h-80")

                    with ui.card().props("flat").classes("card"):
                        with ui.element("div").classes("card-head-row"):
                            with ui.column().classes("gap-0"):
                                ui.label("Sensitivitas vs Spesifisitas").classes("card-title")
                                ui.label("Nilai aktual per kelas dari 1.584 citra uji").classes("card-sub")
                            sp_mode = ui.toggle(
                                {"densenet": "DenseNet121", "baseline": "CNN"},
                                value="densenet",
                                on_change=lambda: sp_view.refresh(),
                            ).props("unelevated no-caps toggle-color=primary").classes("apple-seg")

                        @ui.refreshable
                        def sp_view():
                            reg_chart("klinis", spec_sens_opt(sp_mode.value), "w-full h-80")

                        sp_view()

                notice(
                    "Kesalahan Paling Fatal dalam Triase",
                    "False Negative (citra tumor yang diprediksi 'notumor') menyebabkan pasien kehilangan "
                    "waktu emas rujukan. Penurunan FN dari 53 menjadi 27 kasus adalah alasan utama pemilihan DenseNet121.",
                    tone="red",
                )

                recall_fmt = (
                    "(params) => {"
                    "  let out = `<div style='font-weight:600;margin-bottom:6px;text-transform:capitalize'>${params[0].axisValue}</div>`;"
                    "  let a = null, b = null;"
                    "  params.forEach(p => {"
                    "    if (p.seriesIndex === 0) a = p.value; else b = p.value;"
                    "    out += `<div style='display:flex;justify-content:space-between;gap:18px;margin:2px 0'><span>${p.marker}${p.seriesName}</span><strong>${(p.value*100).toFixed(2)}%</strong></div>`;"
                    "  });"
                    "  if (a !== null && b !== null) {"
                    "    const d = (b - a) * 100;"
                    "    const col = d >= 0 ? '#30D158' : '#FFB340';"
                    "    out += `<div style='margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,.14);display:flex;justify-content:space-between;gap:18px'><span style='color:#A1A1A6'>Selisih (DenseNet − CNN)</span><strong style='color:${col}'>${d >= 0 ? '+' : ''}${d.toFixed(2)} pp</strong></div>`;"
                    "  }"
                    "  return out;"
                    "}"
                )

                with grid(2):
                    with card("Recall per Kelas Tumor", "Garis putus menandai ambang sensitivitas 90%"):
                        reg_chart("klinis", chart_opt(
                            tooltip={
                                **TOOLTIP, "trigger": "axis",
                                "axisPointer": {"type": "shadow", "shadowStyle": {"color": "rgba(0, 113, 227, 0.06)"}},
                                ":formatter": recall_fmt,
                            },
                            grid={"left": 48, "right": 20, "top": 28, "bottom": 50},
                            xAxis={**AXIS, "type": "category", "data": ["glioma", "meningioma", "pituitary"],
                                   "splitLine": {"show": False}},
                            yAxis={**AXIS, "type": "value", "min": 0.7, "max": 1.0},
                            series=[
                                {
                                    "name": n, "type": "bar", "barWidth": 22, "barGap": "55%",
                                    "data": [KL[k]["glioma"], KL[k]["meningioma"], KL[k]["pituitary"]],
                                    "itemStyle": {"color": c, "borderRadius": [6, 6, 0, 0]},
                                    "label": {"show": True, "position": "top", "color": MUTED, "fontSize": 10,
                                              ":formatter": "(p) => p.value.toFixed(4)"},
                                    "emphasis": {
                                        "focus": "series",
                                        "itemStyle": {"shadowBlur": 16, "shadowColor": "rgba(0, 113, 227, 0.32)"},
                                    },
                                    ":animationDelay": f"(idx) => {120 + i * 90} + idx * 100",
                                    **({"markLine": {
                                        "silent": True, "symbol": "none",
                                        "lineStyle": {"color": "rgba(134, 134, 139, 0.45)", "type": "dashed", "width": 1.2},
                                        "label": {"formatter": "90%", "color": MUTED, "fontSize": 10.5, "position": "insideEndTop"},
                                        "data": [{"yAxis": 0.90}],
                                    }} if i == 1 else {}),
                                }
                                for i, (n, k, c) in enumerate([("CNN Baseline", "baseline", CNN_COLOR),
                                                               ("DenseNet121", "densenet", DENSENET_COLOR)])
                            ],
                        ), "w-full h-80")

                    with card("Total False Negative", "Arahkan kursor ke cincin untuk melihat proporsi kasus"):
                        fn_b, fn_d = KL["baseline"]["total_fn"], KL["densenet"]["total_fn"]
                        reg_chart("klinis", chart_opt(
                            animationDuration=1100,
                            tooltip={
                                **TOOLTIP, "trigger": "item",
                                "formatter": "<strong>{b}</strong><br/>{c} kasus tumor terbaca 'notumor' ({d}%)",
                            },
                            title={
                                "text": f"−{(1 - fn_d / fn_b) * 100:.0f}%",
                                "subtext": f"{fn_b} → {fn_d} kasus",
                                "left": "center", "top": "37%",
                                "textStyle": {"color": DENSENET_COLOR, "fontSize": 28, "fontWeight": 700, "fontFamily": FONT},
                                "subtextStyle": {"color": MUTED, "fontSize": 12, "fontFamily": FONT},
                            },
                            series=[{
                                "type": "pie", "radius": ["60%", "76%"], "center": ["50%", "45%"],
                                "padAngle": 4,
                                "itemStyle": {"borderRadius": 8},
                                "label": {"formatter": "{c} kasus", "color": MUTED, "fontSize": 12, "fontWeight": 600},
                                "emphasis": {
                                    "scale": True, "scaleSize": 10,
                                    "itemStyle": {"shadowBlur": 18, "shadowColor": "rgba(0, 113, 227, 0.28)"},
                                    "label": {"fontSize": 13, "fontWeight": 700},
                                },
                                "data": [
                                    {"value": fn_b, "name": "CNN Baseline", "itemStyle": {"color": CNN_COLOR}},
                                    {"value": fn_d, "name": "DenseNet121", "itemStyle": {"color": DENSENET_COLOR}},
                                ],
                            }],
                        ), "w-full h-80")

                insight_carousel("Insight Evaluasi Model", [
                    ("DenseNet121 · ROC-AUC lebih tinggi",
                     f"ROC-AUC OvR sebesar {DN['auc']:.4f}, dibanding {BASE['auc']:.4f} pada CNN Baseline."),
                    ("DenseNet121 · Lebih sedikit tumor terbaca notumor",
                     f"Jumlah citra tumor yang diprediksi sebagai notumor turun dari {fn_b} menjadi {fn_d} pada data uji."),
                    ("CNN Baseline · Recall glioma lebih tinggi",
                     f"Recall glioma CNN Baseline {KL['baseline']['glioma']:.2%}, dibanding {KL['densenet']['glioma']:.2%} pada DenseNet121."),
                ])

                with card("Detail Metrik per Kelas", "Precision, Recall, F1-Score, dan jumlah FN ke kelas 'notumor'"):
                    rows = []
                    for cls in CLASSES:
                        b, d = PC[cls]["baseline"], PC[cls]["densenet"]
                        dr_cls = "pill pill-amber" if d["r"] < b["r"] - 0.02 else ("val-strong" if d["r"] >= 0.99 else "")
                        if d["fn"] is None:
                            dfn_cls = "val-muted"
                        elif d["fn"] == 0:
                            dfn_cls = "pill pill-green"
                        elif b["fn"] is not None and d["fn"] < b["fn"]:
                            dfn_cls = "pill pill-blue"
                        else:
                            dfn_cls = ""
                        rows.append({
                            "c": cls.capitalize(),
                            "bp": f"{b['p']:.4f}", "br": f"{b['r']:.4f}", "bf": f"{b['f']:.4f}",
                            "bfn": "—" if b["fn"] is None else str(b["fn"]),
                            "dp": f"{d['p']:.4f}", "dr": f"{d['r']:.4f}", "df": f"{d['f']:.4f}",
                            "dfn": "—" if d["fn"] is None else str(d["fn"]),
                            "dr_cls": dr_cls, "dfn_cls": dfn_cls,
                        })
                    cols = [{"name": "c", "label": "Kelas", "field": "c", "align": "left"}]
                    for pre, tag, is_dn in [("b", "CNN", False), ("d", "DenseNet", True)]:
                        for k, lbl in [("p", "P"), ("r", "R"), ("f", "F1"), ("fn", "FN→no")]:
                            col = {"name": pre + k, "label": f"{lbl} ({tag})", "field": pre + k, "align": "right"}
                            col["headerClasses"] = col["classes"] = "model-densenet" if is_dn else "model-cnn"
                            cols.append(col)
                    tbl_pc = ui.table(columns=cols, rows=rows, row_key="c") \
                        .props("flat separator=horizontal").classes("w-full")
                    ui.button("Unduh metrik per kelas CSV", icon="download",
                              on_click=lambda: download_metrics(tbl_pc, "mri-metrik-per-kelas.csv")) \
                        .props("outline no-caps color=primary")
                    tbl_pc.add_slot("body-cell-dr", """
                        <q-td :props="props" class="model-densenet">
                            <span :class="props.row.dr_cls">{{ props.value }}</span>
                        </q-td>
                    """)
                    tbl_pc.add_slot("body-cell-dfn", """
                        <q-td :props="props" class="model-densenet">
                            <span :class="props.row.dfn_cls">{{ props.value }}</span>
                        </q-td>
                    """)

                notice(
                    "Keterbatasan Model · Trade-off pada Kelas Glioma",
                    f"Recall glioma menurun dari {KL['baseline']['glioma']:.4f} (CNN Baseline) menjadi "
                    f"{KL['densenet']['glioma']:.4f} (DenseNet121) — 89 citra glioma salah kelas (naik dari 68). "
                    "Kemiripan morfologis dengan meningioma kemungkinan berkontribusi dan perlu ditelaah lebih lanjut. "
                    "DenseNet121 unggul pada pituitary dan penurunan total FN ke notumor, namun lebih lemah pada glioma.",
                    tone="amber",
                )

            # ================= 05 GRAD-CAM =================
            with ui.tab_panel(t5), ui.element("div").classes("stack enter-anim"):
                hero(
                    "Interpretabilitas Grad-CAM",
                    "Visualisasi area citra MRI yang paling memengaruhi keputusan model DenseNet121.",
                )

                notice(
                    "Panduan Inspeksi Visual",
                    "Periksa apakah aktivasi panas berpusat pada area lesi tumor, bukan pada tepi tengkorak "
                    "atau latar belakang citra.",
                    tone="blue",
                    sub="Klik gambar mana saja untuk memperbesar. Grad-CAM adalah alat inspeksi model, bukan bukti validasi klinis.",
                )

                with card("Contoh Prediksi Benar", "Aktivasi terfokus pada area lesi di keempat kelas"):
                    figure("06_gradcam_benar.png", "Grad-CAM — Contoh Prediksi Benar", max_w=880)

                with card("Contoh Prediksi Salah", "Kasus misclassified untuk analisis kegagalan model"):
                    figure("07_gradcam_salah.png", "Grad-CAM — Contoh Prediksi Salah", max_w=880)

            # ================= 06 UJI PREDIKSI LIVE =================
            with ui.tab_panel(t6), ui.element("div").classes("stack enter-anim"):
                hero(
                    "Uji Prediksi Live",
                    "Unggah 1 citra MRI otak untuk melihat kelas prediksi, confidence score, dan peta Grad-CAM secara langsung.",
                )

                pred_state: dict = {
                    "env": check_environment(BASE_DIR),
                    "selected_model": None,
                    "preprocess": "auto",
                    "file_bytes": None,
                    "file_name": None,
                    "file_mime": "image/jpeg",
                    "result": None,
                    "error": None,
                    "running": False,
                }
                if pred_state["env"]["models"]:
                    pred_state["selected_model"] = str(pred_state["env"]["models"][0])
                inference_lock = asyncio.Lock()
                comparison_results = []
                comparison_running = False

                def comparison_models():
                    available = pred_state["env"]["models"]
                    cnn = next((p for p in available if "cnn" in p.stem.lower()), None)
                    densenet = next((p for p in available if "densenet" in p.stem.lower()), None)
                    return [("CNN Baseline", cnn), ("DenseNet121", densenet)]

                async def compare_current_image():
                    nonlocal comparison_running
                    raw = pred_state["file_bytes"]
                    models = comparison_models()
                    if comparison_running or not raw or not pred_state["env"]["ready_libs"] or not all(p for _, p in models):
                        return
                    comparison_running = True
                    comparison_results.clear()
                    comparison_panel.refresh()
                    try:
                        async with inference_lock:
                            for title, model in models:
                                if pred_state["file_bytes"] is not raw:
                                    break
                                try:
                                    result = await run.io_bound(predict_and_gradcam, model, raw, "auto")
                                except Exception as exc:
                                    result = {"error": str(exc)}
                                if pred_state["file_bytes"] is raw:
                                    comparison_results.append((title, model.name, result))
                                    comparison_panel.refresh()
                    finally:
                        comparison_running = False
                        comparison_panel.refresh()

                def refresh_env():
                    pred_state["env"] = check_environment(BASE_DIR)
                    models_found = pred_state["env"]["models"]
                    if models_found and pred_state["selected_model"] not in {str(p) for p in models_found}:
                        pred_state["selected_model"] = str(models_found[0])
                    elif not models_found:
                        pred_state["selected_model"] = None
                    status_bar.refresh()
                    result_panel.refresh()
                    gradcam_live_panel.refresh()
                    comparison_panel.refresh()

                async def run_live_inference():
                    env = pred_state["env"]
                    if not (pred_state["file_bytes"] and env["ready_libs"] and pred_state["selected_model"]):
                        result_panel.refresh()
                        gradcam_live_panel.refresh()
                        return
                    pred_state["running"] = True
                    pred_state["error"] = None
                    result_panel.refresh()
                    try:
                        model = Path(pred_state["selected_model"])
                        raw = pred_state["file_bytes"]
                        preprocess = pred_state["preprocess"]
                        async with inference_lock:
                            res = await run.io_bound(predict_and_gradcam, model, raw, preprocess)
                        pred_state["result"] = res
                    except Exception as exc:
                        pred_state["result"] = None
                        pred_state["error"] = str(exc)
                    finally:
                        pred_state["running"] = False
                        result_panel.refresh()
                        gradcam_live_panel.refresh()

                async def predict_image(raw: bytes, name: str, mime: str):
                    pred_state["file_bytes"] = raw
                    pred_state["file_name"] = name
                    pred_state["file_mime"] = mime
                    pred_state["result"] = None
                    pred_state["error"] = None
                    comparison_results.clear()
                    comparison_panel.refresh()
                    preview_panel.refresh()
                    await run_live_inference()

                async def handle_upload(e: UploadEventArguments):
                    await predict_image(await e.file.read(), e.file.name, e.file.content_type or "image/jpeg")

                async def try_example():
                    sample = BASE_DIR / "demo" / "contoh-mri-meningioma.png"
                    try:
                        raw = sample.read_bytes()
                    except OSError:
                        ui.notify("File citra contoh tidak dapat dibaca.", type="negative")
                        return
                    await predict_image(raw, sample.name, "image/png")

                # --- Bar Status & Kontrol Model ---
                @ui.refreshable
                def status_bar():
                    env = pred_state["env"]
                    models_found = env["models"]
                    with ui.card().props("flat").classes("card"):
                        with ui.row().classes("w-full items-center justify-between gap-4 flex-wrap"):
                            with ui.row().classes("items-center gap-2 flex-wrap"):
                                ui.label("Status Engine").classes("card-title mr-2")
                                ui.label(
                                    "TensorFlow · Siap" if env["ready_libs"] else "TensorFlow · Belum terpasang"
                                ).classes(f"pill {'pill-green' if env['ready_libs'] else 'pill-amber'}")
                                ui.label(
                                    f"{len(models_found)} checkpoint (.keras) ditemukan" if models_found
                                    else "Belum ada file .keras di folder MRI_Dashboard"
                                ).classes(f"pill {'pill-blue' if models_found else 'pill-gray'}")

                            with ui.row().classes("items-center gap-3 flex-wrap"):
                                if models_found:
                                    m_opts = {str(p): p.name for p in models_found}
                                    ui.select(
                                        m_opts, value=pred_state["selected_model"], label="Model",
                                        on_change=lambda e: (pred_state.update(selected_model=e.value), ui.timer(0.01, run_live_inference, once=True)),
                                    ).props("dense outlined").classes("w-56")
                                ui.select(
                                    {
                                        "auto": "Otomatis (deteksi layer)",
                                        "densenet": "DenseNet preprocess_input",
                                        "rescale_01": "Rescale [0, 1]",
                                        "raw_255": "Raw [0, 255]",
                                    },
                                    value=pred_state["preprocess"],
                                    label="Preprocessing",
                                    on_change=lambda e: (pred_state.update(preprocess=e.value), ui.timer(0.01, run_live_inference, once=True)),
                                ).props("dense outlined").classes("w-52")
                                ui.button("Periksa Ulang", icon="refresh", on_click=refresh_env) \
                                    .props("flat no-caps dense color=primary")

                status_bar()

                # --- Workspace 2 Kolom: Upload | Prediksi + Confidence ---
                with grid(2):
                    with card("Unggah Citra MRI", "Format JPG, PNG, BMP, atau WEBP (maks. 15 MB)"):
                        ui.upload(
                            label="Pilih atau seret file citra MRI ke sini",
                            auto_upload=True,
                            max_file_size=15_000_000,
                            on_upload=handle_upload,
                        ).props("accept='.jpg,.jpeg,.png,.bmp,.webp' flat no-thumbnails").classes("apple-upload")
                        ui.button("Coba citra contoh", icon="image", on_click=try_example) \
                            .props("outline no-caps color=primary")

                        @ui.refreshable
                        def preview_panel():
                            if not pred_state["file_bytes"]:
                                with ui.element("div").classes("preview-box"):
                                    ui.label("Belum ada citra yang diunggah").classes("card-title")
                                    ui.label("Unggah 1 citra MRI (glioma, meningioma, pituitary, atau notumor) untuk diuji.").classes("card-sub text-center")
                                return
                            b64_url = f"data:{pred_state['file_mime']};base64," + base64.b64encode(pred_state["file_bytes"]).decode("ascii")
                            dims = image_meta_fallback(pred_state["file_bytes"])
                            dim_txt = f"{dims[0]}×{dims[1]} px · " if dims else ""
                            kb = len(pred_state["file_bytes"]) / 1024.0
                            with ui.element("div").classes("preview-box"):
                                ui.html(
                                    f'<img src="{b64_url}" alt="{pred_state["file_name"]}" class="preview-img">',
                                    sanitize=False,
                                ).on("click", lambda: open_lightbox(b64_url, f"Citra Unggahan — {pred_state['file_name']}"))
                                ui.label(f"{pred_state['file_name']} · {dim_txt}{kb:.1f} KB").classes("kpi-sub")

                        preview_panel()

                    with card("Hasil Prediksi & Confidence Score", "Probabilitas softmax pada keempat kelas"):
                        @ui.refreshable
                        def result_panel():
                            tab_charts["prediksi"].clear()
                            env = pred_state["env"]

                            if pred_state["running"]:
                                with ui.element("div").classes("preview-box"):
                                    ui.spinner(size="md", color="primary")
                                    ui.label("Menjalankan inferensi model & menghitung Grad-CAM...").classes("card-sub")
                                return

                            if pred_state["error"]:
                                notice("Gagal Menjalankan Inferensi", pred_state["error"], tone="red")
                                return

                            if pred_state["result"]:
                                res = pred_state["result"]
                                cls = res["predicted_class"]
                                conf = res["confidence"]
                                is_tumor = cls != "notumor"

                                with ui.row().classes("w-full items-center justify-between gap-2 flex-wrap"):
                                    with ui.column().classes("gap-0"):
                                        ui.label("Kelas Prediksi").classes("kpi-label")
                                        ui.label(cls.capitalize()).classes("pred-big")
                                    ui.label(f"Confidence {conf * 100:.2f}%").classes(
                                        f"pill {'pill-blue' if conf >= 0.8 else 'pill-amber'}"
                                    )

                                notice(
                                    "Indikasi Tumor — Prioritas Rujukan Radiolog" if is_tumor else "Skrining Negatif — Tidak Terdeteksi Tumor",
                                    (
                                        f"Model memprediksi lesi tipe {cls} dengan keyakinan {conf*100:.2f}%. "
                                        "Tetap wajib dikonfirmasi oleh dokter spesialis radiologi."
                                        if is_tumor else
                                        f"Model memprediksi tidak ada tumor (notumor) dengan keyakinan {conf*100:.2f}%. "
                                        "Bila gejala klinis kuat, tetap lakukan evaluasi medis lanjutan."
                                    ),
                                    tone="red" if is_tumor else "green",
                                )

                                reg_chart("prediksi", confidence_bar_opt(res["probs"]), "w-full h-52")

                                with ui.element("div").classes("kv-list"):
                                    for k_m, v_m in [
                                        ("Model & Parameter", f"{res['model_name']} ({fmt_int(res['params'])})"),
                                        ("Input & Preprocessing", f"{res['input_size']} · {res['preprocess_used']}"),
                                        ("Waktu Inferensi", f"{res['latency_ms']:.1f} ms"),
                                    ]:
                                        with ui.element("div").classes("kv-row"):
                                            ui.label(k_m).classes("kv-k")
                                            ui.label(v_m).classes("kv-v")
                                return

                            # Belum siap inferensi nyata (tidak ada .keras atau TensorFlow belum terpasang)
                            if not env["ready_libs"] or not env["models"]:
                                notice(
                                    "Aktivasi Inferensi Nyata (2 Langkah)",
                                    "Dashboard ini tidak mengarang prediksi palsu. Untuk mengaktifkan prediksi live + Grad-CAM nyata:",
                                    tone="blue",
                                )
                                with ui.element("div").classes("kv-list"):
                                    for step_t, step_d in [
                                        ("1. Letakkan file checkpoint model",
                                         "Salin best_densenet121.keras (dan/atau best_cnn_baseline.keras) dari Colab/Kaggle ke folder MRI_Dashboard/"),
                                        ("2. Jalankan dengan TensorFlow",
                                         "uv run --with nicegui --with tensorflow --with pillow --with numpy app.py"),
                                    ]:
                                        with ui.element("div").classes("point-row"):
                                            ui.label(step_t).classes("point-title")
                                            ui.label(step_d).classes("point-desc")
                                if pred_state["file_bytes"]:
                                    notice(
                                        "Citra Siap Diuji",
                                        f"File '{pred_state['file_name']}' sudah diterima. Setelah file .keras diletakkan dan "
                                        "TensorFlow terpasang, klik 'Periksa Ulang' untuk langsung mendapatkan hasil prediksi.",
                                        tone="amber",
                                    )
                                return

                            with ui.element("div").classes("preview-box"):
                                ui.label("Menunggu citra MRI").classes("card-title")
                                ui.label("Engine TensorFlow & model .keras sudah siap. Unggah citra di panel kiri untuk memulai prediksi.").classes("card-sub text-center")

                        result_panel()

                # --- Panel Grad-CAM Live (3 kolom simetris) ---
                @ui.refreshable
                def gradcam_live_panel():
                    res = pred_state["result"]
                    with card(
                        "Grad-CAM Live",
                        f"Layer aktivasi: {res['gradcam_layer']}" if (res and res.get("gradcam_layer"))
                        else "Menampilkan Citra Asli, Heatmap Grad-CAM, dan Overlay setelah prediksi berjalan",
                    ):
                        if not res:
                            with ui.element("div").classes("preview-box"):
                                ui.label("Peta aktivasi Grad-CAM akan muncul di sini setelah citra MRI diprediksi.").classes("card-sub text-center")
                            return

                        if res.get("gradcam_error") or not res.get("overlay_b64"):
                            notice("Catatan Grad-CAM", res.get("gradcam_error") or "Heatmap tidak tersedia untuk arsitektur ini.", tone="amber")
                            return

                        with grid(3):
                            for lbl_g, b64_g in [
                                ("Citra Input (Resized)", res["orig_b64"]),
                                ("Heatmap Grad-CAM", res["heatmap_b64"]),
                                (f"Overlay · Prediksi: {res['predicted_class'].capitalize()}", res["overlay_b64"]),
                            ]:
                                with ui.column().classes("gap-2 w-full"):
                                    ui.label(lbl_g).classes("kpi-label")
                                    figure(b64_g, lbl_g)

                gradcam_live_panel()

                @ui.refreshable
                def comparison_panel():
                    with card("Perbandingan Prediksi", "Kedua model memakai citra yang sama dengan preprocessing otomatis."):
                        compare_button = ui.button("Bandingkan kedua model", icon="compare", on_click=compare_current_image) \
                            .props("outline no-caps color=primary")
                        if not (pred_state["file_bytes"] and pred_state["env"]["ready_libs"]
                                and all(p for _, p in comparison_models())) or comparison_running:
                            compare_button.disable()
                        if comparison_running:
                            ui.label("Menjalankan perbandingan…").classes("card-sub")
                        elif not all(p for _, p in comparison_models()):
                            ui.label("Perbandingan memerlukan checkpoint CNN dan DenseNet.").classes("card-sub")

                        if comparison_results:
                            with grid(2):
                                for title, checkpoint, result in comparison_results:
                                    model_class = "model-cnn" if title == "CNN Baseline" else "model-densenet"
                                    with card(title, checkpoint, model_class=model_class):
                                        if "error" in result:
                                            notice("Inferensi gagal", result["error"])
                                            continue
                                        ui.label(f"Prediksi: {result['predicted_class'].capitalize()}").classes("card-title")
                                        ui.label(f"Latensi inferensi: {result['latency_ms']:,.1f} ms").classes("card-sub")
                                        ui.table(columns=[
                                            {"name": "kelas", "label": "Kelas", "field": "kelas", "align": "left"},
                                            {"name": "skor", "label": "Skor", "field": "skor", "align": "right"},
                                        ], rows=[{"kelas": cls.capitalize(), "skor": f"{score:.2%}"}
                                                 for cls, score in result["probs"].items()], row_key="kelas") \
                                            .props("flat hide-bottom").classes("w-full")
                                        if result.get("overlay_b64"):
                                            figure(result["heatmap_b64"], f"Heatmap Grad-CAM {title}")
                                            figure(result["overlay_b64"], f"Overlay Grad-CAM {title}")
                                        else:
                                            ui.label(result.get("gradcam_error") or "Grad-CAM tidak tersedia.").classes("card-sub")

                comparison_panel()

        ui.label("Metrik dan visualisasi diambil langsung dari output notebook MRI_Brain_Tumor.ipynb.").classes("footer w-full")


ui.run(title="MRI Tumor Otak — Evaluasi Model", port=int(os.getenv("MRI_PORT", "8080")), reload=False,
       show=(os.getenv("MRI_HEADLESS") != "1"))
