"""
Modul inferensi & Grad-CAM untuk Demo Prediksi Live pada Dashboard MRI Tumor Otak.
- Diimpor secara lazy agar dashboard tetap ringan & cepat meski TensorFlow belum terpasang.
- Mendukung model .keras / .h5 baik CNN flat maupun Transfer Learning (DenseNet121 nested backbone).
"""

from __future__ import annotations

import base64
import importlib.util
import io
import struct
import time
from pathlib import Path
from typing import Any

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
_MODEL_CACHE: dict[str, dict[str, Any]] = {}


def check_environment(base_dir: Path) -> dict[str, Any]:
    """Periksa ketersediaan TensorFlow/Keras, Pillow, NumPy, dan file checkpoint .keras/.h5."""
    has_tf = importlib.util.find_spec("tensorflow") is not None
    has_keras = importlib.util.find_spec("keras") is not None
    has_pil = importlib.util.find_spec("PIL") is not None
    has_np = importlib.util.find_spec("numpy") is not None

    candidates: list[Path] = []
    for folder in (base_dir, base_dir / "models"):
        if folder.is_dir():
            for ext in ("*.keras", "*.h5"):
                candidates.extend(folder.glob(ext))

    # Urutkan agar model DenseNet Fine-Tuned muncul pertama sebagai default usulan
    def _rank(p: Path) -> tuple[int, str]:
        low = p.name.lower()
        if "densenet" in low and ("fine" in low or "ft" in low or "stage2" in low):
            return (0, low)
        if "densenet" in low:
            return (1, low)
        return (2, low)

    models = sorted({p.resolve() for p in candidates}, key=_rank)
    return {
        "tf": has_tf or has_keras,
        "pil": has_pil,
        "numpy": has_np,
        "ready_libs": (has_tf or has_keras) and has_pil and has_np,
        "models": models,
    }


def image_meta_fallback(data: bytes) -> tuple[int, int] | None:
    """Baca dimensi PNG/JPEG tanpa Pillow sebagai fallback ringan."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    if data.startswith(b"\xff\xd8"):
        idx = 2
        n = len(data)
        while idx < n - 9:
            if data[idx] != 0xFF:
                break
            marker = data[idx + 1]
            idx += 2
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[idx + 3 : idx + 7])
                return int(w), int(h)
            if idx + 2 > n:
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if seg_len < 2:
                break
            idx += seg_len
    return None


def _has_internal_rescaling(layer: Any) -> bool:
    """Deteksi apakah model sudah memiliki layer Rescaling / preprocess_input di dalamnya."""
    cls_name = layer.__class__.__name__.lower()
    lyr_name = getattr(layer, "name", "").lower()
    if "rescaling" in cls_name or "preprocess" in lyr_name:
        return True
    for sub in getattr(layer, "layers", []):
        if _has_internal_rescaling(sub):
            return True
    return False


def _layer_output_rank(layer: Any) -> int:
    shape = getattr(layer, "output_shape", None)
    if shape is None:
        out = getattr(layer, "output", None)
        shape = getattr(out, "shape", None)
    if isinstance(shape, list) and shape:
        shape = shape[0]
    try:
        return len(shape)
    except TypeError:
        return 0


def _is_preferred_cam_layer(layer: Any) -> bool:
    cls = layer.__class__.__name__.lower()
    return _layer_output_rank(layer) == 4 and any(k in cls for k in ("conv", "activation", "relu", "concat"))


def _find_last_4d_layer(model: Any) -> tuple[Any | None, Any | None]:
    """
    Cari layer fitur 4D terakhir (utamakan Conv/Activation/Concat di atas Pooling) untuk Grad-CAM.
    Mengembalikan (parent_backbone_or_None, target_layer).
    """
    fallback: tuple[Any | None, Any | None] = (None, None)
    for layer in reversed(getattr(model, "layers", [])):
        if getattr(layer, "layers", None):
            for sub in reversed(layer.layers):
                if _is_preferred_cam_layer(sub):
                    return layer, sub
                if fallback[1] is None and _layer_output_rank(sub) == 4:
                    fallback = (layer, sub)
        if _is_preferred_cam_layer(layer):
            return None, layer
        if fallback[1] is None and _layer_output_rank(layer) == 4:
            fallback = (None, layer)
    return fallback


def _input_hw(model: Any) -> tuple[int, int]:
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    if shape and len(shape) == 4 and shape[1] and shape[2]:
        return int(shape[1]), int(shape[2])
    return 224, 224


def load_model_cached(model_path: Path) -> dict[str, Any]:
    """Muat model Keras sekali lalu cache di memori."""
    key = str(model_path.resolve())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    import tensorflow as tf

    custom_objects = {
        "preprocess_input": tf.keras.applications.densenet.preprocess_input,
    }
    try:
        model = tf.keras.models.load_model(key, compile=False, safe_mode=False, custom_objects=custom_objects)
    except TypeError:
        model = tf.keras.models.load_model(key, compile=False, custom_objects=custom_objects)
    h, w = _input_hw(model)
    has_rescale = _has_internal_rescaling(model)
    backbone, conv_layer = _find_last_4d_layer(model)

    grad_fn = None
    if conv_layer is not None and backbone is None:
        grad_model = tf.keras.Model(inputs=model.inputs, outputs=[conv_layer.output, model.output])

        @tf.function(reduce_retracing=True)
        def _fast_infer_cam(x_t):
            with tf.GradientTape() as tape:
                conv_out, preds = grad_model(x_t, training=False)
                if isinstance(preds, (list, tuple)):
                    preds = preds[0]
                class_idx = tf.argmax(preds[0])
                loss = preds[:, class_idx]
            grads = tape.gradient(loss, conv_out)
            weights = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
            max_v = tf.reduce_max(cam)
            cam = tf.where(max_v > 1e-8, cam / max_v, cam)
            return preds[0], cam

        grad_fn = _fast_infer_cam

    @tf.function(reduce_retracing=True)
    def _fast_infer(x_t):
        out = model(x_t, training=False)
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out[0]

    info = {
        "model": model,
        "height": h,
        "width": w,
        "has_rescale": has_rescale,
        "backbone": backbone,
        "conv_layer": conv_layer,
        "grad_fn": grad_fn,
        "infer_fn": _fast_infer,
        "params": int(model.count_params()),
    }
    _MODEL_CACHE[key] = info
    return info


def _jet_rgb(norm_map: Any) -> Any:
    """Konversi peta 2D [0, 1] ke RGB Jet-like menggunakan NumPy murni (tanpa matplotlib/cv2)."""
    import numpy as np

    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def _img_to_b64(pil_img: Any) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _compute_gradcam(info: dict[str, Any], x_batch: Any, class_idx: int) -> tuple[Any | None, str | None, str | None]:
    """Hitung Grad-CAM baik untuk model flat maupun nested backbone (DenseNet121)."""
    import numpy as np
    import tensorflow as tf

    model = info["model"]
    backbone = info["backbone"]
    conv_layer = info["conv_layer"]
    if conv_layer is None:
        return None, None, "Layer konvolusi 4D tidak ditemukan untuk Grad-CAM."

    try:
        x_tensor = tf.convert_to_tensor(x_batch, dtype=tf.float32)

        if backbone is None:
            grad_model = tf.keras.Model(inputs=model.inputs, outputs=[conv_layer.output, model.output])
            with tf.GradientTape() as tape:
                conv_out, preds = grad_model(x_tensor, training=False)
                if isinstance(preds, list):
                    preds = preds[0]
                loss = preds[:, class_idx]
            grads = tape.gradient(loss, conv_out)
        else:
            # Jalankan layer sebelum backbone, lalu backbone ke conv_layer & output akhir, lalu head
            backbone_sub = tf.keras.Model(inputs=backbone.inputs, outputs=[conv_layer.output, backbone.output])
            idx_bb = model.layers.index(backbone)
            pre_layers = model.layers[:idx_bb]
            post_layers = model.layers[idx_bb + 1 :]

            with tf.GradientTape() as tape:
                t = x_tensor
                for lyr in pre_layers:
                    if lyr.__class__.__name__ == "InputLayer":
                        continue
                    t = lyr(t, training=False)
                conv_out, bb_out = backbone_sub(t, training=False)
                tape.watch(conv_out)
                t = bb_out
                for lyr in post_layers:
                    t = lyr(t, training=False)
                loss = t[:, class_idx]
            grads = tape.gradient(loss, conv_out)

        if grads is None:
            return None, conv_layer.name, "Gradien Grad-CAM bernilai None."

        weights = tf.reduce_mean(grads, axis=(0, 1, 2))
        cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
        cam = tf.nn.relu(cam).numpy()
        max_val = float(np.max(cam))
        if max_val > 1e-8:
            cam = cam / max_val
        return cam.astype(np.float32), conv_layer.name, None
    except Exception as exc:
        return None, conv_layer.name, f"Grad-CAM gagal dihitung: {exc}"


def predict_and_gradcam(model_path: Path, image_bytes: bytes, preprocess_mode: str = "auto") -> dict[str, Any]:
    """Jalankan inferensi nyata + Grad-CAM untuk 1 citra MRI."""
    import numpy as np
    import tensorflow as tf
    from PIL import Image

    info = load_model_cached(model_path)
    model = info["model"]
    h, w = info["height"], info["width"]

    img_orig = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    orig_w, orig_h = img_orig.size
    img_resized = img_orig.resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img_resized, dtype=np.float32)

    is_densenet = "densenet" in model_path.name.lower() or (
        info["backbone"] is not None and "densenet" in info["backbone"].name.lower()
    )
    if preprocess_mode == "auto":
        if info["has_rescale"]:
            x = arr.copy()
            used_prep = "Internal preprocessing layer (otomatis)"
        elif is_densenet:
            x = tf.keras.applications.densenet.preprocess_input(arr.copy())
            used_prep = "DenseNet preprocess_input (otomatis)"
        else:
            x = arr / 255.0
            used_prep = "Rescale [0, 1] (otomatis)"
    elif preprocess_mode == "densenet":
        x = tf.keras.applications.densenet.preprocess_input(arr.copy())
        used_prep = "DenseNet preprocess_input"
    elif preprocess_mode == "rescale_01":
        x = arr / 255.0
        used_prep = "Rescale [0, 1]"
    else:
        x = arr.copy()
        used_prep = "Raw [0, 255]"

    x_batch = np.expand_dims(x, axis=0)
    x_tensor = tf.convert_to_tensor(x_batch, dtype=tf.float32)

    t0 = time.perf_counter()
    cam = None
    conv_name = info["conv_layer"].name if info["conv_layer"] is not None else None
    cam_err = None

    if info.get("grad_fn") is not None:
        try:
            preds_t, cam_t = info["grad_fn"](x_tensor)
            logits = preds_t.numpy().astype(np.float64)
            cam = cam_t.numpy().astype(np.float32)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            cam_err = f"Grad-CAM gagal dihitung: {exc}"
            logits = info["infer_fn"](x_tensor).numpy().astype(np.float64)
            latency_ms = (time.perf_counter() - t0) * 1000.0
    else:
        logits = info["infer_fn"](x_tensor).numpy().astype(np.float64)
        latency_ms = (time.perf_counter() - t0) * 1000.0

    # Pastikan berbentuk probabilitas [0, 1] dengan jumlah 1
    if np.min(logits) < 0.0 or abs(float(np.sum(logits)) - 1.0) > 1e-2:
        ex = np.exp(logits - np.max(logits))
        probs = ex / np.sum(ex)
    else:
        probs = logits

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else f"class_{pred_idx}"
    confidence = float(probs[pred_idx])

    if cam is None and cam_err is None:
        cam, conv_name, cam_err = _compute_gradcam(info, x_batch, pred_idx)
    orig_b64 = _img_to_b64(img_resized)
    heatmap_b64 = None
    overlay_b64 = None

    if cam is not None:
        cam_img = Image.fromarray((cam * 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR)
        cam_up = np.asarray(cam_img, dtype=np.float32) / 255.0
        heat_rgb = _jet_rgb(cam_up)
        base_rgb = np.asarray(img_resized, dtype=np.float32)
        blend_rgb = np.clip(base_rgb * 0.58 + heat_rgb.astype(np.float32) * 0.42, 0, 255).astype(np.uint8)
        heatmap_b64 = _img_to_b64(Image.fromarray(heat_rgb))
        overlay_b64 = _img_to_b64(Image.fromarray(blend_rgb))

    return {
        "model_name": model_path.name,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(min(len(CLASS_NAMES), len(probs)))},
        "latency_ms": latency_ms,
        "orig_size": f"{orig_w}×{orig_h}",
        "input_size": f"{w}×{h}×3",
        "params": info["params"],
        "preprocess_used": used_prep,
        "gradcam_layer": conv_name,
        "gradcam_error": cam_err,
        "orig_b64": orig_b64,
        "heatmap_b64": heatmap_b64,
        "overlay_b64": overlay_b64,
    }
