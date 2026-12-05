
# ============================================================
# Glaucoma AI - FastAPI Backend
# EfficientNet-B0 Five-Fold Ensemble
# ============================================================
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import io
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from PIL import Image
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import models


# ------------------------------------------------------------
# تنظیمات اصلی
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    PROJECT_DIR
    / "models"
    / "EfficientNetB0"
)


IMAGE_SIZE = 224
NUM_CLASSES = 2
NUM_FOLDS = 5

CLASS_NAMES = {
    0: "healthy",
    1: "glaucoma"
}

CLASS_NAMES_FA = {
    0: "سالم",
    1: "گلوکوم"
}

# آستانه پیش‌فرض مطابق تنظیمات آزمایش
CLASSIFICATION_THRESHOLD = 0.5

# اجرای CPU در صورت نبود GPU
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# مقادیر نرمال‌سازی ImageNet
NORMALIZE_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

NORMALIZE_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)


# ------------------------------------------------------------
# ساخت برنامه FastAPI
# ------------------------------------------------------------

app = FastAPI(
    title="Glaucoma AI API",
    description="EfficientNet-B0 Five-Fold Ensemble Prediction",
    version="1.0.0"
)

# اجازه ارتباط فرانت‌اند React با بک‌اند
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------
# متغیرهای مدل‌ها
# مدل‌ها فقط یک بار در حافظه بارگذاری می‌شوند.
# ------------------------------------------------------------

loaded_models = None
models_loading = False


# ------------------------------------------------------------
# ساخت معماری EfficientNet-B0
# ------------------------------------------------------------

def create_model():

    # ساخت EfficientNet-B0 بدون دریافت وزن‌های ImageNet
    # چون وزن‌های آموزش‌دیده خودمان را بارگذاری می‌کنیم.
    model = models.efficientnet_b0(weights=None)

    # جایگزینی لایه طبقه‌بندی با دو خروجی
    model.classifier[1] = nn.Linear(
        in_features=1280,
        out_features=NUM_CLASSES
    )

    return model


# ------------------------------------------------------------
# بارگذاری پنج Checkpoint آموزش‌دیده
# ------------------------------------------------------------

def load_models():

    global loaded_models, models_loading

    if loaded_models is not None:
        return loaded_models

    if models_loading:
        raise RuntimeError("Models are currently loading.")

    models_loading = True

    model_list = []

    try:

        for fold in range(1, NUM_FOLDS + 1):

            checkpoint_path = (
                MODEL_DIR
                / f"fold_{fold}"
                / "best_model.pth"
            )

            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                )

            # ساخت معماری مدل
            model = create_model()

            # خواندن Checkpoint
            checkpoint = torch.load(
                checkpoint_path,
                map_location=DEVICE,
                weights_only=False
            )

            # استخراج وزن‌ها با پشتیبانی از هر دو ساختار ذخیره‌سازی
            if "model_state" in checkpoint:
                state_dict = checkpoint["model_state"]

            elif "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]

            else:
                raise KeyError(
                    f"No model weights found in {checkpoint_path}. "
                    f"Available keys: {list(checkpoint.keys())}"
                )

            # بارگذاری دقیق وزن‌های آموزش‌دیده
            model.load_state_dict(
                state_dict,
                strict=True
            )

            # انتقال مدل به دستگاه اجرا
            model.to(DEVICE)

            # قرار دادن مدل در حالت ارزیابی
            model.eval()

            model_list.append(model)

            print(
                f"Fold {fold} loaded successfully | "
                f"Best epoch: {checkpoint.get('epoch', 'Unknown')}"
            )

        loaded_models = model_list

        return loaded_models

    finally:
        models_loading = False


# ------------------------------------------------------------
# پیش‌پردازش تصویر مطابق تنظیمات آزمایش
# ------------------------------------------------------------

def preprocess_image(image):

    # تبدیل تصویر به RGB
    image = image.convert("RGB")

    original_width, original_height = image.size

    if original_width <= 0 or original_height <= 0:
        raise ValueError("Invalid image dimensions.")

    # محاسبه ضریب تغییر اندازه با حفظ نسبت ابعاد
    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height
    )

    new_width = max(
        1,
        int(round(original_width * scale))
    )

    new_height = max(
        1,
        int(round(original_height * scale))
    )

    # تغییر اندازه با روش Bilinear
    resized_image = image.resize(
        (new_width, new_height),
        resample=Image.Resampling.BILINEAR
    )

    # ایجاد بوم سیاه 224 در 224
    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (0, 0, 0)
    )

    # محاسبه محل قرارگیری تصویر در مرکز بوم
    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2

    # قرار دادن تصویر در مرکز
    canvas.paste(
        resized_image,
        (left, top)
    )

    # تبدیل تصویر به آرایه NumPy
    image_array = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    # نرمال‌سازی کانال‌های RGB
    image_array = (
        image_array - NORMALIZE_MEAN
    ) / NORMALIZE_STD

    # تبدیل HWC به CHW
    image_array = np.transpose(
        image_array,
        (2, 0, 1)
    )

    # تبدیل به Tensor
    image_tensor = torch.from_numpy(
        image_array.copy()
    ).float()

    # اضافه کردن بعد Batch
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(DEVICE)


# ------------------------------------------------------------
# پیش‌بینی با Ensemble پنج مدل
# ------------------------------------------------------------

def predict_ensemble(image_tensor):

    models_list = load_models()

    fold_probabilities = []

    with torch.inference_mode():

        for model in models_list:

            # دریافت خروجی خام مدل
            logits = model(image_tensor)

            # تبدیل خروجی به احتمال دو کلاس
            probabilities = torch.softmax(
                logits,
                dim=1
            )

            fold_probabilities.append(
                probabilities[0].cpu().numpy()
            )

    # آرایه احتمال‌های پنج مدل
    fold_probabilities = np.asarray(
        fold_probabilities,
        dtype=np.float64
    )

    # میانگین احتمال‌های پنج مدل
    ensemble_probabilities = np.mean(
        fold_probabilities,
        axis=0
    )

    return (
        ensemble_probabilities,
        fold_probabilities
    )



def generate_ensemble_gradcam(image_tensor, original_image, target_class):
    """
    Generate a consensus Grad-CAM from all five EfficientNet-B0 folds.
    Returns the original image, heatmap and overlay as Base64 PNG strings.
    """

    models_list = load_models()
    cam_maps = []

    for model in models_list:
        activations = []
        gradients = []

        target_layer = model.features[-1]

        def forward_hook(module, inputs, output):
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            model.zero_grad(set_to_none=True)

            with torch.enable_grad():
                input_tensor = image_tensor.detach().clone().requires_grad_(True)
                logits = model(input_tensor)
                score = logits[:, target_class].sum()
                score.backward()

            activation = activations[0].detach()
            gradient = gradients[0].detach()

            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation).sum(dim=1, keepdim=True)
            cam = torch.relu(cam)

            cam = torch.nn.functional.interpolate(
                cam,
                size=(IMAGE_SIZE, IMAGE_SIZE),
                mode="bilinear",
                align_corners=False
            )

            cam = cam[0, 0].cpu().numpy()

            cam_min = float(cam.min())
            cam_max = float(cam.max())

            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)

            cam_maps.append(cam)

        finally:
            forward_handle.remove()
            backward_handle.remove()
            model.zero_grad(set_to_none=True)

    # Combine the five normalized CAM maps
    ensemble_cam = np.mean(cam_maps, axis=0)

    # Reconstruct the preprocessing geometry
    original_width, original_height = original_image.size

    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height
    )

    new_width = max(1, int(round(original_width * scale)))
    new_height = max(1, int(round(original_height * scale)))

    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2

    # Remove padding from the CAM
    cropped_cam = ensemble_cam[
        top:top + new_height,
        left:left + new_width
    ]

    # Resize CAM to original image dimensions
    cam_image = Image.fromarray(
        np.uint8(np.clip(cropped_cam, 0, 1) * 255)
    ).resize(
        (original_width, original_height),
        Image.Resampling.BILINEAR
    )

    heatmap = np.asarray(cam_image, dtype=np.float32) / 255.0

    # Prepare original image
    original_array = np.asarray(
        original_image.convert("RGB"),
        dtype=np.float32
    ) / 255.0

    # Create colored heatmap
    colored_heatmap = plt.get_cmap("jet")(heatmap)[..., :3]

    # Create overlay
    overlay = (
        0.55 * original_array +
        0.45 * colored_heatmap
    )
    overlay = np.clip(overlay, 0, 1)

    # Render result
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original_array)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Five-Fold Grad-CAM")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")
    axes[2].axis("off")

    plt.tight_layout()

    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=120,
        bbox_inches="tight"
    )
    plt.close(fig)

    buffer.seek(0)

    encoded_image = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    buffer.close()

    return {
        "available": True,
        "image_base64": encoded_image,
        "format": "image/png",
        "method": "Five-Fold Consensus Grad-CAM",
        "models_used": len(cam_maps)
    }

# ------------------------------------------------------------
# مسیر بررسی وضعیت API
# ------------------------------------------------------------

@app.get("/api/status")
def get_status():

    checkpoint_status = {}

    for fold in range(1, NUM_FOLDS + 1):

        checkpoint_path = (
            MODEL_DIR
            / f"fold_{fold}"
            / "best_model.pth"
        )

        checkpoint_status[f"fold_{fold}"] = (
            checkpoint_path.is_file()
        )

    return {
        "status": "ok",
        "project": "Glaucoma AI",
        "architecture": "EfficientNet-B0",
        "ensemble_models": NUM_FOLDS,
        "device": str(DEVICE),
        "models_loaded": loaded_models is not None,
        "checkpoints": checkpoint_status
    }


# ------------------------------------------------------------
# مسیر اصلی تحلیل تصویر
# ------------------------------------------------------------

@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...)
):

    start_time = time.perf_counter()

    # بررسی فرمت فایل
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are supported."
        )

    try:

        # خواندن فایل تصویر
        image_bytes = await file.read()

        # محدودیت حجم ۱۵ مگابایت
        if len(image_bytes) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size exceeds 15 MB."
            )

        if len(image_bytes) == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        # باز کردن تصویر بدون تغییر فایل اصلی
        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image.load()

        original_width, original_height = image.size

        # تبدیل به RGB برای پیش‌پردازش
        image = image.convert("RGB")

        # آماده‌سازی ورودی مدل
        image_tensor = preprocess_image(image)

        # اجرای Ensemble
        ensemble_probs, fold_probs = predict_ensemble(
            image_tensor
        )

        # احتمال هر کلاس
        healthy_probability = float(
            ensemble_probs[0]
        )

        glaucoma_probability = float(
            ensemble_probs[1]
        )

        # تصمیم طبقه‌بندی بر اساس آستانه ۰٫۵
        predicted_class = (
            1
            if glaucoma_probability >= CLASSIFICATION_THRESHOLD
            else 0
        )
        
        # Generate Five-Fold Ensemble Grad-CAM
        gradcam_result = {
            "available": False,
            "error": None
        }

        try:
            gradcam_result = generate_ensemble_gradcam(
                image_tensor=image_tensor,
                original_image=image,
                target_class=predicted_class
            )

        except Exception as gradcam_error:
            print(f"Grad-CAM generation failed: {gradcam_error}")

            gradcam_result = {
                "available": False,
                "error": str(gradcam_error)
            }


        # محاسبه زمان پیش‌بینی
        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        # احتمال‌های هر Fold
        fold_results = []

        for index, probabilities in enumerate(
            fold_probs,
            start=1
        ):

            fold_results.append({
                "fold": index,
                "healthy_probability": float(
                    probabilities[0]
                ),
                "glaucoma_probability": float(
                    probabilities[1]
                )
            })

        # پاسخ نهایی API
        return {

            "success": True,

            "model": "EfficientNet-B0 Five-Fold Ensemble",

            "architecture": "EfficientNet-B0",

            "predicted_class": predicted_class,

            "predicted_label": CLASS_NAMES[predicted_class],

            "predicted_label_fa": CLASS_NAMES_FA[predicted_class],

            "probabilities": {
                "healthy": healthy_probability,
                "glaucoma": glaucoma_probability
            },

            "probabilities_percent": {
                "healthy": round(
                    healthy_probability * 100,
                    2
                ),
                "glaucoma": round(
                    glaucoma_probability * 100,
                    2
                )
            },

            "threshold": CLASSIFICATION_THRESHOLD,

            "fold_predictions": fold_results,
            "gradcam": gradcam_result,

            "image_info": {
                "filename": file.filename,
                "width": original_width,
                "height": original_height,
                "input_size": IMAGE_SIZE
            },

            "inference_time_ms": round(
                inference_time,
                2
            ),

            "device": str(DEVICE),

            "warning": (
                "این خروجی صرفاً برای پژوهش است و "
                "جایگزین تشخیص پزشک متخصص نیست."
            )
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )


# ------------------------------------------------------------
# اجرای مستقیم سرور در صورت اجرای فایل
# ------------------------------------------------------------

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
