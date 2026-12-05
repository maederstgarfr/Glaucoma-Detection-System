
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps
from torchvision.models import efficientnet_b0
from torchvision.transforms.functional import to_tensor, normalize

# --------------------------------------------------
# Configuration
# --------------------------------------------------

torch.set_num_threads(2)

PROJECT = Path(r"E:\Glaucoma_Local")

MODEL_DIR = PROJECT / "models" / "EfficientNetB0"

IMAGE_DIR = PROJECT / "datasets" / "ACRIMA" / "Database" / "Images"

OUTPUT_DIR = PROJECT / "experiments" / "GradCAM_Test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
NUM_FOLDS = 5

# --------------------------------------------------
# Model creation
# --------------------------------------------------

def create_model():

    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(1280, 2)

    return model


def load_checkpoint(model, fold):

    path = MODEL_DIR / f"fold_{fold}" / "best_model.pth"

    if not path.exists():
        raise FileNotFoundError(path)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        raise KeyError(
            f"Unknown checkpoint format in Fold {fold}"
        )

    model.load_state_dict(state_dict, strict=True)

    return model


# --------------------------------------------------
# Image preparation
# --------------------------------------------------

files = sorted(IMAGE_DIR.glob("*.jpg"))

if not files:
    raise RuntimeError("No ACRIMA images found.")

image_path = next(
    (p for p in files if p.name == "Im310_g_ACRIMA.jpg"),
    None
)

if image_path is None:
    raise FileNotFoundError("Test image not found.")

image = ImageOps.pad(
    Image.open(image_path).convert("RGB"),
    (224, 224)
)

x = to_tensor(image)

x = normalize(
    x,
    [0.485, 0.456, 0.406],
    [0.229, 0.224, 0.225]
).unsqueeze(0).to(DEVICE)

# --------------------------------------------------
# Phase 1: Ensemble prediction
# --------------------------------------------------

print("\nStarting five-fold ensemble prediction...")

start_time = time.time()

fold_probabilities = []

for fold in range(1, NUM_FOLDS + 1):

    model = create_model()

    model = load_checkpoint(model, fold)

    model.to(DEVICE)
    model.eval()

    with torch.no_grad():

        logits = model(x)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0].cpu().numpy()

    fold_probabilities.append(probabilities)

    print(
        f"Fold {fold}: "
        f"Healthy={probabilities[0]:.4f}, "
        f"Glaucoma={probabilities[1]:.4f}"
    )

    del model

fold_probabilities = np.asarray(
    fold_probabilities,
    dtype=np.float64
)

ensemble_probabilities = np.mean(
    fold_probabilities,
    axis=0
)

predicted_class = int(
    np.argmax(ensemble_probabilities)
)

print("\nEnsemble probabilities:")
print("Healthy:", round(ensemble_probabilities[0], 4))
print("Glaucoma:", round(ensemble_probabilities[1], 4))

print("Predicted class:", predicted_class)

# --------------------------------------------------
# Phase 2: Grad-CAM for each fold
# --------------------------------------------------

print("\nStarting five-fold Grad-CAM...")

fold_cams = []

for fold in range(1, NUM_FOLDS + 1):

    print(f"Processing Grad-CAM Fold {fold}...")

    model = create_model()

    model = load_checkpoint(model, fold)

    model.to(DEVICE)
    model.eval()

    activations = []
    gradients = []

    target_layer = model.features[-1]

    def forward_hook(module, inputs, output):

        activations.append(output)

        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    handle = target_layer.register_forward_hook(
        forward_hook
    )

    try:

        model.zero_grad(set_to_none=True)

        output = model(x)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        # Use the class predicted by the full ensemble
        score = probabilities[0, predicted_class]

        score.backward()

        activation = activations[0].detach()

        gradient = gradients[0].detach()

        weights = gradient.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * activation).sum(
            dim=1,
            keepdim=True
        )

        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().cpu().numpy()

        # Normalize each fold CAM
        cam = cam - cam.min()

        if cam.max() > 0:
            cam = cam / cam.max()

        fold_cams.append(cam)

    finally:

        handle.remove()

        del model

# --------------------------------------------------
# Phase 3: Combine five CAM maps
# --------------------------------------------------

fold_cams = np.asarray(
    fold_cams,
    dtype=np.float32
)

ensemble_cam = np.mean(
    fold_cams,
    axis=0
)

ensemble_cam = ensemble_cam - ensemble_cam.min()

if ensemble_cam.max() > 0:
    ensemble_cam = ensemble_cam / ensemble_cam.max()

# --------------------------------------------------
# Phase 4: Save visualization
# --------------------------------------------------

original = np.array(image)

plt.figure(figsize=(16, 5))

plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(ensemble_cam, cmap="jet")
plt.title("Five-Fold Ensemble Grad-CAM")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(original)
plt.imshow(
    ensemble_cam,
    cmap="jet",
    alpha=0.4
)
plt.title("Ensemble Grad-CAM Overlay")
plt.axis("off")

plt.tight_layout()

output_file = OUTPUT_DIR / "ensemble_gradcam.png"

plt.savefig(
    output_file,
    dpi=250,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# Final report
# --------------------------------------------------

elapsed = time.time() - start_time

print("\n" + "=" * 50)
print("FIVE-FOLD ENSEMBLE GRAD-CAM COMPLETED")
print("=" * 50)

print("Image:", image_path.name)

print("Predicted class:", predicted_class)

print(
    "Healthy probability:",
    round(ensemble_probabilities[0], 4)
)

print(
    "Glaucoma probability:",
    round(ensemble_probabilities[1], 4)
)

print("Number of models:", NUM_FOLDS)

print("Grad-CAM maps combined:", len(fold_cams))

print("Output:", output_file)

print("Total time:", round(elapsed, 2), "seconds")
