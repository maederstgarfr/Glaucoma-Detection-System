
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps
from torchvision.models import efficientnet_b0
from torchvision.transforms.functional import to_tensor, normalize

torch.set_num_threads(2)

PROJECT = Path(r"E:\Glaucoma_Local")
MODEL_PATH = PROJECT / "models" / "EfficientNetB0" / "fold_1" / "best_model.pth"
IMAGE_DIR = PROJECT / "datasets" / "ACRIMA" / "Database" / "Images"
OUTPUT_DIR = PROJECT / "experiments" / "GradCAM_Test"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

files = sorted(IMAGE_DIR.glob("*.jpg"))

if not files:
    raise RuntimeError("No images found.")

image_path = next(
    (p for p in files if "_g_" in p.name),
    files[0]
)

model = efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(1280, 2)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=False
)

if isinstance(checkpoint, dict):
    if "model_state" in checkpoint:
        checkpoint = checkpoint["model_state"]
    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

model.load_state_dict(checkpoint, strict=True)
model.eval()

image = ImageOps.pad(
    Image.open(image_path).convert("RGB"),
    (224, 224)
)

x = to_tensor(image)
x = normalize(
    x,
    [0.485, 0.456, 0.406],
    [0.229, 0.224, 0.225]
).unsqueeze(0)

features = []
gradients = []

target_layer = model.features[-1]

def forward_hook(module, input, output):
    features.append(output)

def backward_hook(module, grad_input, grad_output):
    gradients.append(grad_output[0])

h1 = target_layer.register_forward_hook(forward_hook)
h2 = target_layer.register_full_backward_hook(backward_hook)

try:
    model.zero_grad()

    output = model(x)
    probabilities = torch.softmax(output, dim=1)

    predicted_class = output.argmax(dim=1).item()

    score = output[0, predicted_class]
    score.backward()

    activation = features[0].detach()
    gradient = gradients[0].detach()

    weights = gradient.mean(dim=(2, 3), keepdim=True)

    cam = (weights * activation).sum(dim=1, keepdim=True)
    cam = torch.relu(cam)

    cam = torch.nn.functional.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().numpy()
    cam = cam - cam.min()

    if cam.max() > 0:
        cam = cam / cam.max()

    original = np.array(image)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original)
    plt.title("Original image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(cam, cmap="jet")
    plt.title("Grad-CAM")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(original)
    plt.imshow(cam, cmap="jet", alpha=0.4)
    plt.title("Overlay")
    plt.axis("off")

    plt.tight_layout()

    output_file = OUTPUT_DIR / "gradcam_fold1_test.png"
    plt.savefig(output_file, dpi=200)
    plt.close()

    print("\nGrad-CAM completed successfully.")
    print("Image:", image_path.name)
    print("Predicted class:", predicted_class)
    print("Healthy probability:", round(probabilities[0, 0].item(), 4))
    print("Glaucoma probability:", round(probabilities[0, 1].item(), 4))
    print("Output:", output_file)

finally:
    h1.remove()
    h2.remove()
