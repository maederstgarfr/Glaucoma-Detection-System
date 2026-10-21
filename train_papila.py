import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

ROOT = r"E:\PAPILA"
DATA_ROOT = os.path.join(ROOT, "Papila")
IMAGE_DIR = os.path.join(DATA_ROOT, "FundusImages")
MANIFEST_PATH = os.path.join(ROOT, "manifest.csv")
FOLD_DIR = os.path.join(DATA_ROOT, "HelpCode", "kfold", "Test 1")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 4
EPOCHS = 10
IMAGE_SIZE = 224
NUM_CLASSES = 3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")

print("Device:", device)
print("Loading manifest...")

manifest = pd.read_csv(MANIFEST_PATH)
manifest["patient_id"] = manifest["patient_id"].astype(int)
manifest["diagnosis"] = manifest["diagnosis"].astype(int)
manifest["eyeID"] = manifest["eye"].map({"OD": 1, "OS": 0})

if manifest["eyeID"].isna().any():
    raise ValueError("Unknown eye value in manifest.")

lookup = manifest.set_index(["patient_id", "eyeID"]).to_dict("index")

def read_split(prefix):
    filename = f"{prefix}_Test1_index_fold_1.xlsx"
    path = os.path.join(FOLD_DIR, filename)
    df = pd.read_excel(path)

    required = {"patID", "eyeID", "tags"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Unexpected columns in {filename}: {list(df.columns)}"
        )

    records = []
    for row in df.itertuples(index=False):
        patient_id = int(row.patID)
        eye_id = int(row.eyeID)
        label = int(row.tags)
        key = (patient_id, eye_id)

        if key not in lookup:
            raise ValueError(f"Image missing from manifest: {key}")

        item = lookup[key]
        if label != int(item["diagnosis"]):
            raise ValueError(f"Label mismatch for {key}")

        image_path = os.path.join(IMAGE_DIR, str(item["image"]))
        if not os.path.isfile(image_path):
            raise FileNotFoundError(image_path)

        records.append({
            "path": image_path,
            "label": label,
            "patient_id": patient_id
        })

    return records

train_records = read_split("tr")
test_records = read_split("te")

train_patients = {x["patient_id"] for x in train_records}
test_patients = {x["patient_id"] for x in test_records}
if train_patients & test_patients:
    raise ValueError("Patient leakage detected!")

print("Training images:", len(train_records))
print("Test images:", len(test_records))
print("Training patients:", len(train_patients))
print("Test patients:", len(test_patients))

for name, records in [("Train", train_records), ("Test", test_records)]:
    counts = pd.Series([r["label"] for r in records]).value_counts()
    print(f"{name} class counts:", counts.sort_index().to_dict())

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.08, contrast=0.08),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class PapilaDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        with Image.open(item["path"]) as img:
            image = img.convert("RGB")
        image = self.transform(image)
        return image, int(item["label"])

train_ds = PapilaDataset(train_records, train_transform)
test_ds = PapilaDataset(test_records, test_transform)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)

# Use pretrained weights only if already cached; no download is attempted.
weights_path = os.path.join(
    torch.hub.get_dir(), "checkpoints", "resnet18-f37072fd.pth"
)

if os.path.isfile(weights_path):
    weights = models.ResNet18_Weights.DEFAULT
    print("Using cached ImageNet pretrained weights.")
else:
    weights = None
    print("WARNING: Pretrained weights not cached; training from scratch.")

model = models.resnet18(weights=weights)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(device)

counts = np.bincount(
    [r["label"] for r in train_records], minlength=NUM_CLASSES
)
class_weights = len(train_records) / (
    NUM_CLASSES * np.maximum(counts, 1)
)
criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

print("\nStarting training...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"train_loss={running_loss / total:.4f} | "
        f"train_acc={correct / total:.4f}"
    )

checkpoint_path = os.path.join(
    OUTPUT_DIR, "papila_resnet18_fold1_exp2.pth"
)
torch.save({
    "model_state_dict": model.state_dict(),
    "num_classes": NUM_CLASSES,
    "image_size": IMAGE_SIZE,
    "class_mapping": {
        0: "class_0",
        1: "class_1",
        2: "class_2"
    },
    "fold": 1
}, checkpoint_path)
print("\nSaved checkpoint:", checkpoint_path)

# Evaluate the official test fold only after training is complete.
model.eval()
all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(device))
        preds = outputs.argmax(1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())

cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
for actual, predicted in zip(all_labels, all_preds):
    cm[actual, predicted] += 1

accuracy = np.trace(cm) / max(cm.sum(), 1)
f1_scores = []
recalls = []

for cls in range(NUM_CLASSES):
    tp = cm[cls, cls]
    fp = cm[:, cls].sum() - tp
    fn = cm[cls, :].sum() - tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    recalls.append(recall)
    f1_scores.append(f1)

print("\n===== TEST RESULTS: FOLD 1 =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {np.mean(f1_scores):.4f}")
print("Recall per class:", [round(x, 4) for x in recalls])
print("Confusion matrix (rows=actual, columns=predicted):")
print(cm)
print("\nTraining run finished.")
