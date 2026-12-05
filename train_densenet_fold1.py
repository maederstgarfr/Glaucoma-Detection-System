
import time
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
from torchvision.models import densenet121, DenseNet121_Weights
from torchvision.transforms.functional import to_tensor, normalize
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

# ---------------- CONFIG ----------------

SEED = 42
BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
DEVICE = torch.device("cpu")

ROOT = Path("experiments/DenseNet121_5Fold")
SPLIT_DIR = ROOT / "splits"
SAVE_DIR = ROOT / "checkpoints" / "fold_1"
LOG_DIR = ROOT / "logs"

SAVE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------- DATASET ----------------

class GlaucomaDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image = Image.open(row["image_path"]).convert("RGB")
        image = ImageOps.pad(
            image,
            (224, 224),
            method=Image.Resampling.BICUBIC
        )

        tensor = to_tensor(image)
        tensor = normalize(
            tensor,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )

        return tensor, int(row["label"])

# ---------------- LOAD DATA ----------------

train_csv = SPLIT_DIR / "fold_1_train.csv"
val_csv = SPLIT_DIR / "fold_1_val.csv"

train_dataset = GlaucomaDataset(train_csv)
val_dataset = GlaucomaDataset(val_csv)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

print("Train images:", len(train_dataset))
print("Validation images:", len(val_dataset))

# ---------------- MODEL ----------------

print("\nLoading pretrained DenseNet121...")

model = densenet121(
    weights=DenseNet121_Weights.IMAGENET1K_V1
)

model.classifier = nn.Linear(1024, 2)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

# ---------------- TRAIN ----------------

history = []
best_val_loss = float("inf")

print("\nStarting Fold 1 training...")
print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)

start_total = time.time()

for epoch in range(EPOCHS):

    model.train()
    train_losses = []
    train_true = []
    train_pred = []

    start_epoch = time.time()

    for step, (images, labels) in enumerate(train_loader, 1):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        train_losses.append(loss.item())
        train_true.extend(labels.tolist())
        train_pred.extend(predictions.tolist())

        if step % 100 == 0:
            print(
                f"Epoch {epoch+1} | "
                f"Step {step}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    train_loss = float(np.mean(train_losses))
    train_accuracy = accuracy_score(train_true, train_pred)

    # ---------------- VALIDATION ----------------

    model.eval()
    val_losses = []
    val_true = []
    val_pred = []
    val_prob = []

    with torch.no_grad():
        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)

            val_losses.append(loss.item())
            val_true.extend(labels.tolist())
            val_pred.extend(predictions.tolist())
            val_prob.extend(probabilities[:, 1].tolist())

    val_loss = float(np.mean(val_losses))
    val_accuracy = accuracy_score(val_true, val_pred)

    precision = precision_score(
        val_true, val_pred, zero_division=0
    )
    sensitivity = recall_score(
        val_true, val_pred, zero_division=0
    )
    f1 = f1_score(
        val_true, val_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        val_true, val_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    auc = roc_auc_score(val_true, val_prob)

    elapsed = time.time() - start_epoch

    result = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": float(train_accuracy),
        "val_loss": val_loss,
        "val_accuracy": float(val_accuracy),
        "precision": float(precision),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1),
        "roc_auc": float(auc),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "epoch_time_seconds": round(elapsed, 2)
    }

    history.append(result)

    print("\nEPOCH RESULTS")
    for key, value in result.items():
        print(f"{key}: {value}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "architecture": "DenseNet121",
                "classes": 2
            },
            SAVE_DIR / "best_model.pth"
        )

    with open(LOG_DIR / "fold_1_history.json", "w") as f:
        json.dump(history, f, indent=4)

print("\nTRAINING COMPLETED")
print("Total time:", round(time.time() - start_total, 2), "seconds")
print("Checkpoint:", SAVE_DIR / "best_model.pth")
print("History:", LOG_DIR / "fold_1_history.json")
