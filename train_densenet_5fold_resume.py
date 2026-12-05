
import os
import json
import time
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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score
)


# =========================================================
# CONFIGURATION
# =========================================================

SEED = 42
BATCH_SIZE = 2
EPOCHS = 5
LEARNING_RATE = 0.0001
NUM_WORKERS = 0
DEVICE = torch.device("cpu")

ROOT = Path("experiments/DenseNet121_5Fold")
SPLIT_DIR = ROOT / "splits"
CHECKPOINT_DIR = ROOT / "checkpoints"
LOG_DIR = ROOT / "logs"
RESULT_DIR = ROOT / "results"

for folder in [CHECKPOINT_DIR, LOG_DIR, RESULT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)


# =========================================================
# REPRODUCIBILITY
# =========================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================================================
# SAFE FILE SAVING
# =========================================================

def atomic_torch_save(data, path):
    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")

    torch.save(data, temp_path)
    os.replace(temp_path, path)


def atomic_json_save(data, path):
    path = Path(path)
    temp_path = path.with_name(path.name + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    os.replace(temp_path, path)


# =========================================================
# DATASET
# =========================================================

class GlaucomaDataset(Dataset):

    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        with Image.open(row["image_path"]) as img:
            image = img.convert("RGB")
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


# =========================================================
# MODEL
# =========================================================

def create_model():

    model = densenet121(
        weights=DenseNet121_Weights.IMAGENET1K_V1
    )

    model.classifier = nn.Linear(1024, 2)

    return model.to(DEVICE)


# =========================================================
# VALIDATION
# =========================================================

def evaluate(model, loader, criterion):

    model.eval()

    losses = []
    true_labels = []
    predictions = []
    probabilities = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)

            losses.append(loss.item())
            true_labels.extend(labels.cpu().tolist())
            predictions.extend(preds.cpu().tolist())
            probabilities.extend(probs[:, 1].cpu().tolist())

    tn, fp, fn, tp = confusion_matrix(
        true_labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp) if (tn + fp) > 0 else 0.0
    )

    return {
        "val_loss": float(np.mean(losses)),
        "val_accuracy": float(
            accuracy_score(true_labels, predictions)
        ),
        "precision": float(
            precision_score(
                true_labels, predictions, zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                true_labels, predictions, zero_division=0
            )
        ),
        "specificity": float(specificity),
        "f1": float(
            f1_score(
                true_labels, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(true_labels, probabilities)
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# =========================================================
# TRAIN ONE FOLD
# =========================================================

def train_fold(fold):

    print("\n" + "=" * 65)
    print(f"STARTING FOLD {fold}")
    print("=" * 65)

    set_seed(SEED + fold)

    fold_dir = CHECKPOINT_DIR / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    latest_path = fold_dir / "latest_checkpoint.pth"
    best_path = fold_dir / "best_model.pth"
    history_path = LOG_DIR / f"fold_{fold}_history.json"

    train_csv = SPLIT_DIR / f"fold_{fold}_train.csv"
    val_csv = SPLIT_DIR / f"fold_{fold}_val.csv"

    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError(
            f"Split files missing for Fold {fold}"
        )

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

    model = create_model()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0001
    )

    history = []
    start_epoch = 0
    best_val_loss = float("inf")

    # -----------------------------------------------------
    # RESUME FROM LATEST CHECKPOINT
    # -----------------------------------------------------

    if latest_path.exists():

        print("\nLatest checkpoint found.")
        print("Resuming training...")

        checkpoint = torch.load(
            latest_path,
            map_location=DEVICE,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"]
        best_val_loss = checkpoint["best_val_loss"]
        history = checkpoint["history"]

        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])

        print("Resuming from completed epoch:", start_epoch)

    # -----------------------------------------------------
    # FIRST FOLD: USE EXISTING EXPERIMENTAL EPOCH
    # -----------------------------------------------------

    elif fold == 1 and best_path.exists():

        print("\nUsing existing experimental Fold 1 model.")

        checkpoint = torch.load(
            best_path,
            map_location=DEVICE,
            weights_only=False
        )

        state = checkpoint.get(
            "model_state_dict",
            checkpoint.get("model_state")
        )

        if state is None:
            raise RuntimeError(
                "Could not find model weights in Fold 1 checkpoint."
            )

        model.load_state_dict(state)

        if history_path.exists():

            with open(history_path, "r", encoding="utf-8") as file:
                history = json.load(file)

            start_epoch = max(
                [item["epoch"] for item in history],
                default=1
            )

            best_val_loss = min(
                [item["val_loss"] for item in history],
                default=float("inf")
            )

        else:
            start_epoch = int(checkpoint.get("epoch", 1))
            best_val_loss = float(
                checkpoint.get("val_loss", float("inf"))
            )

        print("Existing completed epochs:", start_epoch)
        print("Optimizer will start with fresh state.")

    # -----------------------------------------------------
    # FALLBACK: PREVIOUS BEST MODEL
    # -----------------------------------------------------

    elif best_path.exists() and history_path.exists():

        print("\nLatest checkpoint unavailable.")
        print("Restoring best saved model.")

        checkpoint = torch.load(
            best_path,
            map_location=DEVICE,
            weights_only=False
        )

        state = checkpoint.get(
            "model_state_dict",
            checkpoint.get("model_state")
        )

        model.load_state_dict(state)

        with open(history_path, "r", encoding="utf-8") as file:
            history = json.load(file)

        start_epoch = max(
            [item["epoch"] for item in history],
            default=0
        )

        best_val_loss = min(
            [item["val_loss"] for item in history],
            default=float("inf")
        )

        print("Restored completed epochs:", start_epoch)

    else:

        print("\nStarting from ImageNet pretrained weights.")

    if start_epoch >= EPOCHS:

        print(f"Fold {fold} already completed.")
        return

    # -----------------------------------------------------
    # TRAINING LOOP
    # -----------------------------------------------------

    for epoch in range(start_epoch, EPOCHS):

        current_epoch = epoch + 1

        print("\n" + "-" * 55)
        print(f"FOLD {fold} | EPOCH {current_epoch}/{EPOCHS}")
        print("-" * 55)

        model.train()

        train_losses = []
        train_true = []
        train_pred = []

        epoch_start = time.time()

        for step, (images, labels) in enumerate(
            train_loader, 1
        ):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            predictions = outputs.argmax(dim=1)

            train_losses.append(loss.item())
            train_true.extend(labels.cpu().tolist())
            train_pred.extend(predictions.cpu().tolist())

            if step % 100 == 0:

                print(
                    f"Fold {fold} | "
                    f"Epoch {current_epoch} | "
                    f"Step {step}/{len(train_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = float(np.mean(train_losses))

        train_accuracy = float(
            accuracy_score(train_true, train_pred)
        )

        # Validation
        metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        elapsed = time.time() - epoch_start

        result = {
            "fold": fold,
            "epoch": current_epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            **metrics,
            "epoch_time_seconds": round(elapsed, 2)
        }

        history.append(result)

        print("\nEPOCH RESULTS")

        for key, value in result.items():
            print(f"{key}: {value}")

        # -------------------------------------------------
        # SAVE LATEST CHECKPOINT FIRST
        # -------------------------------------------------

        latest_checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": current_epoch,
            "best_val_loss": min(
                best_val_loss,
                metrics["val_loss"]
            ),
            "history": history,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "architecture": "DenseNet121",
            "classes": 2,
            "fold": fold
        }

        atomic_torch_save(
            latest_checkpoint,
            latest_path
        )

        # Save history
        atomic_json_save(
            history,
            history_path
        )

        print("\nLatest checkpoint saved successfully.")

        # -------------------------------------------------
        # SAVE BEST MODEL
        # -------------------------------------------------

        if metrics["val_loss"] < best_val_loss:

            best_val_loss = metrics["val_loss"]

            best_checkpoint = {
                "model_state_dict": model.state_dict(),
                "epoch": current_epoch,
                "val_loss": best_val_loss,
                "architecture": "DenseNet121",
                "classes": 2,
                "fold": fold
            }

            atomic_torch_save(
                best_checkpoint,
                best_path
            )

            print("New best model saved.")

        print(
            f"\nFold {fold} Epoch {current_epoch} completed."
        )

    print("\n" + "=" * 65)
    print(f"FOLD {fold} COMPLETED")
    print("=" * 65)


# =========================================================
# MAIN: FIVE-FOLD TRAINING
# =========================================================

def main():

    print("=" * 65)
    print("DENSENET121 FIVE-FOLD TRAINING")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Epochs per fold:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)

    total_start = time.time()

    for fold in range(1, 6):

        train_fold(fold)

    total_time = time.time() - total_start

    print("\n" + "=" * 65)
    print("ALL FIVE FOLDS PROCESSED")
    print("=" * 65)

    print(
        "Total execution time:",
        round(total_time / 3600, 2),
        "hours"
    )

    print("Checkpoints:", CHECKPOINT_DIR)
    print("Logs:", LOG_DIR)


if __name__ == "__main__":
    main()
