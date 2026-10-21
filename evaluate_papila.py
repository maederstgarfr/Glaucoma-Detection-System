
import os
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

ROOT = r"E:\PAPILA"
DATA_ROOT = os.path.join(ROOT, "Papila")
IMAGE_DIR = os.path.join(DATA_ROOT, "FundusImages")
MANIFEST_PATH = os.path.join(ROOT, "manifest.csv")
FOLD_DIR = os.path.join(DATA_ROOT, "HelpCode", "kfold", "Test 1")
CHECKPOINT = os.path.join(
    ROOT, "outputs", "papila_resnet18_fold1.pth"
)
OUTPUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 4
NUM_CLASSES = 3
IMAGE_SIZE = 224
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

def read_test_split():
    path = os.path.join(
        FOLD_DIR, "te_Test1_index_fold_1.xlsx"
    )
    df = pd.read_excel(path)

    required = {"patID", "eyeID", "tags"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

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
            "patient_id": patient_id,
            "image": str(item["image"])
        })

    return records

class PapilaTestDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = self.records[index]
        with Image.open(item["path"]) as img:
            image = img.convert("RGB")
        return self.transform(image), item["label"]

def main():
    if not os.path.isfile(CHECKPOINT):
        raise FileNotFoundError(CHECKPOINT)

    records = read_test_split()
    print("Test images:", len(records))
    print("Test patients:", len(set(r["patient_id"] for r in records)))

    dataset = PapilaTestDataset(records)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    # Rebuild the exact model architecture.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    # Checkpoints created by our training script contain a state dict.
    checkpoint = torch.load(
        CHECKPOINT, map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    all_labels = []
    all_preds = []
    all_probabilities = []

    print("Evaluating saved checkpoint...")

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.numpy().tolist())
            all_preds.extend(predictions.cpu().numpy().tolist())
            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    labels = np.array(all_labels)
    preds = np.array(all_preds)
    cm = confusion_matrix(
        labels, preds, labels=[0, 1, 2]
    )

    print("\n===== SAVED MODEL: FOLD 1 TEST =====")
    print(f"Accuracy: {accuracy_score(labels, preds):.4f}")
    print(f"Macro-F1: {f1_score(labels, preds, average='macro', zero_division=0):.4f}")
    print("\nClassification report:")
    print(classification_report(
        labels, preds, labels=[0, 1, 2],
        target_names=["Class 0", "Class 1", "Class 2"],
        digits=4, zero_division=0
    ))
    print("Confusion matrix (rows=actual, columns=predicted):")
    print(cm)

    report = classification_report(
        labels, preds, labels=[0, 1, 2],
        target_names=["Class 0", "Class 1", "Class 2"],
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(
        os.path.join(OUTPUT_DIR, "classification_report_fold1.csv"),
        encoding="utf-8-sig"
    )

    pd.DataFrame(
        cm,
        index=["actual_0", "actual_1", "actual_2"],
        columns=["predicted_0", "predicted_1", "predicted_2"]
    ).to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrix_fold1.csv"),
        encoding="utf-8-sig"
    )

    result_df = pd.DataFrame({
        "image": [r["image"] for r in records],
        "patient_id": [r["patient_id"] for r in records],
        "actual": labels,
        "predicted": preds,
        "prob_class_0": np.array(all_probabilities)[:, 0],
        "prob_class_1": np.array(all_probabilities)[:, 1],
        "prob_class_2": np.array(all_probabilities)[:, 2],
    })
    result_df["correct"] = result_df["actual"] == result_df["predicted"]
    result_df.to_csv(
        os.path.join(OUTPUT_DIR, "predictions_fold1.csv"),
        index=False, encoding="utf-8-sig"
    )

    print("\nSaved reports in:", OUTPUT_DIR)
    print("Evaluation finished. No training was performed.")

if __name__ == "__main__":
    main()
