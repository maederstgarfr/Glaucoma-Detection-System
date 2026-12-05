import os
import random
import copy
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

# ============================================================
# Configuration
# ============================================================
ROOT = r"E:\PAPILA"
DATA_ROOT = os.path.join(ROOT, "Papila")
IMAGE_ROOT = os.path.join(DATA_ROOT, "FundusImages")
MANIFEST_PATH = os.path.join(ROOT, "manifest.csv")
SPLIT_ROOT = os.path.join(DATA_ROOT, "HelpCode", "kfold", "Test 1")

TRAIN_XLSX = os.path.join(SPLIT_ROOT, "tr_Test1_index_fold_1.xlsx")
TEST_XLSX = os.path.join(SPLIT_ROOT, "te_Test1_index_fold_1.xlsx")

OUTPUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 4
MAX_EPOCHS = 15
PATIENCE = 5
IMAGE_SIZE = 224
NUM_CLASSES = 3
VAL_FRACTION = 0.20
BACKBONE_LR = 1e-5
HEAD_LR = 1e-4

CHECKPOINT_PATH = os.path.join(
    OUTPUT_DIR, "papila_resnet18_v3_valbest.pth"
)
HISTORY_PATH = os.path.join(
    OUTPUT_DIR, "training_history_v3.csv"
)
REPORT_PATH = os.path.join(
    OUTPUT_DIR, "classification_report_v3_test.csv"
)
CONFUSION_PATH = os.path.join(
    OUTPUT_DIR, "confusion_matrix_v3_test.csv"
)
PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR, "predictions_v3_test.csv"
)
VAL_REPORT_PATH = os.path.join(OUTPUT_DIR, "classification_report_v3_validation.csv")
VAL_CONFUSION_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix_v3_validation.csv")
VAL_PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "predictions_v3_validation.csv")
THRESHOLD_PATH = os.path.join(OUTPUT_DIR, "class2_threshold_v3.txt")

# Manifest labels are expected to be integers 0, 1, 2.
# Existing project mapping: OD -> 1, OS -> 0.
# The diagnosis field is the class label used by the existing manifest.
# This script does not assign clinical meanings to the numeric classes.


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_image_name(value):
    return os.path.basename(str(value).strip().replace("/", os.sep))


def find_column(df, candidates, description):
    lower_to_original = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]
    raise ValueError(
        f"Could not find {description} column. "
        f"Available columns: {list(df.columns)}"
    )


def resolve_image_path(row, manifest_path_column=None):
    candidate = None
    if manifest_path_column is not None:
        raw = str(row[manifest_path_column]).strip()
        if raw and raw.lower() != "nan":
            candidate = raw
    if candidate:
        if os.path.isabs(candidate) and os.path.isfile(candidate):
            return os.path.normpath(candidate)
        candidate2 = os.path.join(ROOT, candidate)
        if os.path.isfile(candidate2):
            return os.path.normpath(candidate2)
        candidate3 = os.path.join(IMAGE_ROOT, os.path.basename(candidate))
        if os.path.isfile(candidate3):
            return os.path.normpath(candidate3)

    image_col = row["_image_name"]
    path = os.path.join(IMAGE_ROOT, image_col)
    if os.path.isfile(path):
        return os.path.normpath(path)

    # Last-resort recursive search within the dataset image folder.
    for base, _, files in os.walk(IMAGE_ROOT):
        if image_col in files:
            return os.path.normpath(os.path.join(base, image_col))
    raise FileNotFoundError(
        f"Image file not found for {image_col}. Checked under {IMAGE_ROOT}"
    )


def read_split_xlsx(
    path,
    manifest_df,
    manifest_image_col,
    manifest_patient_col,
    manifest_label_col,
    manifest_path_col,
):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Split spreadsheet not found: {path}")

    split_df = pd.read_excel(path)
    if split_df.empty:
        raise ValueError(f"Split spreadsheet is empty: {path}")

    # Build a lookup from image filename to manifest row.
    manifest_lookup = manifest_df.copy()
    manifest_lookup["_image_key"] = (
        manifest_lookup[manifest_image_col].map(normalize_image_name)
    )
    manifest_lookup = manifest_lookup.drop_duplicates("_image_key")
    manifest_lookup = manifest_lookup.set_index("_image_key", drop=False)

    records = []

    # Official PAPILA split format: patID, eyeID, tags.
    if {"patID", "eyeID"}.issubset(split_df.columns):
        for _, row in split_df.iterrows():
            patient_id = int(row["patID"])
            eye_id = int(row["eyeID"])

            if eye_id == 1:
                eye_suffix = "OD"
            elif eye_id == 0:
                eye_suffix = "OS"
            else:
                raise ValueError(
                    f"Unexpected eyeID={eye_id} in {path}"
                )

            image_name = f"RET{patient_id:03d}{eye_suffix}.jpg"

            if image_name not in manifest_lookup.index:
                raise ValueError(
                    f"{image_name} from official split was not found "
                    f"in manifest.csv"
                )

            m = manifest_lookup.loc[image_name]

            # Ensure the manifest row and official split refer to the same patient.
            manifest_patient = int(m[manifest_patient_col])
            if manifest_patient != patient_id:
                raise ValueError(
                    f"Patient mismatch for {image_name}: "
                    f"split={patient_id}, manifest={manifest_patient}"
                )

            label = int(m[manifest_label_col])

            # Check official tags against manifest diagnosis when available.
            if "tags" in split_df.columns:
                official_tag = int(row["tags"])
                if official_tag != label:
                    raise ValueError(
                        f"Label mismatch for {image_name}: "
                        f"official tags={official_tag}, manifest diagnosis={label}"
                    )

            image_path = resolve_image_path(
                {
                    **m.to_dict(),
                    "_image_name": image_name,
                },
                manifest_path_col,
            )

            records.append({
                "image": image_name,
                "path": image_path,
                "patient_id": patient_id,
                "label": label,
            })

    else:
        # Fallback for split files that contain image filenames directly.
        split_image_col = find_column(
            split_df,
            ["image", "image_name", "image_id", "filename", "file_name"],
            "image filename in split file",
        )

        for _, row in split_df.iterrows():
            image_name = normalize_image_name(row[split_image_col])

            if image_name not in manifest_lookup.index:
                stem = os.path.splitext(image_name)[0]
                matches = [
                    key for key in manifest_lookup.index
                    if os.path.splitext(key)[0] == stem
                ]
                if not matches:
                    raise ValueError(
                        f"{image_name} from split file was not found in manifest.csv"
                    )
                image_name = matches[0]

            m = manifest_lookup.loc[image_name]
            patient_id = int(m[manifest_patient_col])
            label = int(m[manifest_label_col])

            image_path = resolve_image_path(
                {
                    **m.to_dict(),
                    "_image_name": image_name,
                },
                manifest_path_col,
            )

            records.append({
                "image": image_name,
                "path": image_path,
                "patient_id": patient_id,
                "label": label,
            })

    out = pd.DataFrame(records).drop_duplicates("image")

    if out.empty:
        raise ValueError(f"No images were loaded from split file: {path}")

    return out.to_dict("records")



def patient_stratification_table(records):
    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError("No records available for patient-level split.")

    # Each patient may have two eyes. Use the most frequent label as a
    # stratification proxy, without separating the two eyes across splits.
    patient_df = (
        df.groupby("patient_id")["label"]
        .agg(lambda s: int(s.value_counts().sort_index(ascending=True).idxmax()))
        .reset_index(name="stratify_label")
    )
    return patient_df


def assert_no_patient_overlap(a, b, message):
    patients_a = {int(r["patient_id"]) for r in a}
    patients_b = {int(r["patient_id"]) for r in b}
    overlap = patients_a & patients_b
    if overlap:
        raise ValueError(f"{message} Overlapping patient IDs: {sorted(overlap)[:10]}")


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


def predict_loader(model, loader, device):
    model.eval()
    labels_all, preds_all, probs_all = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(dim=1).cpu().numpy()
            labels_all.extend(labels.numpy().tolist())
            preds_all.extend(preds.tolist())
            probs_all.extend(probabilities.tolist())

    return (
        np.asarray(labels_all, dtype=int),
        np.asarray(preds_all, dtype=int),
        np.asarray(probs_all, dtype=float),
    )


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print("Project root:", ROOT)

    required_paths = [MANIFEST_PATH, TRAIN_XLSX, TEST_XLSX, IMAGE_ROOT]
    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required path not found: {path}")

    manifest_df = pd.read_csv(MANIFEST_PATH)
    manifest_image_col = find_column(
        manifest_df, ["image", "image_name", "filename", "file_name"],
        "image filename in manifest"
    )
    manifest_patient_col = find_column(
        manifest_df, ["patient_id", "patient", "patientid"],
        "patient ID in manifest"
    )
    manifest_label_col = find_column(
        manifest_df, ["diagnosis", "label", "class", "target"],
        "diagnosis/label in manifest"
    )
    manifest_path_col = None
    for candidate in ["image_path", "path", "filepath", "file_path"]:
        try:
            manifest_path_col = find_column(
                manifest_df, [candidate], "image path in manifest"
            )
            break
        except ValueError:
            pass

    manifest_df[manifest_patient_col] = pd.to_numeric(
        manifest_df[manifest_patient_col], errors="raise"
    ).astype(int)
    manifest_df[manifest_label_col] = pd.to_numeric(
        manifest_df[manifest_label_col], errors="raise"
    ).astype(int)

    print("\nManifest rows:", len(manifest_df))
    print(
        "Manifest image class counts:",
        manifest_df[manifest_label_col].value_counts().sort_index().to_dict()
    )

    official_train_records = read_split_xlsx(
        TRAIN_XLSX, manifest_df, manifest_image_col, manifest_patient_col,
        manifest_label_col, manifest_path_col
    )
    test_records = read_split_xlsx(
        TEST_XLSX, manifest_df, manifest_image_col, manifest_patient_col,
        manifest_label_col, manifest_path_col
    )

    if not official_train_records or not test_records:
        raise ValueError("Official train or test split resolved to zero images.")

    assert_no_patient_overlap(
        official_train_records, test_records,
        "Official train/test patient leakage detected."
    )

    test_patients = {int(r["patient_id"]) for r in test_records}
    patient_df = patient_stratification_table(official_train_records)
    label_counts = patient_df["stratify_label"].value_counts()

    if label_counts.min() < 2:
        raise ValueError(
            "Not enough patients in at least one patient-level class "
            "to create a stratified validation split. "
            f"Patient-level counts: {label_counts.to_dict()}"
        )

    train_patient_ids, val_patient_ids = train_test_split(
        patient_df["patient_id"].to_numpy(),
        test_size=VAL_FRACTION,
        random_state=SEED,
        stratify=patient_df["stratify_label"].to_numpy(),
    )

    train_patient_ids = set(int(x) for x in train_patient_ids)
    val_patient_ids = set(int(x) for x in val_patient_ids)

    train_records = [
        r for r in official_train_records if r["patient_id"] in train_patient_ids
    ]
    val_records = [
        r for r in official_train_records if r["patient_id"] in val_patient_ids
    ]

    assert_no_patient_overlap(train_records, val_records, "Train/validation leakage.")
    assert_no_patient_overlap(train_records, test_records, "Train/test leakage.")
    assert_no_patient_overlap(val_records, test_records, "Validation/test leakage.")

    print("\n===== DATA SPLIT =====")
    print("Train images:", len(train_records), "| patients:", len(train_patient_ids))
    print("Validation images:", len(val_records), "| patients:", len(val_patient_ids))
    print("Official test images:", len(test_records), "| patients:", len(test_patients))

    for name, records in [
        ("Train", train_records),
        ("Validation", val_records),
        ("Official test", test_records),
    ]:
        counts = pd.Series([r["label"] for r in records]).value_counts()
        print(
            f"{name} image class counts:",
            counts.reindex(range(NUM_CLASSES), fill_value=0).to_dict()
        )

    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.08, contrast=0.08),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_ds = PapilaDataset(train_records, train_transform)
    val_ds = PapilaDataset(val_records, eval_transform)
    test_ds = PapilaDataset(test_records, eval_transform)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    # Use cached ImageNet weights only; never download weights from the network.
    weights_path = os.path.join(
        torch.hub.get_dir(), "checkpoints", "resnet18-f37072fd.pth"
    )
    weights = models.ResNet18_Weights.DEFAULT if os.path.isfile(weights_path) else None
    if weights is None:
        print("\nWARNING: ImageNet weights are not cached; training from scratch.")
    else:
        print("\nUsing cached ImageNet pretrained weights.")

    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model = model.to(device)

    # Moderate inverse-frequency weighting from TRAINING data only.
    # Square-root weighting is less aggressive than full inverse frequency
    # and can reduce majority-class collapse on this small dataset.
    train_counts = np.bincount(
        [r["label"] for r in train_records], minlength=NUM_CLASSES
    ).astype(np.float64)
    if np.any(train_counts == 0):
        raise ValueError(f"A class is missing from training data: {train_counts}")
    raw_weights = np.sqrt(train_counts.mean() / train_counts)
    class_weights = raw_weights / np.average(raw_weights, weights=train_counts)
    print("Training counts by class:", train_counts.astype(int).tolist())
    print("Moderate class weights:", np.round(class_weights, 3).tolist())

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.02,
    )
    # Small learning rate for pretrained backbone; larger rate for new classifier.
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": BACKBONE_LR},
            {"params": model.fc.parameters(), "lr": HEAD_LR},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    print("\nStarting V3 training. Checkpoint score = 65% validation Macro-F1 + 35% class-2 recall.")
    best_val_f1 = -1.0
    best_selection_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        y_val, p_val, probs_val = predict_loader(model, val_loader, device)
        val_acc = accuracy_score(y_val, p_val)
        val_macro_f1 = f1_score(
            y_val, p_val, average="macro", labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
        val_macro_recall = recall_score(
            y_val, p_val, average="macro", labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
        val_class2_recall = recall_score(
            y_val, p_val, labels=[2], average="macro", zero_division=0
        )
        # Explicitly prioritizes class 2 while retaining overall macro-F1.
        selection_score = 0.65 * val_macro_f1 + 0.35 * val_class2_recall
        scheduler.step(selection_score)
        current_lr_backbone = optimizer.param_groups[0]["lr"]
        current_lr_head = optimizer.param_groups[1]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "val_macro_f1": val_macro_f1,
            "val_macro_recall": val_macro_recall,
            "val_class2_recall": val_class2_recall,
            "selection_score": selection_score,
            "backbone_lr": current_lr_backbone,
            "head_lr": current_lr_head,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)

        print(
            f"Epoch {epoch}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f} | "
            f"val_class2_recall={val_class2_recall:.4f} | "
            f"val_macro_recall={val_macro_recall:.4f} | "
            f"score={selection_score:.4f} | "
            f"lr_backbone={current_lr_backbone:.2e} | lr_head={current_lr_head:.2e}"
        )

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "best_selection_score": best_selection_score,
                "num_classes": NUM_CLASSES,
                "image_size": IMAGE_SIZE,
                "seed": SEED,
            }, CHECKPOINT_PATH)
            print("  Saved new best checkpoint:", CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1
            print(
                f"  No validation Macro-F1 improvement "
                f"({epochs_without_improvement}/{PATIENCE})."
            )

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping: validation selection score did not improve.")
            break

    if not os.path.isfile(CHECKPOINT_PATH):
        raise RuntimeError("Training finished but no checkpoint was saved.")

    # Load the best checkpoint selected using validation only.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    best_epoch = int(checkpoint["best_epoch"])
    best_val_f1 = float(checkpoint["best_val_macro_f1"])
    best_selection_score = float(checkpoint["best_selection_score"])

    # Tune a class-2 decision threshold using validation probabilities only.
    # The official test labels are NOT used to choose this threshold.
    y_val, p_val_argmax, probs_val = predict_loader(model, val_loader, device)
    candidate_thresholds = np.round(np.arange(0.15, 0.451, 0.025), 3)
    threshold_rows = []
    best_threshold = 1.0 / 3.0
    best_threshold_f1 = -1.0
    best_threshold_recall2 = -1.0
    best_threshold_macro_recall = -1.0

    for threshold in candidate_thresholds:
        pred = p_val_argmax.copy()
        pred[probs_val[:, 2] >= threshold] = 2
        macro_f1 = f1_score(
            y_val, pred, average="macro", labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
        recall2 = recall_score(y_val, pred, labels=[2], average="macro", zero_division=0)
        macro_recall = recall_score(
            y_val, pred, average="macro", labels=list(range(NUM_CLASSES)),
            zero_division=0
        )
        threshold_rows.append({
            "threshold": float(threshold),
            "macro_f1": float(macro_f1),
            "class2_recall": float(recall2),
            "macro_recall": float(macro_recall),
        })
        # Primary objective: validation Macro-F1; ties prefer class-2 recall,
        # then balanced recall. This avoids selecting a threshold on test data.
        key = (macro_f1, recall2, macro_recall, -abs(float(threshold) - (1.0 / 3.0)))
        best_key = (best_threshold_f1, best_threshold_recall2, best_threshold_macro_recall,
                    -abs(float(best_threshold) - (1.0 / 3.0)))
        if key > best_key:
            best_threshold = float(threshold)
            best_threshold_f1 = float(macro_f1)
            best_threshold_recall2 = float(recall2)
            best_threshold_macro_recall = float(macro_recall)

    pd.DataFrame(threshold_rows).to_csv(
        os.path.join(OUTPUT_DIR, "threshold_search_v3_validation.csv"), index=False
    )
    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        f.write(f"class2_threshold={best_threshold:.3f}\n")
        f.write(f"validation_macro_f1={best_threshold_f1:.4f}\n")
        f.write(f"validation_class2_recall={best_threshold_recall2:.4f}\n")

    # Store the selected threshold with the checkpoint for later inference.
    checkpoint["class2_threshold"] = best_threshold
    torch.save(checkpoint, CHECKPOINT_PATH)

    val_pred_adjusted = p_val_argmax.copy()
    val_pred_adjusted[probs_val[:, 2] >= best_threshold] = 2
    val_report = classification_report(
        y_val, val_pred_adjusted, labels=list(range(NUM_CLASSES)),
        output_dict=True, zero_division=0
    )
    pd.DataFrame(val_report).transpose().to_csv(VAL_REPORT_PATH)
    val_cm = confusion_matrix(y_val, val_pred_adjusted, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(
        val_cm,
        index=[f"actual_{i}" for i in range(NUM_CLASSES)],
        columns=[f"predicted_{i}" for i in range(NUM_CLASSES)],
    ).to_csv(VAL_CONFUSION_PATH)
    val_pred_df = pd.DataFrame({
        "image": [r["image"] for r in val_records],
        "patient_id": [r["patient_id"] for r in val_records],
        "actual": y_val,
        "predicted_argmax": p_val_argmax,
        "predicted": val_pred_adjusted,
    })
    for class_index in range(NUM_CLASSES):
        val_pred_df[f"prob_class_{class_index}"] = probs_val[:, class_index]
    val_pred_df.to_csv(VAL_PREDICTIONS_PATH, index=False)

    # Final exploratory evaluation on the official test split. Threshold is frozen
    # from validation; no test labels are used for tuning.
    y_test, p_test_argmax, probs_test = predict_loader(model, test_loader, device)
    p_test = p_test_argmax.copy()
    p_test[probs_test[:, 2] >= best_threshold] = 2
    test_accuracy = accuracy_score(y_test, p_test)
    test_macro_f1 = f1_score(
        y_test, p_test, average="macro", labels=list(range(NUM_CLASSES)),
        zero_division=0
    )
    test_macro_recall = recall_score(
        y_test, p_test, average="macro", labels=list(range(NUM_CLASSES)),
        zero_division=0
    )
    test_class2_recall = recall_score(
        y_test, p_test, labels=[2], average="macro", zero_division=0
    )
    test_argmax_macro_f1 = f1_score(
        y_test, p_test_argmax, average="macro", labels=list(range(NUM_CLASSES)),
        zero_division=0
    )

    print("\n===== V3 RESULTS =====")
    print("Best epoch:", best_epoch)
    print(f"Best validation Macro-F1 (argmax): {best_val_f1:.4f}")
    print(f"Best validation selection score: {best_selection_score:.4f}")
    print(f"Class-2 threshold selected on validation: {best_threshold:.3f}")
    print(f"Validation Macro-F1 after threshold: {best_threshold_f1:.4f}")
    print(f"Validation class-2 recall after threshold: {best_threshold_recall2:.4f}")
    print(f"Test Accuracy (threshold-adjusted): {test_accuracy:.4f}")
    print(f"Test Macro-F1 (threshold-adjusted): {test_macro_f1:.4f}")
    print(f"Test Macro Recall (threshold-adjusted): {test_macro_recall:.4f}")
    print(f"Test Class-2 Recall (threshold-adjusted): {test_class2_recall:.4f}")
    print(f"Test Macro-F1 (plain argmax, comparison only): {test_argmax_macro_f1:.4f}")

    report_dict = classification_report(
        y_test, p_test, labels=list(range(NUM_CLASSES)),
        output_dict=True, zero_division=0
    )
    pd.DataFrame(report_dict).transpose().to_csv(REPORT_PATH)

    cm = confusion_matrix(y_test, p_test, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(
        cm,
        index=[f"actual_{i}" for i in range(NUM_CLASSES)],
        columns=[f"predicted_{i}" for i in range(NUM_CLASSES)],
    ).to_csv(CONFUSION_PATH)

    pred_df = pd.DataFrame({
        "image": [r["image"] for r in test_records],
        "patient_id": [r["patient_id"] for r in test_records],
        "actual": y_test,
        "predicted_argmax": p_test_argmax,
        "predicted": p_test,
    })
    for class_index in range(NUM_CLASSES):
        pred_df[f"prob_class_{class_index}"] = probs_test[:, class_index]
    pred_df.to_csv(PREDICTIONS_PATH, index=False)

    print("\nSaved files:")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("History:", HISTORY_PATH)
    print("Classification report:", REPORT_PATH)
    print("Confusion matrix:", CONFUSION_PATH)
    print("Predictions:", PREDICTIONS_PATH)
    print("Validation report:", VAL_REPORT_PATH)
    print("Validation confusion matrix:", VAL_CONFUSION_PATH)
    print("Validation predictions:", VAL_PREDICTIONS_PATH)
    print("Class-2 threshold:", THRESHOLD_PATH)
    print("\nDone.")


if __name__ == "__main__":
    main()
