
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent

ACRIMA_DIR = ROOT / "datasets" / "ACRIMA" / "Database" / "Images"
PAPILA_DIR = ROOT / "datasets" / "PAPILA" / "Papila"
OUTPUT_DIR = ROOT / "experiments" / "DenseNet121_5Fold" / "splits"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []

# --------------------------------------------------
# 1. ACRIMA
# --------------------------------------------------

acrima_images = [
    p for p in ACRIMA_DIR.rglob("*")
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
]

for img in acrima_images:
    name = img.name.lower()

    # _g_ identifies glaucoma images
    label = 1 if "_g_" in name else 0

    records.append({
        "image_path": str(img.resolve()),
        "label": label,
        "dataset": "ACRIMA",
        "patient_id": "",
        "eye": "",
        "group_id": "ACRIMA_" + img.name
    })

# --------------------------------------------------
# 2. PAPILA
# --------------------------------------------------

clinical_dir = PAPILA_DIR / "ClinicalData"
image_dir = PAPILA_DIR / "FundusImages"

for side in ["od", "os"]:

    excel_path = clinical_dir / f"patient_data_{side}.xlsx"

    df = pd.read_excel(
        excel_path,
        header=0,
        skiprows=[1, 2]
    )

    id_column = df.columns[0]

    for _, row in df.iterrows():

        diagnosis = int(row["Diagnosis"])

        # Exclude suspicious cases
        if diagnosis == 2:
            continue

        if diagnosis not in [0, 1]:
            raise ValueError(f"Unknown diagnosis: {diagnosis}")

        patient_number = (
            str(row[id_column]).split(".")[0]
        )

        import re
        match = re.search(r"(\d+)", patient_number)

        if not match:
            raise ValueError(
                f"Invalid patient ID: {patient_number}"
            )

        patient_id = match.group(1).zfill(3)

        filename = f"RET{patient_id}{side.upper()}.jpg"
        image_path = image_dir / filename

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        records.append({
            "image_path": str(image_path.resolve()),
            "label": diagnosis,
            "dataset": "PAPILA",
            "patient_id": patient_id,
            "eye": side.upper(),
            "group_id": "PAPILA_" + patient_id
        })

# --------------------------------------------------
# 3. Create and validate manifest
# --------------------------------------------------

data = pd.DataFrame(records)

if data["image_path"].duplicated().any():
    raise ValueError("Duplicate image paths detected.")

if not data["image_path"].map(
    lambda x: Path(x).exists()
).all():
    raise FileNotFoundError("Some images do not exist.")

if len(data) != 1125:
    raise ValueError(
        f"Expected 1125 images, found {len(data)}"
    )

if data["label"].value_counts().to_dict() != {
    0: 642, 1: 483
}:
    raise ValueError(
        "Class counts do not match expected values:\n"
        + str(data["label"].value_counts().to_dict())
    )

# --------------------------------------------------
# 4. Patient-level stratified five-fold split
# --------------------------------------------------

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

data["fold"] = -1

for fold, (_, val_indices) in enumerate(
    splitter.split(
        data,
        data["label"],
        groups=data["group_id"]
    ),
    start=1
):
    data.loc[val_indices, "fold"] = fold

if (data["fold"] == -1).any():
    raise ValueError("Some images were not assigned to a fold.")

# --------------------------------------------------
# 5. Save manifest and fold files
# --------------------------------------------------

manifest_path = OUTPUT_DIR / "dataset_manifest.csv"
data.to_csv(manifest_path, index=False)

for fold in range(1, 6):

    train_data = data[data["fold"] != fold].copy()
    val_data = data[data["fold"] == fold].copy()

    # Verify no patient/group leakage
    overlap = set(train_data["group_id"]) & set(
        val_data["group_id"]
    )

    if overlap:
        raise ValueError(
            f"Group leakage detected in fold {fold}"
        )

    train_data.to_csv(
        OUTPUT_DIR / f"fold_{fold}_train.csv",
        index=False
    )

    val_data.to_csv(
        OUTPUT_DIR / f"fold_{fold}_val.csv",
        index=False
    )

# --------------------------------------------------
# 6. Report
# --------------------------------------------------

print("\nDATASET PREPARATION COMPLETED")
print("=" * 50)

print("\nTotal images:", len(data))
print("\nClass distribution:")
print(data["label"].value_counts().sort_index())

print("\nDataset distribution:")
print(data["dataset"].value_counts())

print("\nFIVE-FOLD SUMMARY")

for fold in range(1, 6):

    val = data[data["fold"] == fold]

    print(f"\nFold {fold}")
    print("Validation images:", len(val))
    print("Healthy:", int((val["label"] == 0).sum()))
    print("Glaucoma:", int((val["label"] == 1).sum()))
    print("Dataset counts:")
    print(val["dataset"].value_counts().to_dict())
    print("Validation groups:", val["group_id"].nunique())

print("\nSaved files in:")
print(OUTPUT_DIR)
