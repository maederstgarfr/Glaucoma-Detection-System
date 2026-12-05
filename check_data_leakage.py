
import pandas as pd
from pathlib import Path

split_dir = Path("experiments/DenseNet121_5Fold/splits")

print("=" * 60)
print("DATA LEAKAGE CHECK")
print("=" * 60)

all_ok = True

for i in range(1, 6):
    train = pd.read_csv(split_dir / f"fold_{i}_train.csv")
    val = pd.read_csv(split_dir / f"fold_{i}_val.csv")

    # بررسی شناسه بیماران PAPILA
    train_patients = set(
        train.loc[train["dataset"] == "PAPILA", "patient_id"]
        .dropna().astype(str)
    )
    val_patients = set(
        val.loc[val["dataset"] == "PAPILA", "patient_id"]
        .dropna().astype(str)
    )

    patient_overlap = train_patients & val_patients

    # بررسی تمام گروه‌ها
    train_groups = set(train["group_id"].dropna().astype(str))
    val_groups = set(val["group_id"].dropna().astype(str))
    group_overlap = train_groups & val_groups

    ok = len(patient_overlap) == 0 and len(group_overlap) == 0
    all_ok = all_ok and ok

    print(f"\nFold {i}")
    print(f"Train images: {len(train)}")
    print(f"Validation images: {len(val)}")
    print(f"PAPILA patient overlap: {len(patient_overlap)}")
    print(f"Group overlap: {len(group_overlap)}")
    print("Status:", "PASS" if ok else "FAIL")

print("\n" + "=" * 60)
print("FINAL RESULT:", "ALL CHECKS PASSED" if all_ok else "LEAKAGE DETECTED")
print("=" * 60)
