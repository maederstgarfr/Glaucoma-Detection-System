
from pathlib import Path

# مسیر اصلی پروژه
ROOT = Path(r"E:\Glaucoma_Local")

# اصلاح نام پوشه‌هایی که اشتباهی به mkdir چسبیده‌اند
RENAMES = {
    "datasets/ACRIMAmkdir": "datasets/ACRIMA",
    "datasets/PAPILAmkdir": "datasets/PAPILA",
    "datasets/G1020mkdir": "datasets/G1020",
    "datasets/ORIGAmkdir": "datasets/ORIGA",
    "backendmkdir": "backend",
    "frontendmkdir": "frontend",
    "scriptsmkdir": "scripts",
    "environmentmkdir": "environment",
    "experimentsmkdir": "experiments",
    "experiments/DenseNet121_5Foldmkdir": "experiments/DenseNet121_5Fold",
    "experiments/DenseNet121_5Fold/checkpointsmkdir": "experiments/DenseNet121_5Fold/checkpoints",
    "experiments/DenseNet121_5Fold/splitsmkdir": "experiments/DenseNet121_5Fold/splits",
    "experiments/DenseNet121_5Fold/resultsmkdir": "experiments/DenseNet121_5Fold/results",
    "experiments/DenseNet121_5Fold/figuresmkdir": "experiments/DenseNet121_5Fold/figures",
    "experiments/DenseNet121_5Fold/logsmkdir": "experiments/DenseNet121_5Fold/logs",
    "modelsmkdir": "models",
    "models/EfficientNetB0mkdir": "models/EfficientNetB0",
    "models/DenseNet121mkdir": "models/DenseNet121",
}

for old, new in RENAMES.items():
    source = ROOT / old
    destination = ROOT / new

    if source.exists() and not destination.exists():
        source.rename(destination)
        print(f"FIXED: {old} -> {new}")
    elif destination.exists():
        print(f"ALREADY EXISTS: {new}")
    else:
        print(f"NOT FOUND: {old}")

print("\nFolder correction completed.")
