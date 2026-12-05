
from pathlib import Path
from PIL import Image
import csv

# مسیر اصلی دیتاست‌ها در سیستم
BASE_DIR = Path(r"E:\Glaucoma_Local\datasets")

# پسوندهای فایل تصویری
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# نام چهار دیتاست مورد بررسی
DATASETS = ["ACRIMA", "PAPILA", "G1020", "ORIGA"]


def inspect_dataset(dataset_name):
    """بررسی ساختار، تعداد تصاویر و سلامت فایل‌های یک دیتاست"""

    root = BASE_DIR / dataset_name

    print("\n" + "=" * 65)
    print(f"DATASET: {dataset_name}")
    print("=" * 65)

    if not root.exists():
        print("ERROR: Dataset folder not found!")
        return

    # پیدا کردن تمام تصاویر در زیرپوشه‌ها
    image_files = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    print(f"\nTotal images: {len(image_files)}")

    # بررسی قابل خواندن بودن تصاویر
    valid_images = 0
    broken_images = []

    for image_path in image_files:
        try:
            with Image.open(image_path) as img:
                img.verify()
            valid_images += 1
        except Exception as error:
            broken_images.append((image_path, str(error)))

    print(f"Valid images: {valid_images}")
    print(f"Unreadable images: {len(broken_images)}")

    if broken_images:
        print("\nFirst unreadable files:")
        for path, error in broken_images[:10]:
            print(f"  {path}")

    # نمایش پوشه‌های اصلی
    print("\nTop-level folders:")
    for item in sorted(root.iterdir()):
        if item.is_dir():
            print(f"  [DIR] {item.name}")

    # پیدا کردن فایل‌های اطلاعات و برچسب
    table_files = [
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".txt"}
    ]

    print("\nMetadata / label files:")
    if table_files:
        for path in table_files[:25]:
            print(f"  {path.relative_to(root)}")
        if len(table_files) > 25:
            print(f"  ... and {len(table_files) - 25} more files")
    else:
        print("  No metadata files found.")

    # بررسی فایل برچسب اصلی ORIGA
    if dataset_name == "ORIGA":
        csv_files = [
            p for p in table_files
            if p.name.lower() == "glaucoma.csv"
        ]

        if csv_files:
            label_file = csv_files[0]
            print("\nORIGA LABEL CHECK:")

            try:
                with open(label_file, "r", encoding="utf-8-sig",
                          newline="") as file:
                    reader = csv.DictReader(file)
                    rows = list(reader)

                print(f"CSV rows: {len(rows)}")
                print(f"CSV columns: {reader.fieldnames}")

                if rows and "Filename" in reader.fieldnames:
                    image_dir = root / "ORIGA" / "ORIGA" / "Images"

                    matched = 0
                    missing = []

                    for row in rows:
                        filename = row["Filename"]
                        if (image_dir / filename).is_file():
                            matched += 1
                        else:
                            missing.append(filename)

                    print(f"Images matched with labels: {matched}")
                    print(f"Images missing from labeled folder: {len(missing)}")

                    if missing:
                        print("First missing filenames:", missing[:10])

                if rows and "Glaucoma" in reader.fieldnames:
                    counts = {}
                    for row in rows:
                        label = row["Glaucoma"]
                        counts[label] = counts.get(label, 0) + 1
                    print("Glaucoma label distribution:", counts)

            except Exception as error:
                print("Could not read ORIGA labels:", error)


# اجرای بررسی برای هر چهار دیتاست
print("GLAUCOMA DATASET VALIDATION")
print("This script does not modify or delete any files.")

for name in DATASETS:
    inspect_dataset(name)

print("\n" + "=" * 65)
print("VALIDATION FINISHED")
print("=" * 65)
