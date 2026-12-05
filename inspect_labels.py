
# -*- coding: utf-8 -*-

"""
بررسی ساختار برچسب‌ها و شناسه بیماران در دیتاست‌های گلوکوم
این اسکریپت فقط خواندنی است و هیچ فایلی را تغییر نمی‌دهد.
"""

from pathlib import Path
import pandas as pd
import re

# مسیر اصلی پروژه
BASE = Path(r"E:\Glaucoma_Local")
DATASETS = BASE / "datasets"

print("=" * 65)
print("GLAUCOMA DATASET LABEL INSPECTION")
print("=" * 65)


# ---------------------------------------------------------
# 1. بررسی فایل‌های CSV و Excel دیتاست PAPILA
# ---------------------------------------------------------

papila_dir = DATASETS / "PAPILA"

print("\n[PAPILA METADATA FILES]")

for file in papila_dir.rglob("*"):
    if file.suffix.lower() in [".xlsx", ".xls", ".csv"]:
        print(f"\nFile: {file.relative_to(papila_dir)}")

        try:
            if file.suffix.lower() in [".xlsx", ".xls"]:
                excel = pd.ExcelFile(file)
                print("Sheets:", excel.sheet_names)

                for sheet in excel.sheet_names:
                    df = pd.read_excel(file, sheet_name=sheet)
                    print("\nSheet:", sheet)
                    print("Shape:", df.shape)
                    print("Columns:", list(df.columns))
                    print(df.head(5).to_string(index=False))

            else:
                df = pd.read_csv(file)
                print("Shape:", df.shape)
                print("Columns:", list(df.columns))
                print(df.head(5).to_string(index=False))

        except Exception as e:
            print("READ ERROR:", e)


# ---------------------------------------------------------
# 2. استخراج شناسه بیمار از نام تصاویر PAPILA
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("[PAPILA IMAGE IDENTIFIERS]")
print("=" * 65)

papila_images = []

for file in papila_dir.rglob("*"):
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
        # فقط تصاویر اصلی شبکیه را در نظر می‌گیریم.
        # تصاویر contour و segmentation وارد این فهرست نمی‌شوند.
        if re.fullmatch(r"RET\d+(OD|OS)", file.stem, re.IGNORECASE):
            papila_images.append(file)

patients = set()
eyes = {"OD": 0, "OS": 0}
unmatched = []

for file in papila_images:
    match = re.fullmatch(
        r"(RET\d+)(OD|OS)",
        file.stem,
        re.IGNORECASE
    )

    if match:
        patients.add(match.group(1).upper())
        eyes[match.group(2).upper()] += 1
    else:
        unmatched.append(file.name)

print("Original retinal images:", len(papila_images))
print("Unique patients:", len(patients))
print("Right eyes (OD):", eyes["OD"])
print("Left eyes (OS):", eyes["OS"])
print("Unmatched filenames:", len(unmatched))

if unmatched:
    print("Examples:", unmatched[:10])


# ---------------------------------------------------------
# 3. بررسی ساختار ACRIMA
# ---------------------------------------------------------

acrima_dir = DATASETS / "ACRIMA"

print("\n" + "=" * 65)
print("[ACRIMA FILES]")
print("=" * 65)

acrima_images = []

for file in acrima_dir.rglob("*"):
    if file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
        acrima_images.append(file)

print("Total images:", len(acrima_images))

# نمایش نمونه نام فایل‌ها برای بررسی امکان استخراج شناسه بیمار
print("\nSample filenames:")

for file in acrima_images[:25]:
    print(file.name)


# ---------------------------------------------------------
# 4. پایان گزارش
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("INSPECTION COMPLETED")
print("No dataset files were modified.")
print("=" * 65)
