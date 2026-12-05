
# -*- coding: utf-8 -*-

from pathlib import Path
import pandas as pd

BASE = Path(r"E:\Glaucoma_Local\datasets\PAPILA")
CLINICAL = BASE / "Papila" / "ClinicalData"

for eye in ["od", "os"]:

    file = CLINICAL / f"patient_data_{eye}.xlsx"

    print("\n" + "=" * 65)
    print("PAPILA:", eye.upper())
    print("=" * 65)

    # ردیف سوم فایل Excel، عنوان ID را دارد.
    # دو ردیف بعد از عنوان نیز توضیحات اضافی هستند.
    df = pd.read_excel(file, header=2)

    # حذف ردیف‌های توضیحی فاقد شناسه بیمار
    df = df[df.iloc[:, 0].astype(str).str.match(r"#\d+", na=False)].copy()

    # تنظیم نام ستون‌ها
    df.columns = [
        "ID", "Age", "Gender", "Diagnosis",
        "Dioptre_1", "Dioptre_2", "Astigmatism",
        "Phakic", "IOP_Pneumatic", "IOP_Perkins",
        "Pachymetry", "Axial_Length", "VF_MD"
    ]

    # تبدیل مقادیر تشخیص به عدد
    df["Diagnosis"] = pd.to_numeric(
        df["Diagnosis"], errors="coerce"
    )

    print("\nNumber of records:", len(df))

    print("\nFirst 10 records:")
    print(df.head(10).to_string(index=False))

    print("\nDiagnosis distribution:")
    print(
        df["Diagnosis"]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nUnique Diagnosis values:")
    print(sorted(df["Diagnosis"].dropna().unique().tolist()))

    print("\nPatient ID samples:")
    print(df["ID"].head(15).tolist())

print("\nInspection completed. No files modified.")
