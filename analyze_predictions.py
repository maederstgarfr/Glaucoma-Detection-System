import pandas as pd
import numpy as np

p = pd.read_csv(r"outputs\predictions_fold1_valbest.csv")
classes = [0, 1, 2]

print("\n===== 1. CLASS DISTRIBUTION =====")
print("Actual counts:")
print(p["actual"].value_counts().sort_index().to_string())
print("\nPredicted counts:")
print(p["predicted"].value_counts().sort_index().to_string())

print("\n===== 2. CONFUSION MATRIX =====")
cm = pd.crosstab(
    p["actual"], p["predicted"],
    rownames=["Actual"], colnames=["Predicted"],
    dropna=False
).reindex(index=classes, columns=classes, fill_value=0)
print(cm)

print("\n===== 3. PER-CLASS METRICS =====")
for c in classes:
    tp = ((p.actual == c) & (p.predicted == c)).sum()
    fp = ((p.actual != c) & (p.predicted == c)).sum()
    fn = ((p.actual == c) & (p.predicted != c)).sum()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"Class {c}: precision={precision:.3f}, recall={recall:.3f}, F1={f1:.3f}, support={(p.actual == c).sum()}")

p["correct"] = p["actual"] == p["predicted"]
p["confidence"] = p[["prob_class_0", "prob_class_1", "prob_class_2"]].max(axis=1)

print("\n===== 4. OVERALL =====")
print(f"Correct: {p.correct.sum()}/{len(p)}")
print(f"Accuracy: {p.correct.mean():.4f}")
print(f"Mean confidence, correct predictions: {p.loc[p.correct, 'confidence'].mean():.4f}")
print(f"Mean confidence, wrong predictions: {p.loc[~p.correct, 'confidence'].mean():.4f}")

print("\n===== 5. MISCLASSIFIED IMAGES =====")
wrong = p.loc[~p.correct].copy()
wrong["prob_actual"] = wrong.apply(lambda r: r[f"prob_class_{int(r.actual)}"], axis=1)
wrong = wrong.sort_values("confidence", ascending=False)
print(wrong[["image", "patient_id", "actual", "predicted", "confidence", "prob_actual"]].to_string(index=False))

print("\n===== 6. PATIENTS WITH BOTH EYES WRONG =====")
per_patient = p.groupby("patient_id").agg(
    images=("image", "count"),
    wrong=("correct", lambda s: int((~s).sum()))
)
both_wrong = per_patient[(per_patient.images == 2) & (per_patient.wrong == 2)]
print(f"Patients with both eyes misclassified: {len(both_wrong)}")
print(both_wrong.to_string() if len(both_wrong) else "None")

print("\n===== END =====")
