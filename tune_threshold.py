
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("dataset/processed_news.csv")

X = df["content"].fillna("")
y = df["label"]

# 2. Recreate the exact same data split as train.py
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# 3. Load the trained model
model = joblib.load("models/best_model.pkl")

# 4. Get decision scores on validation data
scores = model.decision_function(X_val)

# 5. Create possible thresholds
thresholds = np.unique(
    np.append(
        np.quantile(scores, np.linspace(0.01, 0.99, 99)),
        0.0
    )
)

results = []

# 6. Evaluate each threshold
for threshold in thresholds:

    predictions = (scores > threshold).astype(int)

    accuracy = accuracy_score(y_val, predictions)

    macro_precision = precision_score(
        y_val, predictions, average="macro", zero_division=0
    )

    macro_recall = recall_score(
        y_val, predictions, average="macro", zero_division=0
    )

    macro_f1 = f1_score(
        y_val, predictions, average="macro", zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": float(threshold),
        "Accuracy": accuracy,
        "Macro Precision": macro_precision,
        "Macro Recall": macro_recall,
        "Macro F1": macro_f1,
        "Real Correct": int(tn),
        "Real Incorrectly Fake": int(fp),
        "Fake Incorrectly Real": int(fn),
        "Fake Correct": int(tp)
    })

# 7. Sort by macro F1
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

# 8. Display best thresholds
print("\n" + "=" * 75)
print("             DECISION THRESHOLD COMPARISON")
print("=" * 75)

print(results_df.head(10).to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

# 9. Show current threshold performance
current = results_df.iloc[
    (results_df["Threshold"] - 0).abs().argmin()
]

best = results_df.iloc[0]

print("\nCURRENT THRESHOLD: 0.0")
print("Current Macro F1:", round(current["Macro F1"], 4))

print("\nBEST VALIDATION THRESHOLD:")
print("Threshold:", round(best["Threshold"], 4))
print("Accuracy:", round(best["Accuracy"], 4))
print("Macro Precision:", round(best["Macro Precision"], 4))
print("Macro Recall:", round(best["Macro Recall"], 4))
print("Macro F1:", round(best["Macro F1"], 4))

print("\nCONFUSION DETAILS AT BEST THRESHOLD")
print("Real correctly identified:", int(best["Real Correct"]))
print("Real incorrectly predicted Fake:",
      int(best["Real Incorrectly Fake"]))
print("Fake incorrectly predicted Real:",
      int(best["Fake Incorrectly Real"]))
print("Fake correctly identified:", int(best["Fake Correct"]))

# 10. Save comparison
results_df.to_csv(
    "results/threshold_comparison.csv",
    index=False
)

print("\nSaved: results/threshold_comparison.csv")
print("\nThreshold testing completed!")
