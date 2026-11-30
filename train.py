
import pandas as pd
import numpy as np
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

from text_utils import clean_text

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("dataset/processed_news.csv")

X = df["content"].fillna("")
y = df["label"]

print("Dataset shape:", df.shape)

# 2. Split dataset: 70% train, 15% validation, 15% test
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

print("\nData split completed!")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# 3. Define ML models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Multinomial Naive Bayes": MultinomialNB(),

    "Passive Aggressive": PassiveAggressiveClassifier(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
        tol=1e-3
    )
}

# 4. Create output folders
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

results = []
trained_models = {}

# 5. Train and evaluate models
for name, classifier in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            lowercase=False,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    # Validation prediction
    val_predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, val_predictions)
    precision = precision_score(
        y_val, val_predictions, average="macro"
    )
    recall = recall_score(
        y_val, val_predictions, average="macro"
    )
    f1 = f1_score(
        y_val, val_predictions, average="macro"
    )

    print("Validation Accuracy:", round(accuracy, 4))
    print("Validation Precision:", round(precision, 4))
    print("Validation Recall:", round(recall, 4))
    print("Validation F1 Score:", round(f1, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = pipeline

# 6. Compare models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

# 7. Select best model using validation F1
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# 8. Evaluate best model on test set ONCE
test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, average="macro"
)
test_recall = recall_score(
    y_test, test_predictions, average="macro"
)
test_f1 = f1_score(
    y_test, test_predictions, average="macro"
)

print("\nFINAL TEST RESULTS")
print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1 Score:", round(test_f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Real News", "Fake News"]
))

# 9. Save best model
joblib.dump(best_model, "models/best_model.pkl")

# 10. Save final metrics
final_metrics = {
    "best_model": best_model_name,
    "test_accuracy": float(test_accuracy),
    "test_precision": float(test_precision),
    "test_recall": float(test_recall),
    "test_f1_score": float(test_f1)
}

with open("results/final_metrics.json", "w") as file:
    json.dump(final_metrics, file, indent=4)

print("\nTraining completed successfully!")
print("Best model saved in models/best_model.pkl")
