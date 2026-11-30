
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load dataset
df = pd.read_csv("dataset/processed_news.csv")

X = df["content"].fillna("")
y = df["label"]

# Recreate the same split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30,
    random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50,
    random_state=42, stratify=y_temp
)

# Load model
model = joblib.load("models/best_model.pkl")

# Predict validation data
predictions = model.predict(X_val)

# Find real news predicted as fake
errors = (y_val == 0) & (predictions == 1)

error_indices = X_val[errors].index[:5]

print("\nREAL NEWS INCORRECTLY CLASSIFIED AS FAKE")
print("=" * 70)

for number, index in enumerate(error_indices, start=1):

    print(f"\nARTICLE {number}")
    print("-" * 70)

    print("Headline:", df.loc[index, "title"])
    print("\nArticle:")
    print(str(df.loc[index, "text"])[:1500])

    score = model.decision_function([X.loc[index]])[0]
    print("\nDecision score:", round(float(score), 4))
    print("Actual label: REAL")
    print("Predicted label: FAKE")

print("\nTotal false positives:", int(errors.sum()))
