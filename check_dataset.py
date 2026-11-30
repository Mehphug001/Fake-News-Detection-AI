
import pandas as pd

df = pd.read_csv("dataset/processed_news.csv")

print("\nDATASET LABEL DISTRIBUTION")
print(df["label"].value_counts())

print("\nREAL NEWS EXAMPLES")
print(
    df[df["label"] == 0][["title", "text"]]
    .head(3)
    .to_string(index=False)
)

print("\nFAKE NEWS EXAMPLES")
print(
    df[df["label"] == 1][["title", "text"]]
    .head(3)
    .to_string(index=False)
)

print("\nSOURCE KEYWORD COUNTS")

for word in ["Reuters", "WASHINGTON", "Breaking", "says"]:
    print(f"\n{word}")

    for label, name in [(0, "Real"), (1, "Fake")]:
        count = df[df["label"] == label]["text"].str.contains(
            word, case=False, na=False
        ).sum()

        print(f"{name}: {count}")
