import pandas as pd
import re
import os


#Dataset paths
FAKE_PATH="dataset/Fake.csv"
REAL_PATH="dataset/True.csv"

#Check files
if not os.path.exists(FAKE_PATH):
    raise FileNotFoundError("Fake.csv not found in dataset folder")

if not os.path.exists(REAL_PATH):
    raise FileNotFoundError("True.csv not found in dataset folder")


fake=pd.read_csv(FAKE_PATH)
real=pd.read_csv(REAL_PATH)

print("Fake Dataset:",fake.shape)
print("Real Dataset:",real.shape)


#Assign labels
#1=Fake , 0=Real

fake["label"]=1
real["label"]=0


# Combine
df = pd.concat([fake, real], ignore_index=True)

# Remove missing records
df = df.dropna(subset=["title", "text"])


# Normalize text
def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Combine title and article
df["content"] = (
    df["title"].astype(str) + " " +
    df["text"].astype(str)
)

# Remove exact duplicate articles
df["normalized"] = df["content"].apply(normalize_text)



df = df.drop_duplicates(
    subset=["normalized"]
).copy()


# Keep required columns
df = df[
    ["title", "text", "content", "label"]
]


# Shuffle
df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# Save processed dataset
df.to_csv(
    "dataset/processed_news.csv",
    index=False
)



print("\nDataset preparation completed!")
print("\nFinal dataset shape:", df.shape)

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nFirst five records:")
print(df.head())