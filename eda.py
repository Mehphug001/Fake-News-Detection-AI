import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


#Load Proessed dataset
df=pd.read_csv("dataset/processed_news.csv")


print("Dataset Shape:",df.shape)
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())


# Class distribution
print("\nNews Distribution:")
print(df["label"].value_counts())


# Add readable labels
df["news_type"] = df["label"].map({
    0: "Real News",
    1: "Fake News"
})


# Plot 1: Fake vs Real News
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="news_type")
plt.title("Fake vs Real News Distribution")
plt.xlabel("News Category")
plt.ylabel("Number of Articles")
plt.tight_layout()
plt.savefig("class_distribution.png")
plt.show()



# Plot 2: Article length
df["text_length"] = df["text"].astype(str).apply(len)

plt.figure(figsize=(9, 5))
sns.histplot(
    data=df,
    x="text_length",
    hue="news_type",
    bins=50,
    kde=True
)
plt.title("Article Length Distribution")
plt.xlabel("Article Length (Characters)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("article_length.png")
plt.show()

print("\nEDA completed successfully!")