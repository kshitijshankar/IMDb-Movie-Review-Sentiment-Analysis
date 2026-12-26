
# ============================================================
# PROJECT: IMDb MOVIE REVIEW SENTIMENT ANALYSIS
# AUTHOR: Data Analyst Portfolio Project
# DESCRIPTION:
# Exploratory Data Analysis, NLP, and Machine Learning
# ============================================================

# 1. IMPORT LIBRARIES
import os
import re
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import joblib

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# ============================================================
# 2. CONFIGURATION
# ============================================================

DATASET_PATH = "IMDB Dataset.csv"
OUTPUT_FOLDER = "outputs"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Download required NLTK resources
nltk.download("stopwords", quiet=True)

stop_words = set(stopwords.words("english"))
stop_words.add("br")

ps = PorterStemmer()

# ============================================================
# 3. LOAD DATASET
# ============================================================

df = pd.read_csv(DATASET_PATH)

print("\n========== DATASET OVERVIEW ==========")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nDescriptive Statistics:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nSentiment Labels:")
print(df["sentiment"].unique())

print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

# Remove missing and duplicate records
df.dropna(subset=["review", "sentiment"], inplace=True)
df.drop_duplicates(inplace=True)

df["review"] = df["review"].astype(str)
df["sentiment"] = df["sentiment"].str.lower().str.strip()

df = df[df["sentiment"].isin(["positive", "negative"])].copy()

print("\nCleaned Dataset Shape:", df.shape)

# ============================================================
# 4. SENTIMENT DISTRIBUTION
# ============================================================

sentiment_counts = df["sentiment"].value_counts()

plt.figure(figsize=(7, 6))

plt.pie(
    sentiment_counts,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    startangle=90,
    colors=["#2ECC71", "#E74C3C"],
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)

plt.title("IMDb Sentiment Distribution", fontsize=15, weight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}/sentiment_distribution.png")
plt.show()

# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

df["char_count"] = df["review"].apply(len)

df["word_count"] = df["review"].apply(
    lambda x: len(x.split())
)

df["sentence_count"] = df["review"].str.count(r"[.!?]")

df["average_word_length"] = (
    df["char_count"] / df["word_count"].replace(0, np.nan)
)

df["average_sentence_length"] = (
    df["word_count"] / df["sentence_count"].replace(0, np.nan)
)

print("\n========== FEATURE ENGINEERING ==========")

print(df[[
    "sentiment",
    "char_count",
    "word_count",
    "sentence_count",
    "average_word_length",
    "average_sentence_length"
]].head())

print("\nFeature Statistics:")
print(df[[
    "char_count",
    "word_count",
    "sentence_count",
    "average_word_length",
    "average_sentence_length"
]].describe())

# ============================================================
# 6. REVIEW LENGTH DISTRIBUTION
# ============================================================

features = [
    ("word_count", "Word Count Distribution"),
    ("char_count", "Character Count Distribution"),
    ("sentence_count", "Sentence Count Distribution")
]

for column, title in features:

    plt.figure(figsize=(9, 5))

    plt.hist(
        df[column].dropna(),
        bins=50,
        edgecolor="black",
        alpha=0.75
    )

    plt.title(title, fontsize=14, weight="bold")
    plt.xlabel(column.replace("_", " ").title())
    plt.ylabel("Frequency")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/{column}_distribution.png")
    plt.show()

# ============================================================
# 7. POSITIVE VS NEGATIVE COMPARISON
# ============================================================

print("\n========== SENTIMENT COMPARISON ==========")

comparison = df.groupby("sentiment")[
    ["word_count", "char_count", "sentence_count"]
].agg(["count", "mean", "median", "min", "max", "std"])

print(comparison)

comparison_features = [
    ("word_count", "Word Count"),
    ("char_count", "Character Count"),
    ("sentence_count", "Sentence Count")
]

for column, title in comparison_features:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="sentiment",
        y=column,
        hue="sentiment",
        palette=["#E74C3C", "#2ECC71"],
        legend=False
    )

    plt.title(f"{title} by Sentiment", weight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/{column}_comparison.png")
    plt.show()

# ============================================================
# 8. WORD COUNT VS CHARACTER COUNT
# ============================================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="word_count",
    y="char_count",
    hue="sentiment",
    alpha=0.4,
    palette=["red", "green"]
)

plt.title("Word Count vs Character Count")
plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}/word_character_scatter.png")
plt.show()

# ============================================================
# 9. TEXT QUALITY ANALYSIS
# ============================================================

df["html_tag_count"] = df["review"].str.count(r"<[^>]+>")

df["special_char_count"] = df["review"].str.count(
    r"[^a-zA-Z0-9\s]"
)

df["exclamation_count"] = df["review"].str.count(r"!")
df["question_count"] = df["review"].str.count(r"\?")
df["period_count"] = df["review"].str.count(r"\.")
df["comma_count"] = df["review"].str.count(r",")
df["ellipsis_count"] = df["review"].str.count(r"\.\.\.")

df["uppercase_count"] = df["review"].str.count(r"[A-Z]")
df["lowercase_count"] = df["review"].str.count(r"[a-z]")

df["uppercase_percentage"] = (
    df["uppercase_count"] /
    df["review"].str.count(r"[a-zA-Z]").replace(0, np.nan)
) * 100

df["number_count"] = df["review"].str.count(r"[0-9]")

df["extra_whitespace"] = df["review"].str.count(r"\s{2,}")

df["url_count"] = df["review"].str.count(
    r"https?://\S+|www\.\S+"
)

print("\n========== TEXT QUALITY REPORT ==========")

quality_report = pd.DataFrame({
    "Metric": [
        "Reviews containing HTML",
        "Reviews containing special characters",
        "Reviews containing numbers",
        "Reviews containing URLs",
        "Reviews with repeated whitespace"
    ],

    "Count": [
        (df["html_tag_count"] > 0).sum(),
        (df["special_char_count"] > 0).sum(),
        (df["number_count"] > 0).sum(),
        (df["url_count"] > 0).sum(),
        (df["extra_whitespace"] > 0).sum()
    ]
})

quality_report["Percentage"] = (
    quality_report["Count"] / len(df) * 100
)

print(quality_report)

# Punctuation analysis

punctuation_summary = df[[
    "exclamation_count",
    "question_count",
    "period_count",
    "comma_count",
    "ellipsis_count"
]].sum()

plt.figure(figsize=(9, 5))

punctuation_summary.plot(kind="bar", edgecolor="black")

plt.title("Punctuation Usage Across Reviews")
plt.xlabel("Punctuation Type")
plt.ylabel("Total Occurrences")
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}/punctuation_analysis.png")
plt.show()

# ============================================================
# 10. WORD FREQUENCY ANALYSIS
# ============================================================

def get_words(texts):

    all_text = " ".join(texts).lower()

    words = re.findall(r"\b[a-zA-Z]+\b", all_text)

    return words


all_words = get_words(df["review"])

positive_words = get_words(
    df.loc[df["sentiment"] == "positive", "review"]
)

negative_words = get_words(
    df.loc[df["sentiment"] == "negative", "review"]
)

all_word_counts = Counter(all_words)

positive_word_counts = Counter(positive_words)

negative_word_counts = Counter(negative_words)

print("\nTop 20 Overall Words:")
print(all_word_counts.most_common(20))

print("\nTop 20 Positive Words:")
print(positive_word_counts.most_common(20))

print("\nTop 20 Negative Words:")
print(negative_word_counts.most_common(20))

# Remove stopwords

filtered_words = [
    word for word in all_words
    if word not in stop_words
]

filtered_counts = Counter(filtered_words)

print("\nTop 20 Words After Stopword Removal:")
print(filtered_counts.most_common(20))

# Most common words visualization

top_words = pd.DataFrame(
    filtered_counts.most_common(20),
    columns=["Word", "Frequency"]
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=top_words,
    x="Frequency",
    y="Word",
    hue="Word",
    palette="viridis",
    legend=False
)

plt.title("Top 20 Most Frequent Words")
plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}/top_words.png")
plt.show()

# ============================================================
# 11. OUTLIER ANALYSIS
# ============================================================

short_threshold = df["word_count"].quantile(0.01)
long_threshold = df["word_count"].quantile(0.999)

short_reviews = df[df["word_count"] <= short_threshold]

long_reviews = df[df["word_count"] >= long_threshold]

print("\n========== OUTLIER ANALYSIS ==========")

print("Shortest 1% Threshold:", short_threshold)
print("Shortest Reviews:", len(short_reviews))

print("Longest 0.1% Threshold:", long_threshold)
print("Longest Reviews:", len(long_reviews))

def unique_word_ratio(text):

    words = str(text).lower().split()

    if not words:
        return 1.0

    return len(set(words)) / len(words)


df["unique_word_ratio"] = df["review"].apply(
    unique_word_ratio
)

repeated_word_outliers = df[
    df["unique_word_ratio"] < 0.3
]

print(
    "Highly Repetitive Reviews:",
    len(repeated_word_outliers)
)

# ============================================================
# 12. NLP TEXT PREPROCESSING
# ============================================================

def clean_text(text):

    text = re.sub(r"<[^>]+>", " ", str(text))

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = text.lower()

    tokens = text.split()

    cleaned_tokens = [
        ps.stem(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(cleaned_tokens)


print("\n========== TEXT PREPROCESSING ==========")

df["cleaned_review"] = df["review"].apply(clean_text)

print(df[["review", "cleaned_review"]].head(5))

# ============================================================
# 13. TRAIN TEST SPLIT
# ============================================================

X = df["cleaned_review"]

y = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ============================================================
# 14. TF-IDF VECTORIZATION
# ============================================================

tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Training Shape:", X_train_tfidf.shape)
print("TF-IDF Testing Shape:", X_test_tfidf.shape)

# ============================================================
# 15. LOGISTIC REGRESSION MODEL
# ============================================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("\nModel Training Completed Successfully!")

# ============================================================
# 16. MODEL PREDICTION
# ============================================================

y_pred = model.predict(X_test_tfidf)

# ============================================================
# 17. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Negative", "Positive"]
    )
)

# ============================================================
# 18. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

fig, ax = plt.subplots(figsize=(7, 6))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.title("IMDb Sentiment Analysis - Confusion Matrix")

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}/confusion_matrix.png")
plt.show()

# ============================================================
# 19. MODEL PERFORMANCE VISUALIZATION
# ============================================================

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

plt.figure(figsize=(9, 5))

sns.barplot(
    x=list(metrics.keys()),
    y=list(metrics.values()),
    hue=list(metrics.keys()),
    palette="viridis",
    legend=False
)

plt.ylim(0, 1)
plt.title("Model Performance Metrics")
plt.ylabel("Score")

plt.tight_layout()
plt.savefig(f"{OUTPUT_FOLDER}/model_performance.png")
plt.show()

# ============================================================
# 20. SAVE MODEL AND TF-IDF VECTORIZER
# ============================================================

joblib.dump(
    model,
    "imdb_sentiment_model.pkl"
)

joblib.dump(
    tfidf,
    "tfidf_vectorizer.pkl"
)

print("\nModel and Vectorizer Saved Successfully!")

# ============================================================
# 21. CUSTOM REVIEW SENTIMENT PREDICTION
# ============================================================

print("\n========== CUSTOM SENTIMENT PREDICTION ==========")

while True:

    user_input = input(
        "\nEnter a movie review (or type 'exit' to stop): "
    )

    if user_input.lower().strip() == "exit":
        print("Thank you for using the IMDb Sentiment Analyzer!")
        break

    if not user_input.strip():

        print("Please enter a valid movie review.")
        continue

    cleaned_input = clean_text(user_input)

    transformed_input = tfidf.transform([cleaned_input])

    prediction = model.predict(transformed_input)[0]

    probabilities = model.predict_proba(transformed_input)[0]

    sentiment_label = (
        "Positive" if prediction == 1 else "Negative"
    )

    confidence = probabilities[prediction] * 100

    print("\nOriginal Review:", user_input)

    print("Cleaned Review:", cleaned_input)

    print("Predicted Sentiment:", sentiment_label)

    print(f"Prediction Confidence: {confidence:.2f}%")

# ============================================================
# PROJECT COMPLETED
# ============================================================

print("\nIMDb MOVIE REVIEW SENTIMENT ANALYSIS COMPLETED!")
