# 🎬 IMDb Movie Review Sentiment Analysis

> 🧠 **An end-to-end Python and Machine Learning project that analyzes IMDb movie reviews, explores text patterns, and classifies audience sentiment as Positive or Negative using Natural Language Processing (NLP) and Logistic Regression.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?logo=pandas&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-NLTK-4B8BBE)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white)
![Project](https://img.shields.io/badge/Project-Sentiment_Analysis-7B2CBF)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## 📌 Project at a Glance

| **🧩 Component** | **🔧 Technology / Description** |
|---|---|
| 🎬 Project Type | **Python Data Analysis / NLP / Binary Sentiment Classification** |
| 📥 Primary Dataset | **IMDb Movie Reviews Dataset** |
| 📄 Dataset File | `IMDB Dataset.csv` |
| 🧾 Raw Records | **50,000 movie reviews** |
| 🏷️ Target Variable | `sentiment` — Positive / Negative |
| ⚖️ Raw Class Distribution | **25,000 Positive and 25,000 Negative reviews** |
| 🐍 Programming Language | **Python** |
| 📚 NLP Library | **NLTK** |
| 🔠 Text Vectorization | **TF-IDF (Unigrams and Bigrams)** |
| 🤖 Machine Learning Model | **Logistic Regression** |
| 📊 Analysis | **EDA, feature engineering, text-quality and word-frequency analysis** |
| 📈 Evaluation | **Accuracy, Precision, Recall, F1-score and Confusion Matrix** |
| 💻 Development Environment | **Jupyter Notebook / Google Colab / Python** |


---

## 🖥️ Project Dashboard

The dashboard below provides a visual overview of the IMDb Movie Review Sentiment Analysis project, including the workflow, key insights, sentiment distribution and model-performance summary.

<p align="center">
  <img src="screenshots/dashboard_overview.webp" alt="IMDb Movie Review Sentiment Analysis dashboard" width="100%">
</p>

---

## 📸 Project Outputs & Visualizations

The following screenshots are included in this repository so visitors can scroll through the project's main analytical outputs.

### 1. Sentiment Distribution

Shows the positive and negative review split after the data preparation shown in the analysis output.

<p align="center">
  <img src="screenshots/sentiment_distribution.webp" alt="IMDb sentiment distribution chart" width="80%">
</p>

### 2. Word Count Distribution

Displays how the number of words varies across movie reviews.

<p align="center">
  <img src="screenshots/word_count_distribution.webp" alt="IMDb review word count distribution" width="90%">
</p>

### 3. Character Count Distribution

Displays the distribution of review lengths measured by character count.

<p align="center">
  <img src="screenshots/char_count_distribution.webp" alt="IMDb review character count distribution" width="90%">
</p>

### 4. Most Frequent Words

Highlights the 20 most frequent words identified in the review text.

<p align="center">
  <img src="screenshots/top_words.webp" alt="Top 20 most frequent words in IMDb reviews" width="90%">
</p>

### 5. Confusion Matrix

Compares the actual sentiment labels with the model's predicted labels on the test set.

<p align="center">
  <img src="screenshots/confusion_matrix.webp" alt="IMDb sentiment analysis confusion matrix" width="80%">
</p>

### 6. Model Performance

Summarizes the Logistic Regression model's accuracy, precision, recall and F1-score.

<p align="center">
  <img src="screenshots/model_performance.webp" alt="Logistic Regression model performance metrics" width="90%">
</p>

> **Note:** These images are the supplied project output screenshots. The dashboard is a visual project summary; the individual charts show the corresponding analysis and evaluation outputs. The model metrics shown above are the values visible in the supplied performance screenshot.

---

## 🎯 Project Goal

**Transform raw IMDb movie reviews into meaningful text insights and build a machine learning model that can automatically identify whether a review expresses positive or negative sentiment.**

The project combines exploratory data analysis, text feature engineering, Natural Language Processing, TF-IDF vectorization and Logistic Regression to demonstrate a complete text-classification workflow.

---

## ✨ Key Features

- 🎬 IMDb movie review dataset exploration
- 🔎 Dataset inspection, missing-value checks and duplicate analysis
- ⚖️ Positive vs. negative sentiment distribution
- 🧮 Text feature engineering — word, character and sentence counts
- 📏 Average word length and average sentence length analysis
- 📊 Review-length distribution analysis
- 🔁 Positive vs. negative review comparison
- 🧹 HTML tag and special-character analysis
- ❗ Punctuation, uppercase, numeric-character and URL analysis
- 🔤 Most frequent words in all, positive and negative reviews
- 🛑 Stopword analysis and removal
- 🚩 Text outlier analysis — very short, very long and repetitive reviews
- ✂️ Text preprocessing using NLTK and Porter Stemming
- 🔠 TF-IDF vectorization with unigram and bigram features
- 🤖 Logistic Regression model training
- 📈 Model evaluation using classification metrics
- 🧩 Confusion matrix visualization
- 💬 Sentiment prediction for a new/custom movie review

---

## 🏗️ Project Architecture

```text
                  ┌──────────────────────────────┐
                  │      IMDb Reviews Dataset    │
                  │       IMDB Dataset.csv       │
                  │        50,000 Records        │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │       Data Understanding     │
                  │ Shape, Types, Nulls, Duplicates│
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │ Exploratory Data Analysis    │
                  │ Sentiment & Review Patterns  │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │       Feature Engineering    │
                  │ Word / Character / Sentence  │
                  │ Counts and Text Statistics   │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │       Text Preprocessing     │
                  │ HTML Removal, Stopwords,     │
                  │ Token Filtering, Stemming    │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │       TF-IDF Vectorizer      │
                  │     Unigrams + Bigrams       │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │     Logistic Regression     │
                  │       Model Training        │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │       Model Evaluation       │
                  │ Accuracy / Precision /       │
                  │ Recall / F1 / Confusion      │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │    Custom Review Prediction  │
                  │       Positive / Negative    │
                  └──────────────────────────────┘
```

---

## 🛠️ Tools & Technologies

| **Tool / Technology** | **Purpose** |
|---|---|
| 🐍 **Python** | Core programming language |
| 🧮 **Pandas** | Dataset loading, cleaning and manipulation |
| 🔢 **NumPy** | Numerical operations |
| 📊 **Matplotlib** | Data visualization |
| 🎨 **Seaborn** | Statistical plots and comparisons |
| 📝 **NLTK** | Stopword handling and text preprocessing |
| 🌱 **Porter Stemmer** | Reducing words to their root/stem form |
| 🔠 **TF-IDF Vectorizer** | Converting review text into numerical features |
| 🤖 **Logistic Regression** | Binary sentiment classification |
| 📈 **Scikit-learn** | Train-test split, model training and evaluation |
| 💾 **Joblib** | Saving the trained model and vectorizer |
| 📓 **Jupyter Notebook / Google Colab** | Development and experimentation |
| 🐙 **GitHub** | Version control and portfolio presentation |

---

# Table of Contents

1. [📖 Introduction](#1--introduction)
2. [🔎 Project Overview](#2--project-overview)
3. [❗ Problem Statement](#3--problem-statement)
4. [🎯 Objectives](#4--objectives)
5. [📦 Scope of the Project](#5--scope-of-the-project)
6. [📊 Data Source and Data Fields](#6--data-source-and-data-fields)
7. [🧠 Data Understanding](#7--data-understanding)
8. [🏗️ System Architecture](#8--system-architecture)
9. [🧩 Data Model / Feature Design](#9--data-model--feature-design)
10. [🗂️ Project Structure](#10--project-structure)
11. [🧹 Data Cleaning and Preparation](#11--data-cleaning-and-preparation)
12. [🏷️ Target Classification](#12--target-classification)
13. [🔎 Exploratory Data Analysis](#13--exploratory-data-analysis)
14. [🧮 Feature Engineering](#14--feature-engineering)
15. [📝 Text Quality and Word Analysis](#15--text-quality-and-word-analysis)
16. [✂️ NLP Text Preprocessing](#16--nlp-text-preprocessing)
17. [🔠 TF-IDF Vectorization](#17--tf-idf-vectorization)
18. [🤖 Machine Learning Model](#18--machine-learning-model)
19. [📈 Model Evaluation](#19--model-evaluation)
20. [💬 Custom Review Prediction](#20--custom-review-prediction)
21. [⚙️ Functional Requirements](#21--functional-requirements)
22. [🛡️ Non-Functional Requirements](#22--non-functional-requirements)
23. [🧪 Testing Strategy](#23--testing-strategy)
24. [⚠️ Limitations and Future Enhancements](#24--limitations-and-future-enhancements)
25. [✅ Conclusion](#25--conclusion)

---

# 1. 📖 Introduction

The **IMDb Movie Review Sentiment Analysis** project is a Python-based data analytics and machine learning solution developed to understand audience opinions expressed in movie reviews.

Online movie reviews contain valuable information about viewer satisfaction, storytelling, acting, direction and overall movie experience. However, manually reading and classifying thousands of reviews is time-consuming.

This project uses **Natural Language Processing (NLP)** and **Machine Learning** to analyze review text and classify each review into one of two sentiment categories:

- 🟢 **Positive** — the review expresses a favorable opinion.
- 🔴 **Negative** — the review expresses an unfavorable opinion.

The project begins with data understanding and exploratory analysis, followed by text feature engineering, text-quality analysis, preprocessing, TF-IDF vectorization and Logistic Regression model development.

The final model can predict sentiment for a new movie review entered by the user.

---

# 2. 🔎 Project Overview

The project follows an end-to-end text analytics and machine learning workflow:

1. Load the IMDb movie review dataset using Pandas.
2. Inspect dataset dimensions, columns, data types and sample records.
3. Check missing values and duplicate records.
4. Explore the distribution of positive and negative reviews.
5. Create text-based features such as word count, character count and sentence count.
6. Compare review characteristics across sentiment classes.
7. Analyze HTML tags, punctuation, special characters, numbers, uppercase letters and URLs.
8. Identify frequent words and examine stopword patterns.
9. Detect unusual reviews, including extremely short, long and repetitive text.
10. Clean and preprocess review text using NLTK.
11. Convert the processed text into numerical features using TF-IDF.
12. Split the data into training and testing sets.
13. Train a Logistic Regression classifier.
14. Evaluate the model using classification metrics and a confusion matrix.
15. Predict sentiment for custom movie reviews.

---

# 3. ❗ Problem Statement

Movie review platforms contain large volumes of unstructured text. Although these reviews represent audience opinions, extracting an overall sentiment manually is difficult when the volume of reviews is large.

The project addresses the following questions:

- 🎬 What is the distribution of positive and negative movie reviews?
- ⚖️ Is the dataset balanced across sentiment classes?
- 📝 How long are movie reviews in terms of words, characters and sentences?
- 🔎 Do positive and negative reviews differ in their text characteristics?
- 🧹 How much HTML, punctuation and other noise exists in the review text?
- 🔤 Which words occur most frequently in positive and negative reviews?
- 🚩 Are there unusually short, long or repetitive reviews?
- 🧠 Can review text be converted into meaningful numerical features?
- 🤖 Can a machine learning model classify unseen reviews accurately?
- 💬 Can the trained model predict sentiment for a review entered by a user?

The project addresses these questions through exploratory data analysis and an NLP-based binary classification model.

---

# 4. 🎯 Objectives

- Load and understand the IMDb movie review dataset.
- Inspect data quality, missing values and duplicate records.
- Analyze positive and negative sentiment distribution.
- Perform exploratory data analysis on review characteristics.
- Engineer word-count, character-count and sentence-count features.
- Compare text patterns across sentiment categories.
- Examine text quality and formatting issues.
- Identify common words and stopword patterns.
- Detect unusual text records and potential outliers.
- Apply NLP preprocessing techniques.
- Convert text into numerical features using TF-IDF.
- Train a Logistic Regression classification model.
- Evaluate model performance using standard classification metrics.
- Build a custom review prediction workflow.
- Document the complete project for a data analytics portfolio.

---

# 5. 📦 Scope of the Project

## **5.1 Included**

- IMDb review dataset loading and inspection.
- Missing-value and duplicate analysis.
- Sentiment distribution analysis.
- Univariate and comparative EDA.
- Review-length analysis.
- Text feature engineering.
- HTML and special-character analysis.
- Punctuation and numeric-character analysis.
- Uppercase and URL analysis.
- Word-frequency analysis.
- Stopword analysis.
- Text outlier analysis.
- NLP preprocessing.
- Porter stemming.
- TF-IDF feature extraction.
- Logistic Regression model training.
- Train-test split.
- Model performance evaluation.
- Confusion matrix visualization.
- Custom sentiment prediction.
- Model and vectorizer export using Joblib.

## **5.2 Optional / Future Extensions**

- Compare Logistic Regression with Naive Bayes, Support Vector Machine and Random Forest.
- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
- Add cross-validation.
- Build an interactive Streamlit application.
- Create a sentiment analysis dashboard.
- Add word clouds for positive and negative reviews.
- Perform aspect-based sentiment analysis.
- Experiment with Word2Vec, GloVe or transformer-based embeddings.
- Deploy the model as a web application.
- Add model monitoring and prediction logging.

---

# 6. 📊 Data Source and Data Fields

The project uses the **IMDb Movie Reviews Dataset**, provided as a CSV file.

**Dataset file:** `IMDB Dataset.csv`

The uploaded dataset contains **50,000 records and 2 columns**.

| **Field** | **Meaning** | **Analytical Use** |
|---|---|---|
| `review` | Full movie review text | Text exploration, preprocessing and prediction |
| `sentiment` | Review sentiment label | Target variable for classification |

### Dataset Summary

| **Metric** | **Value** |
|---|---:|
| Total raw records | 50,000 |
| Total columns | 2 |
| Positive reviews | 25,000 |
| Negative reviews | 25,000 |
| Missing review values | 0 |
| Missing sentiment values | 0 |
| Duplicate rows detected in raw file | 418 |
| Raw sentiment distribution | 50% Positive / 50% Negative |

**Data preparation note:** The duplicate count above is from the raw uploaded file. If duplicate rows are removed during preprocessing, the number of records used for analysis and modeling will be lower. The final count should be taken from the executed notebook/script output.

---

# 7. 🧠 Data Understanding

The dataset contains two fields, with each row representing one movie review and its associated sentiment label.

### Data Structure

```text
🎬 IMDb Movie Review Dataset
          │
          ├── review
          │     ├── Review text
          │     ├── Words and sentences
          │     ├── Punctuation
          │     └── Text patterns
          │
          └── sentiment
                ├── positive
                └── negative
```

### Variable Classification

| **Variable** | **Data Type** | **Role** |
|---|---|---|
| `review` | Text / Object | Independent feature |
| `sentiment` | Categorical | Target variable |

The `review` field is unstructured text. It must be cleaned and transformed into numerical features before it can be used by a traditional machine learning algorithm.

---

# 8. 🏗️ System Architecture

```text
┌────────────────────────────────┐
│       IMDb Dataset (CSV)        │
│          50,000 Reviews         │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│       Data Understanding       │
│ Shape, Types, Nulls, Duplicates │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│ Exploratory Data Analysis      │
│ Sentiment & Review Statistics  │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│       Feature Engineering      │
│ Word / Character / Sentence    │
│ Counts and Text Statistics     │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│       Text Preprocessing       │
│ HTML Removal, Stopwords,       │
│ Cleaning and Stemming          │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│        TF-IDF Vectorizer       │
│       Unigrams + Bigrams       │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│      Logistic Regression       │
│          Model Training        │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│        Model Evaluation        │
│ Accuracy / Precision / Recall  │
│ F1-score / Confusion Matrix    │
└───────────────┬────────────────┘
                │
                ▼
┌────────────────────────────────┐
│     Custom Review Prediction   │
│       Positive / Negative      │
└────────────────────────────────┘
```

---

# 9. 🧩 Data Model / Feature Design

This is a text-classification project rather than a relational database project. The original dataset contains one text input column and one target column.

During feature engineering, additional analytical fields are created.

| **Feature** | **Description** |
|---|---|
| `word_count` | Number of words in a review |
| `char_count` | Number of characters in a review |
| `sentence_count` | Approximate number of sentences |
| `average_word_length` | Average characters per word |
| `average_sentence_length` | Average words per sentence |
| `html_tag_count` | Number of HTML tags |
| `special_char_count` | Number of special characters |
| `exclamation_count` | Number of exclamation marks |
| `question_count` | Number of question marks |
| `period_count` | Number of periods |
| `comma_count` | Number of commas |
| `ellipsis_count` | Number of ellipses |
| `uppercase_count` | Number of uppercase letters |
| `lowercase_count` | Number of lowercase letters |
| `number_count` | Number of numeric characters |
| `url_count` | Number of detected URLs |
| `unique_word_ratio` | Ratio of unique words to total words |
| `cleaned_review` | Preprocessed review text |

These engineered features support exploratory analysis. The model in this workflow uses the preprocessed review text transformed through TF-IDF.

---

# 10. 🗂️ Project Structure

Recommended GitHub repository structure:

```text
IMDb-Sentiment-Analysis/
│
├── README.md
├── IMDB Dataset.csv
├── imdb_sentiment_analysis.py
├── requirements.txt
│
├── notebooks/
│   └── imdb_sentiment_analysis.ipynb
│
├── screenshots/
│   ├── dashboard_overview.webp
│   ├── sentiment_distribution.webp
│   ├── word_count_distribution.webp
│   ├── char_count_distribution.webp
│   ├── top_words.webp
│   ├── confusion_matrix.webp
│   └── model_performance.webp
│
├── models/
│   ├── imdb_sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
└── .gitignore
```

*The folders and output filenames are a recommended organization. Include only files that are actually generated by your implementation.*

---

# 11. 🧹 Data Cleaning and Preparation

The dataset is inspected before analysis and modeling.

### Data validation

- Check dataset dimensions.
- Inspect the first few records.
- Review column names and data types.
- Check missing values.
- Identify duplicate records.
- Validate sentiment labels.
- Remove records with missing review or sentiment values.
- Remove duplicate rows where appropriate.
- Standardize sentiment labels to lowercase.
- Retain only valid `positive` and `negative` target labels.

### Duplicate handling

The uploaded raw dataset contains 418 duplicate rows. The cleaning workflow removes duplicates before continuing with analysis. Therefore, the post-cleaning record count should be reported using the actual execution output rather than assuming it remains 50,000.

---

# 12. 🏷️ Target Classification

The target column is `sentiment`.

It contains two categories:

| **Original Label** | **Encoded Value** | **Meaning** |
|---|---:|---|
| `negative` | 0 | Negative movie review |
| `positive` | 1 | Positive movie review |

The labels are converted into numeric values because the Logistic Regression model requires a numerical target.

### Raw Class Distribution

```text
Positive Reviews  ████████████████████  25,000 (50%)
Negative Reviews  ████████████████████  25,000 (50%)
```

The raw dataset contains 25,000 positive and 25,000 negative reviews. The supplied sentiment-distribution screenshot shows **49,582 reviews** after the analysis preparation step, with **24,884 Positive (50.2%)** and **24,698 Negative (49.8%)**.

---

# 13. 🔎 Exploratory Data Analysis

EDA is performed to understand the dataset and identify patterns in the review text.

## **13.1 Dataset Overview**

- Dataset shape.
- Column names.
- Data types.
- Sample records.
- Missing-value count.
- Duplicate count.
- Sentiment label distribution.

## **13.2 Sentiment Distribution**

Analyze the number and percentage of positive and negative reviews using a pie chart or count plot.

**Business / analytical question:** Is the dataset balanced across the target classes?

## **13.3 Review Length Distribution**

Analyze:

- Word count distribution.
- Character count distribution.
- Sentence count distribution.

**Analytical question:** How does review length vary across the dataset?

## **13.4 Positive vs. Negative Comparison**

Compare the following features by sentiment:

- Word count.
- Character count.
- Sentence count.
- Average word length.
- Average sentence length.
- Special-character count.

Box plots and grouped summary statistics help identify differences between the two classes.

## **13.5 Relationship Analysis**

Use a scatter plot to examine the relationship between word count and character count, with sentiment as the grouping variable.

---

# 14. 🧮 Feature Engineering

Text-based numerical features are created from the original review column.

| **Feature** | **Calculation / Description** |
|---|---|
| Word Count | Number of tokens obtained by splitting the review |
| Character Count | Length of the review string |
| Sentence Count | Approximate count of `.`, `!` and `?` |
| Average Word Length | Character count divided by word count |
| Average Sentence Length | Word count divided by sentence count |

These features help understand how review structure and length vary between positive and negative reviews.

**Note:** Sentence counts based on punctuation are approximate. Abbreviations, repeated punctuation and formatting can affect the count.

---

# 15. 📝 Text Quality and Word Analysis

This phase examines the quality, formatting and vocabulary of the review text.

## **15.1 Text Quality Analysis**

The project examines:

- HTML tags.
- Special characters.
- Exclamation marks.
- Question marks.
- Periods.
- Commas.
- Ellipses.
- Uppercase and lowercase letters.
- Numeric characters.
- Repeated whitespace.
- Leading and trailing whitespace.
- URLs.

These checks help understand the amount and type of noise present in raw review text.

## **15.2 Word Frequency Analysis**

Word frequency is examined across:

- All reviews.
- Positive reviews.
- Negative reviews.

The `Counter` class from Python's `collections` module is used to identify frequently occurring words.

## **15.3 Stopword Analysis**

Common English stopwords are removed to focus on more informative terms.

Examples of stopwords include:

- the
- is
- and
- a
- an
- of
- to

The token `br` is also removed because it can appear as a remnant of HTML line-break tags in review text.

## **15.4 Outlier Analysis**

The project examines:

- Extremely short reviews.
- Extremely long reviews.
- Reviews containing only special characters.
- Reviews with highly repetitive words.
- Reviews with unusually high punctuation.
- Reviews containing very few meaningful words.

Outlier detection is used for inspection and understanding. Such records should not automatically be removed without evaluating their relevance.

---

# 16. ✂️ NLP Text Preprocessing

Raw text cannot be directly supplied to a traditional Logistic Regression model. It must first be converted into a consistent representation.

The project uses NLTK and regular expressions for preprocessing.

### Preprocessing workflow

```text
Original Review
      │
      ▼
Remove HTML Tags
      │
      ▼
Convert Text to Lowercase
      │
      ▼
Remove Non-Alphabetic Characters
      │
      ▼
Tokenization using split()
      │
      ▼
Remove English Stopwords
      │
      ▼
Apply Porter Stemming
      │
      ▼
Cleaned Review Text
```

### Techniques Used

| **Technique** | **Purpose** |
|---|---|
| HTML removal | Removes HTML tags from review text |
| Lowercasing | Standardizes text |
| Regular expressions | Removes unwanted characters |
| Tokenization | Splits text into individual words |
| Stopword removal | Removes common words with limited standalone information |
| Porter Stemming | Reduces words to their stems |

The resulting text is stored in the `cleaned_review` column.

---

# 17. 🔠 TF-IDF Vectorization

After text preprocessing, the review text is converted into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

TF-IDF assigns weights to words based on their frequency in a document and their distribution across the document collection.

### Configuration

| **Parameter** | **Value** |
|---|---|
| Vectorizer | `TfidfVectorizer` |
| Maximum Features | `10,000` |
| N-gram Range | `(1, 2)` |
| Unigrams | Individual words |
| Bigrams | Two-word combinations |

### TF-IDF Workflow

```text
Cleaned Review Text
        │
        ▼
   TF-IDF Vectorizer
        │
        ▼
 Numerical Feature Matrix
        │
        ├── Training Features
        │
        └── Testing Features
```

The vectorizer is fitted only on the training text and then used to transform the testing text. This avoids fitting vocabulary and inverse-document-frequency statistics on the test set.

---

# 18. 🤖 Machine Learning Model

The project uses **Logistic Regression** for binary sentiment classification.

### Why Logistic Regression?

- Suitable for binary classification.
- Works effectively with sparse TF-IDF features.
- Computationally efficient for text classification.
- Provides class probabilities.
- Offers an interpretable baseline model.

### Model Configuration

| **Parameter** | **Value** |
|---|---|
| Algorithm | Logistic Regression |
| Maximum Iterations | `1000` |
| Random State | `42` |
| Input Features | TF-IDF matrix |
| Target | Positive / Negative |
| Train-Test Ratio | 80% Training / 20% Testing |
| Stratification | Enabled |

### Training Workflow

1. Separate review text and sentiment labels.
2. Encode positive as `1` and negative as `0`.
3. Split the dataset into training and testing sets.
4. Use stratification to preserve class proportions.
5. Fit TF-IDF on the training text.
6. Transform the training and testing text.
7. Train the Logistic Regression model.
8. Generate predictions for the testing set.

---

# 19. 📈 Model Evaluation

The trained model is evaluated on the held-out test dataset.

### Evaluation Metrics

| **Metric** | **Meaning** |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted positive reviews that are actually positive |
| Recall | Proportion of actual positive reviews correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Confusion Matrix | Counts of correct and incorrect predictions by class |

### Confusion Matrix

The confusion matrix compares actual sentiment labels with predicted sentiment labels.

| **Actual / Predicted** | **Negative** | **Positive** |
|---|---|---|
| Negative | True Negative (TN) | False Positive (FP) |
| Positive | False Negative (FN) | True Positive (TP) |


### Confusion Matrix Counts (Supplied Output)

| **Actual / Predicted** | **Negative** | **Positive** |
|---|---:|---:|
| Negative | 4,338 | 602 |
| Positive | 470 | 4,507 |

### Model Performance Results

**Run the model and replace the placeholders below with the actual values printed by your execution. Do not use estimated or illustrative metrics.**

| **Evaluation Metric** | **Actual Result** |
|---|---:|
| Accuracy | **89.2%** |
| Precision | **88.2%** |
| Recall | **90.6%** |
| F1-score | **89.4%** |

---

# 20. 💬 Custom Review Prediction

The project includes a custom prediction workflow that allows a user to enter a new movie review.

The input review passes through the same text-cleaning function and TF-IDF vectorizer used during model training.

The trained Logistic Regression model then predicts the sentiment.

### Prediction Workflow

```text
User Enters a Movie Review
           │
           ▼
    Text Preprocessing
           │
           ▼
    TF-IDF Transformation
           │
           ▼
    Trained ML Model
           │
           ▼
     Sentiment Output
           │
       ┌───┴───┐
       ▼       ▼
   Positive  Negative
```

### Example

```text
Input:
"The movie was fantastic. The acting and storyline were excellent."

Output:
Predicted Sentiment: Positive
Prediction Confidence: Generated by the trained model
```

*The example illustrates the expected interaction. The actual prediction and confidence depend on the trained model.*

---

# 21. ⚙️ Functional Requirements

- The application must load the IMDb CSV dataset.
- It must inspect and validate the dataset.
- It must identify missing and duplicate records.
- It must calculate sentiment distribution.
- It must generate text-based analytical features.
- It must perform text-quality and word-frequency analysis.
- It must preprocess movie reviews.
- It must transform review text using TF-IDF.
- It must train a Logistic Regression model.
- It must generate predictions on test data.
- It must calculate classification metrics.
- It must display a confusion matrix.
- It must support custom review prediction.
- It should save the trained model and vectorizer for reuse.

---

# 22. 🛡️ Non-Functional Requirements

- **Reproducibility:** Use fixed random states where applicable.
- **Maintainability:** Keep the code organized into logical sections and reusable functions.
- **Performance:** Use sparse TF-IDF matrices for efficient text representation.
- **Reliability:** Validate input data and handle empty user reviews.
- **Usability:** Display clear predictions and evaluation results.
- **Portability:** Keep the dataset path configurable so the project can run on another computer.
- **Documentation:** Provide installation steps, project structure and methodology.
- **Privacy:** Do not commit private information or credentials to the repository.

---

# 23. 🧪 Testing Strategy

| **Test Area** | **Test Case** | **Expected Result** |
|---|---|---|
| Dataset Loading | Load the CSV file | Dataset loads successfully |
| Dataset Validation | Check required columns | `review` and `sentiment` are present |
| Missing Values | Inspect null values | Missing values are reported |
| Duplicate Check | Identify duplicate rows | Duplicate count is reported |
| Target Validation | Inspect sentiment labels | Only valid target classes are retained |
| Feature Engineering | Calculate review statistics | New text features are generated |
| Text Cleaning | Process raw review text | Cleaned text is returned |
| TF-IDF | Fit on training data | Numerical sparse matrix is generated |
| Model Training | Fit Logistic Regression | Model trains successfully |
| Model Prediction | Predict test data | Predicted labels are generated |
| Evaluation | Calculate metrics | Accuracy, precision, recall and F1-score are displayed |
| Custom Prediction | Enter a new review | Positive or negative sentiment is returned |
| Model Export | Save model artifacts | Model and vectorizer files are created |

---

# 24. ⚠️ Limitations and Future Enhancements

## **24.1 Limitations**

- The model performs binary sentiment classification only.
- Sarcasm and irony may be difficult to identify.
- Context-dependent expressions can be misclassified.
- Porter stemming may remove meaningful word-form distinctions.
- Stopword removal can sometimes remove words that are useful for sentiment interpretation, depending on the preprocessing list.
- TF-IDF does not fully capture semantic relationships or long-range context.
- Logistic Regression is a baseline model and may not capture every linguistic pattern.
- Dataset labels may not represent every possible interpretation of a review.
- The model is evaluated on a held-out portion of the same dataset, so performance on reviews from other platforms may differ.

## **24.2 Future Enhancements**

- Compare multiple machine learning algorithms.
- Tune model hyperparameters.
- Apply cross-validation.
- Experiment with lemmatization.
- Evaluate the effect of different stopword lists.
- Add word-cloud visualizations.
- Build a Streamlit-based sentiment prediction interface.
- Create a dashboard for review and sentiment insights.
- Explore deep learning models such as LSTM.
- Experiment with transformer models such as BERT.
- Deploy the model for real-time review classification.
- Test the model on reviews from additional sources.

---

# 25. ✅ Conclusion

The **IMDb Movie Review Sentiment Analysis** project demonstrates an end-to-end workflow for analyzing unstructured text and building a machine learning classification model.

The project starts with dataset inspection and exploratory data analysis, followed by text feature engineering, text-quality analysis, word-frequency exploration and outlier inspection.

Natural Language Processing techniques are then applied to clean and prepare the review text. TF-IDF converts the processed reviews into numerical features, which are used to train a Logistic Regression model.

Finally, the model is evaluated using accuracy, precision, recall, F1-score and a confusion matrix. A custom prediction workflow allows users to test new movie reviews.

Overall, this project demonstrates practical skills in **Python, data cleaning, exploratory data analysis, feature engineering, NLP, TF-IDF, machine learning and model evaluation**.

---

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/IMDb-Sentiment-Analysis.git
cd IMDb-Sentiment-Analysis
```

### 2. Install Dependencies

Create a `requirements.txt` file with:

```text
pandas
numpy
matplotlib
seaborn
nltk
scikit-learn
joblib
```

Install the libraries:

```bash
pip install -r requirements.txt
```

### 3. Add the Dataset

Place `IMDB Dataset.csv` in the project root directory, or update the dataset path in the Python script.

### 4. Run the Python Script

```bash
python imdb_sentiment_analysis.py
```

Alternatively, open the notebook in Jupyter Notebook or Google Colab and execute the cells in order.

### 5. Review the Results

Review the generated EDA visualizations, classification report, confusion matrix and custom sentiment predictions.

---

## 📚 Key Definitions

| **Term** | **Definition** |
|---|---|
| EDA | Exploratory Data Analysis — understanding data through summaries and visualizations |
| NLP | Natural Language Processing — techniques for working with human language |
| Tokenization | Splitting text into smaller units such as words |
| Stopwords | Common words often removed during text processing |
| Stemming | Reducing words to their root or stem form |
| TF-IDF | A method that weights words based on their importance in documents |
| Unigram | A single word considered as a feature |
| Bigram | A two-word sequence considered as a feature |
| Logistic Regression | A supervised learning algorithm used for classification |
| Accuracy | The proportion of all predictions that are correct |
| Precision | The proportion of positive predictions that are correct |
| Recall | The proportion of actual positive cases correctly identified |
| F1-score | The harmonic mean of precision and recall |
| Confusion Matrix | A table comparing actual and predicted classes |

---

## 👤 Author

**Kshitij Shankar**

Aspiring Data Analyst | Python | SQL | Power BI | Excel | Machine Learning

- **GitHub:** [Add your GitHub profile](https://github.com/kshitijshankar)
- **LinkedIn:** [Add your LinkedIn profile]https://www.linkedin.com/in/kshitij-shankar-98a224203/)

---

⭐ If you find this project useful, feel free to star the repository!
