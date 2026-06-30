# Comparative Analysis of Machine Learning Models for Fake News Detection

A machine learning project comparing three different classifiers — **Logistic Regression**, **Naïve Bayes**, and **Random Forest** — for detecting fake news articles, with a focus on understanding *why* certain models outperform others on text classification tasks.

## Results Summary

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Random Forest** | **99.80%** | 0.998 | 0.998 | 0.998 |
| Logistic Regression | 99.35% | 0.994 | 0.994 | 0.994 |
| Naïve Bayes | 95.39% | 0.954 | 0.954 | 0.954 |

Trained and evaluated on the full **Kaggle Fake and Real News Dataset** (44,898 articles — 23,481 fake, 21,417 real).

## Key Highlights

- Built an end-to-end NLP pipeline: text cleaning, stopword removal, and TF-IDF vectorization with bigram features
- Compared three fundamentally different ML algorithms (linear, probabilistic, ensemble) on the same task
- Achieved 99.8% accuracy with Random Forest, correctly classifying 8,962 out of 8,987 test articles
- Performed feature importance analysis to identify which words most strongly signal fake vs. real news
- Visualized results with confusion matrices, performance heatmaps, and comparative bar charts

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3 | Core language |
| Pandas / NumPy | Data manipulation |
| Scikit-learn | TF-IDF, models, evaluation metrics |
| Matplotlib / Seaborn | Visualizations |
| Jupyter Notebook | Development environment |

## Project Structure

```
fake-news-detection-comparative-analysis/
├── fake_news_comparative_analysis.ipynb   ← Main notebook (all code + analysis)
├── eda_overview.png                       ← Class balance & word count distributions
├── top_words.png                          ← Most frequent words, real vs fake
├── confusion_matrices.png                 ← Confusion matrix for all 3 models
├── model_comparison.png                   ← Side-by-side metric comparison
├── feature_importance.png                 ← Top words driving each model's predictions
└── README.md
```

## How to Run

```bash
git clone https://github.com/sanviq/fake-news-detection-comparative-analysis
cd fake-news-detection-comparative-analysis
pip install pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook fake_news_comparative_analysis.ipynb
```

Download `Fake.csv` and `True.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) and place them in the project folder before running.

## How It Works

```
Raw Article (title + text)
        ↓
Text Cleaning (lowercase, remove URLs/punctuation/stopwords)
        ↓
TF-IDF Vectorization (5,000 features, unigrams + bigrams)
        ↓
Train/Test Split (80/20, stratified)
        ↓
Train 3 Models in Parallel
        ↓
Evaluate: Accuracy, Precision, Recall, F1, Confusion Matrix
```

## Why Models Performed Differently

**Random Forest (99.80%)** — won by capturing non-linear word interactions across 100 decision trees. Slower to train but most robust to unusual phrasing.

**Logistic Regression (99.35%)** — extremely close second. Assigns a single weight per word; works well because fake/real news classification is largely a linear problem in TF-IDF space. Far faster to train and fully interpretable — every prediction can be traced back to specific word weights.

**Naïve Bayes (95.39%)** — fastest to train but lowest accuracy here. Its independence assumption between words is a stronger simplification than the patterns in this dataset actually allow, so it underperforms relative to the other two.

### Notable finding
Feature importance analysis revealed that all three models heavily relied on stylistic and source-attribution words (like "reuters", "washington", specific weekdays) rather than purely topical content — suggesting the dataset's real articles are dominated by wire-service writing conventions, which is a useful caveat for anyone building on this further (see Future Improvements).

## Future Improvements

- **PassiveAggressiveClassifier** or **LinearSVC** — strong classical alternatives built for streaming text classification
- **Word2Vec / GloVe embeddings** — capture semantic meaning rather than just word frequency
- **LSTM / CNN** — model word order and local context, which TF-IDF discards
- **Fine-tuned BERT** — state-of-the-art approach; reads words in context rather than as independent tokens
- **Bias check** — test on a dataset from different sources to confirm the model isn't just learning "Reuters = real" rather than genuine fake-news linguistic patterns

## Dataset

[Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) by Clément Bisaillon on Kaggle — 44,898 news articles labeled real or fake, sourced from the ISOT Fake News Detection dataset.
