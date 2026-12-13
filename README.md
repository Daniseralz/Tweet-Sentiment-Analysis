# Sentiment Analysis of Cristiano Ronaldo vs Lionel Messi Tweets

**Final project for *Machine Learning 1*** — Máster en Economics with Data Science, Universidad de Alicante (2025-26).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Daniseralz/Tweet-Sentiment-Analysis/blob/main/ML1_Final_Project.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue)
![License: MIT (code)](https://img.shields.io/badge/license-MIT%20(code)-green)

This project presents a complete Natural Language Processing (NLP) pipeline for sentiment analysis on social media data. The study focuses on tweets related to two of the most influential football players: Cristiano Ronaldo and Lionel Messi.

The objective is to explore how fans express opinions online and to evaluate the performance of classical machine learning models for sentiment classification.

---

## Dataset

Tweets downloaded from Kaggle with `kagglehub`: [Twitter Sentiment Analysis and Word Embeddings](https://www.kaggle.com/datasets/ibrahimserouis99/twitter-sentiment-analysis-and-word-embeddings) (`ibrahimserouis99/twitter-sentiment-analysis-and-word-embeddings`). The analysis uses a random sample of 100,000 English tweets (80/20 stratified train-test split).

---

## Project Structure

```
.
├── ML1_Final_Project.ipynb          # Full implementation (data processing, modeling, analysis)
├── ML1_Report_Final_Project.pdf     # Final report (paper format)
└── README.md                        # Project overview
```

---

## Methodology

The project follows a complete machine learning workflow:

### 1. Data Preprocessing

* Text cleaning (URLs, mentions, special characters)
* Tokenization and lemmatization
* Stopword removal

### 2. Sentiment Labeling

* Sentiment scores generated using VADER (lexicon-based approach)

### 3. Feature Engineering

* TF-IDF vectorization to transform text into numerical features

### 4. Model Training

Four classifiers were trained and compared:

* Support Vector Machine (SVM)
* Multinomial Naive Bayes
* Logistic Regression
* Random Forest

### 5. Evaluation

* Train-test split
* Cross-validation
* Metrics: Accuracy, Precision, Recall, F1-score
* Confusion matrix analysis

---

## Key Results

![Cross-validation and test accuracy of the four models](figures/model_comparison.png)

| Model | 5-fold CV accuracy | Test accuracy | Test macro F1 |
|---|---|---|---|
| **SVM (LinearSVC)** | **0.796** | **0.805** | **0.791** |
| Logistic Regression | 0.787 | 0.796 | 0.785 |
| Random Forest | 0.762 | 0.769 | 0.739 |
| Multinomial Naive Bayes | 0.699 | 0.706 | 0.678 |


* **Best model:** Support Vector Machine (SVM)
* **Test accuracy:** 80.46%
* F1-scores of 0.83 for neutral and positive tweets, and 0.71 for negative ones

### Insights:

* Social media sentiment towards both players is mostly positive (positive is the most common class, about 46%)
* Vocabulary and topics are highly similar across fanbases
* Differences in sentiment exist, but are relatively small

---

## Limitations

* Sentiment labels were generated using VADER, meaning models learn to approximate its behavior rather than human-annotated sentiment
* TF-IDF does not capture semantic relationships between words
* Analysis was conducted on a 100k sample for computational efficiency

---

## Future Work

* Use deep learning models (LSTM, Transformer-based models such as BERT or RoBERTa)
* Incorporate word embeddings (Word2Vec, GloVe, FastText)
* Fine-tune pretrained language models for social media data
* Include user metadata and engagement features
* Apply data augmentation or semi-supervised learning

---

## Technologies Used

* Python
* SpaCy
* Pandas & NumPy
* Scikit-learn
* NLTK
* Matplotlib & Seaborn

---

## How to Run

1. Clone the repository and install the dependencies:

```bash
git clone https://github.com/Daniseralz/Tweet-Sentiment-Analysis.git
cd Tweet-Sentiment-Analysis
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

2. Open the notebook (or use the *Open in Colab* button above):

```bash
jupyter notebook ML1_Final_Project.ipynb
```

3. Run all cells. The notebook downloads the dataset with `kagglehub` (Kaggle may ask for your API credentials) and the VADER lexicon with `nltk.download('vader_lexicon')`.

---

## Report

The full analysis and discussion can be found in:

`ML1_Report_Final_Project.pdf`

---

## Author

Daniel Serrano Alzamora

---

## License

The code (notebook) is released under the [MIT License](LICENSE). The PDF report remains the intellectual property of the author.
