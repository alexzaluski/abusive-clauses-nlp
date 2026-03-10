# Abusive Clauses Classification

## Overview

NLP project focused on classifying Polish legal clauses in consumer contracts as abusive or non-abusive. Covers full pipeline: text preprocessing, TF-IDF vectorization, handling class imbalance, model training and evaluation.

## Pipeline

1. Data loading (train/val/test splits)
2. EDA — class distribution, text length analysis
3. Text preprocessing — digit token removal, punctuation removal, lowercasing
4. Label mapping — binary: `1=abusive`, `0=safe`
5. TF-IDF vectorization
6. Model training — Logistic Regression & Naive Bayes
7. Evaluation & comparison

## Results

| Model                                           | Precision | Recall | F1        |
| ----------------------------------------------- | --------- | ------ | --------- |
| Logistic Regression (`class_weight="balanced"`) | 0.677     | 0.762  | **0.717** |
| Naive Bayes                                     | 0.653     | 0.706  | 0.679     |

Logistic Regression with `class_weight="balanced"` outperforms Naive Bayes — higher recall is particularly important in the legal domain where missing an abusive clause (FN) is more costly than a false alarm (FP).

## Project Structure

```
abusive-clauses-nlp/
├── notebook.ipynb      # full analysis and modeling
├── requirements.txt
└── README.md
```

## Technologies

Python, scikit-learn, NumPy, Jupyter Notebook

## Data

Dataset: [`laugustyniak/abusive-clauses-pl`](https://huggingface.co/datasets/laugustyniak/abusive-clauses-pl) on HuggingFace — Polish legal clauses labeled by [UOKiK](https://www.uokik.gov.pl/).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
