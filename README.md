# NLP Sentiment Analysis

A group project comparing traditional and transformer-based models for binary sentiment classification (Positive / Negative) on text reviews.

## Models

| Model | Framework | Feature Extraction |
|---|---|---|
| SVM | scikit-learn | BOW + TF-IDF |
| XLNet | PyTorch (HuggingFace) | Fine-tuned transformer |
| DistilBERT | PyTorch (HuggingFace) | Fine-tuned transformer |
| RoBERTa | TensorFlow / Keras | Fine-tuned transformer |

## Pipeline

1. **Data Loading** — reads from `dataset.csv`
2. **Preprocessing** — lowercasing, contraction expansion, number removal, stopword filtering, lemmatization
3. **EDA** — word clouds, sentiment distribution, review length analysis
4. **Modeling** — train/val/test split, model training with hyperparameter tuning (GridSearchCV for SVM)
5. **Evaluation** — Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC Curve, Precision-Recall Curve

## Requirements

```bash
pip install transformers torch tensorflow scikit-learn pandas numpy matplotlib seaborn wordcloud contractions nltk
```

## Usage

1. Place `dataset.csv` in the working directory (columns: `Review`, `Sentiment`)
2. Open `Group_Project_NLP.ipynb` in Jupyter Notebook or Google Colab
3. Run cells sequentially

A GPU is recommended for the transformer models (XLNet, DistilBERT, RoBERTa).
