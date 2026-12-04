# C301 · IMDb Sentiment Classification with RNNs

CSE 4192 — Machine Learning Projects with Python · **Lab Assignment 05**

**Group C301**

| Member | Regd. No. |
|---|---|
| Madhusikta Tanaya Singh | 2341019496 |
| Pree Om Priyadarshi Kamila | 2341011004 |
| P Om Prakash | 2341015006 |
| Aditya Hrudaya Samal | 2341019295 |

---

Binary sentiment classification of IMDb movie reviews with four recurrent architectures —
**Simple RNN, LSTM, Bi-LSTM, GRU** — trained under identical settings and compared on the
25,000-review test set.

## Contents

```
Lab05_IMDb_Sentiment_RNN_C301.ipynb   EDA → padding/split → 4 model builders → training → evaluation
                                      (accuracy, precision, recall, F1, specificity, MCC, Cohen's κ,
                                      ROC-AUC, PR-AUC, log loss, Brier) → calibration → error analysis
                                      → best model by F1 saved → Gradio demo
app.py                                standalone Gradio app using the saved best model
requirements.txt
```

## Setup

| Setting | Value |
|---|---|
| Vocabulary | top 10,000 words (`keras.datasets.imdb`) |
| Sequence length | 100 tokens, post-padding / post-truncation |
| Split | 80/20 stratified train/validation from the 25k training set; 25k test held out |
| Model | Embedding(10000, 128) → recurrent layer (64 units) → Dense(1, sigmoid) |
| Training | Adam, binary cross-entropy, batch 64, 10 epochs, seed 42 |

## Run

**Colab:** open the notebook, select a GPU runtime, `Runtime → Run all`.
The last cells save `best_imdb_sentiment_model.keras` and launch the Gradio demo.

**App locally** (after copying the saved model next to `app.py`):
```bash
pip install -r requirements.txt
python app.py
```

Results, figures and discussion are in the lab report.
