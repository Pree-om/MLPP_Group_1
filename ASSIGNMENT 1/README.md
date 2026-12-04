# C301 · Diabetes Prediction with a Multilayer Perceptron

CSE 4192 — Machine Learning Projects with Python · **Lab Assignment 01**

> *"Doctors can move aside — the engineers will take it from here."*

**Group C301**

| Sl. No. | Member | Regd. No. |
|---|---|---|
| 45 | Madhusikta Tanaya Singh | 2341019496 |
| 10 | Pree Om Priyadarshi Kamila | 2341011004 |
| 23 | P Om Prakash | 2341015006 |
| 41 | Aditya Hrudaya Samal | 2341019295 |

---

## Contents

```
Diabetes_MLP_Lab1_C301.ipynb   end-to-end ML notebook (EDA → MLP → CV → tuning → save)
app/streamlit_app.py           deployment app (Predict / Learn / Architecture / Evaluation / Memes)
app/core.py                    TF-free prediction logic (NumPy MLP + JSON preprocessing)
app/assets/                    generated meme images
artifacts/                     model + plots + metrics the app loads (produced by the notebook)
data/diabetes_prediction_dataset.csv   dataset (auto-downloaded by the notebook if missing)
requirements.txt               runtime deps for the app (small)
requirements-dev.txt           extra deps to run the notebook (TensorFlow, KerasTuner, Jupyter)
runtime.txt                    Python version pin for Streamlit Cloud
_build/                        notebook / meme generators + smoke_test.py + app_test.py
```

## 1. Dataset

**Diabetes Prediction Dataset** (Mohammed Mustafa, Kaggle `iammustafatz/diabetes-prediction-dataset`)
— 100,000 medical & demographic records. Features: gender, age, hypertension, heart disease,
smoking history, BMI, **HbA1c level**, **blood glucose level**; target `diabetes` (0/1, ~8.5% positive).

The Pima Indians dataset is only *recommended* by the assignment; we use this larger set so a deep
MLP is genuinely justified and the accuracy figure is meaningful. We are honest in the report that
HbA1c and blood glucose are themselves near-diagnostic, so this is an easy labelling task.

## 2. Run the notebook

**Colab:** upload the `.ipynb`, uncomment the `!pip install` line in cell 1, `Runtime → Run all`
(~15 min). It downloads the data itself and writes `artifacts/`. Download that folder afterwards.

**Local:**
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace Diabetes_MLP_Lab1_C301.ipynb
```

## 3. Run the app locally

```bash
pip install -r requirements.txt          # tiny: streamlit + numpy + pandas + matplotlib
streamlit run app/streamlit_app.py
```
The app is **TensorFlow-free** — the trained MLP ships as `artifacts/mlp_numpy.npz` +
`artifacts/mlp_arch.json` and runs as a ~20-line NumPy forward pass (`app/core.py`), and the
preprocessing is replayed from `artifacts/pipeline.json`. Regenerate memes:
`python _build/generate_memes.py`

## 3b. Deploy to Streamlit Community Cloud (free)

The repo is already deploy-ready (`requirements.txt`, `runtime.txt`, `artifacts/` committed).

1. Push this folder to a GitHub repo (done — see below).
2. Go to **https://share.streamlit.io** → sign in with GitHub → **New app**.
3. Repository: `Madhusikta-tv/LAB-ASSIGNMENT-1` · Branch: `main` · Main file: `app/streamlit_app.py`.
4. **Deploy**. First build takes ~2 min; you get a public `https://<name>.streamlit.app` URL.

(HuggingFace Spaces works too: create a *Streamlit* Space, push the same files.)

## 4. What the model is & results

A compact Keras MLP (`Dense → BatchNorm → ReLU → Dropout` ×2 → `Dense(1, sigmoid)`), selected over
six baselines (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Hist Gradient Boosting)
and tuned with KerasTuner.

**Test-set results** (~96k rows after de-duplication, 15% held out):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.88 | 0.42 | 0.90 | 0.57 | 0.97 |
| Random Forest | 0.93 | 0.55 | 0.86 | 0.67 | 0.98 |
| Hist Gradient Boosting | 0.97 | 0.99 | 0.69 | 0.82 | 0.98 |
| **MLP (final, thr 0.50)** | **0.970** | 0.97 | 0.68 | 0.80 | 0.974 |
| MLP (final, F1-tuned thr ≈ 0.40) | 0.969 | 0.92 | 0.70 | 0.80 | 0.974 |

**Overfitting check (5-fold stratified CV):** MLP mean **train accuracy 0.9703** vs **validation
0.9703** — a train–validation gap of **0.0000**, per-fold std ≈ 0.001. Learning curves overlap
exactly. No overfitting. (Random Forest gap 0.011, Hist Gradient Boosting 0.001.)

## 5. Disclaimer

Coursework only. **Not a medical device. Not for screening or diagnosis.** Every positive
prediction needs a real clinical test.
