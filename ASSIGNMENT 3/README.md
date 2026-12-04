# C301 · Cats vs Dogs — CNN Transfer Learning

CSE 4192 — Machine Learning Projects with Python · **Lab Assignment 03**

**Group C301**

| Member | Regd. No. |
|---|---|
| Madhusikta Tanaya Singh | 2341019496 |
| Pree Om Priyadarshi Kamila | 2341011004 |
| P Om Prakash | 2341015006 |
| Aditya Hrudaya Samal | 2341019295 |

---

Binary image classification (cat vs dog) using five ImageNet-pretrained backbones —
**VGG16, ResNet50, MobileNetV2, EfficientNetB0, Xception** — trained under one controlled setup
and compared on accuracy, F1, ROC-AUC, parameter count and training time.

## Contents

```
download_data.py   fetches the Kaggle dataset into cats_and_dogs/ and removes corrupt images
train.py           full pipeline: loading, augmentation, 5-backbone builder, two-stage training,
                   evaluation, model saving; also writes app.py
app.py             Streamlit deployment app (loads model_EfficientNetB0.keras)
requirements.txt
```

## Method

| Setting | Value |
|---|---|
| Input | 128 × 128 × 3, per-backbone `preprocess_input` inside the model |
| Split | 80/20 train/validation from `train/`; `test/` held out |
| Augmentation | horizontal flip, rotation 0.12, zoom 0.15, translation 0.1 |
| Head | GAP → Dropout 0.3 → Dense 128 ReLU → Dropout 0.3 → Dense 1 sigmoid |
| Stage 1 | frozen backbone, Adam 1e-3, 10 epochs |
| Stage 2 | last 30 backbone layers unfrozen, Adam 1e-5, 10 epochs |
| Early stopping | `val_loss`, patience 4, best weights restored |

## Run

```bash
pip install -r requirements.txt
python download_data.py      # needs Kaggle credentials for kagglehub
python train.py              # trains all 5 backbones, saves model_<name>.keras, writes app.py
streamlit run app.py
```

A GPU (e.g. Colab T4) is recommended for `train.py`.

Results, figures and discussion are in the lab report.
