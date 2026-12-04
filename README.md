<div align="center">

# MLPP_Group_1

### **CSE 4192 — Machine Learning Projects with Python**
*Machine Learning Practice & Projects Repository · **Group 1 (C301)***

![Course](https://img.shields.io/badge/Course-CSE%204192-0f172a?style=for-the-badge)
![Group](https://img.shields.io/badge/Group-C301%20%7C%20Group%201-2563eb?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-ff6f00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Deployments](https://img.shields.io/badge/UI-Streamlit%20%7C%20Gradio%20%7C%20Tkinter-10b981?style=for-the-badge)

</div>

---

## 👥 Team Details

<div align="center">

| Sl. No. | Team Member | Registration No. |
| :---: | :--- | :---: |
| **09** | **Pree Om Priyadarshi Kamila** | `2341011004` |
| **22** | **P Om Prakash** | `2341015006` |
| **40** | **Aditya Hrudaya Samal** | `2341019295` |
| **44** | **Madhusikta Tanaya Singh** | `2341019496` |

</div>

---

## 🗺️ Repository Overview

| Assignment | Domain & Problem | Core Models / Architectures | Key Outcome | Deployment |
| :---: | :--- | :--- | :--- | :--- |
| **01** | Tabular Clinical Classification (`Diabetes`) | Tuned Keras MLP + 6 Baselines | `97.0%` Test Acc · `0.974` ROC-AUC | Streamlit (NumPy Engine) |
| **02** | Out-of-Core Regression (`NYC Taxi Fare`) | Deep Feedforward Neural Network | `~55.4M` Rows Parquet Pipeline | Streamlit (`app/`) |
| **03** | Transfer Learning (`Cat vs. Dog`) | VGG16, ResNet50, MobileNetV2, EfficientNetB0, Xception | Two-Stage Fine-Tuning Benchmark | Streamlit (`app.py`) |
| **04** | Image Reconstruction (`MNIST Denoising`) | Undercomplete, Sparse, Denoising, Conv, Contractive AE | `20.18 dB` PSNR · `0.8677` SSIM | Interactive Web Studio |
| **05** | NLP Sequence Modeling (`IMDb Sentiment`) | Simple RNN, LSTM, Bi-LSTM, GRU | 11-Metric + Calibration Benchmark | Gradio (`app.py`) |
| **06** | Metric Learning (`Face Recognition`) | Siamese CNN (`18.7M` params) + Contrastive Loss | `91.75%` Pair Accuracy ($T \approx 0.8896$) | Streamlit + Tkinter GUI |

---

## 📂 Assignments

### 🩺 Assignment 01 · Diabetes Prediction with a Multilayer Perceptron
> *End-to-end tabular deep learning pipeline with a zero-TensorFlow NumPy inference runtime.*

- **Dataset:** Diabetes Prediction Dataset (Kaggle `iammustafatz/diabetes-prediction-dataset`, `100,000` medical & demographic records; `~8.5%` positive class)
- **Model Architecture:** Compact Keras MLP (`Dense → BatchNorm → ReLU → Dropout` ×2 → `Dense(1, sigmoid)`), tuned via **KerasTuner** and benchmarked against 6 classical/ensemble baselines (`Logistic Regression`, `KNN`, `SVM`, `Decision Tree`, `Random Forest`, `Hist Gradient Boosting`)
- **Performance:**
  - **Test Metrics (`thr = 0.50`):** `97.0%` Accuracy · `0.97` Precision · `0.68` Recall · `0.80` F1 · `0.974` ROC-AUC *(F1-tuned threshold `≈ 0.40` yields `96.9%` Accuracy, `0.92` Precision, `0.70` Recall)*
  - **Generalization (5-Fold Stratified CV):** Mean train accuracy `0.9703` vs. validation `0.9703` (`0.0000` train–val gap)
- **Deployment:** TensorFlow-free Streamlit Web Application (`app/streamlit_app.py`) executing a ~20-line pure NumPy forward pass (`app/core.py` + `artifacts/mlp_numpy.npz`) with JSON-serialized preprocessing (`artifacts/pipeline.json`), featuring interactive prediction, architecture breakdown, evaluation metrics, and meme gallery
- **Files:** `Diabetes_MLP_Lab1_C301.ipynb` · `app/streamlit_app.py` · `app/core.py`
- **Disclaimer:** *Coursework only. Not a medical device; not intended for clinical screening or diagnosis.*

---

### 🚕 Assignment 02 · NYC Taxi Fare Prediction (Deep Feedforward Neural Network)
> *Memory-bounded out-of-core ETL and streaming deep regression across 55.4 million taxi trips.*

- **Dataset:** Kaggle NYC Taxi Fare Prediction (`~55.4M` raw rows / `5.7 GB`) processed via single-pass streaming into compact `float32` Parquet shards
- **Pipeline & Architecture:** Out-of-core ETL pipeline using **Welford's algorithm** (training split only) for online scaler statistics, geospatial feature engineering (NYC bounds, airport coordinates), and a Deep Feedforward Neural Network trained via `tf.data` shard streaming
- **Project Status:**
  - ✅ Full-dataset training & hyperparameter tuning notebook completed (`notebooks/01_nyc_taxi_fare_model.ipynb`)
  - ✅ Artifacts exported (`models/nyc_taxi_dnn.keras` + `models/deployment_config.json`)
  - 🔜 Streamlit inference web application (`app/`) next in pipeline
- **Files:** `notebooks/01_nyc_taxi_fare_model.ipynb` · `models/` · `app/` · `report/`

---

### 🐾 Assignment 03 · Cat vs. Dog Binary Image Classification with Pretrained Backbones
> *Controlled five-backbone transfer learning benchmark with two-stage fine-tuning.*

- **Task & Dataset:** Binary image classification (`cat` vs. `dog`) on the Kaggle dataset (`cats_and_dogs/`, with corrupt image filtering and `128 × 128 × 3` input resolution; `80/20` train/validation split from `train/` and held-out `test/`)
- **Backbones Compared:** `VGG16` · `ResNet50` · `MobileNetV2` · `EfficientNetB0` · `Xception`
  - Per-backbone `preprocess_input` embedded inside the model
  - Data augmentation: horizontal flip, rotation `0.12`, zoom `0.15`, translation `0.1`
  - Unified head: `GAP → Dropout(0.3) → Dense(128, ReLU) → Dropout(0.3) → Dense(1, sigmoid)`
- **Training Protocol** *(EarlyStopping on `val_loss`, `patience=4`, best weights restored)*:
  - **Stage 1:** Frozen backbone · Adam (`1e-3`) · up to `10` epochs
  - **Stage 2:** Last `30` backbone layers unfrozen · Adam (`1e-5`) · up to `10` epochs
- **Evaluation & Deployment:** Benchmarked across accuracy, F1, ROC-AUC, parameter count, and training time; deploys `model_EfficientNetB0.keras` via Streamlit (`app.py`, generated during training)
- **Files:** `download_data.py` · `train.py` · `app.py` · `requirements.txt`

---

### 🎨 Assignment 04 · Image Denoising Using Autoencoders
> *Five-architecture autoencoder study paired with a real-time interactive denoising studio.*

- **Dataset:** MNIST Handwritten Digits (`28 × 28` Grayscale)
- **Models Implemented:** `Undercomplete AE` · `Sparse AE` · `Denoising AE` · `Convolutional AE` · `Contractive AE`
- **Best Model:** **Denoising Autoencoder** — `PSNR: 20.18 dB` · `SSIM: 0.8677`
- **Deployment:** Interactive Web Application featuring:
  - Luxury **Maroon & White** glassmorphic aesthetic
  - **Live Denoising Studio:** Canvas drawing, image upload, and authentic test gallery
  - **Gaussian Noise Generator:** Tunable noise injection ($\sigma \in [0.0, 0.6]$)
  - **Visual Comparison:** 5-way side-by-side model comparison & draggable before/after curtain
  - **Real-Time Quantitative HUD:** Live `MSE`, `MAE`, `PSNR`, and `SSIM` telemetry
  - **Diagnostics & Dossier:** Model benchmarks, parametric noise/latent sweep charts, and complete lab report dossier
- **Files:** `finaldraft.ipynb`

---

### 🎬 Assignment 05 · IMDb Sentiment Classification with Recurrent Neural Networks
> *Controlled four-RNN comparison with calibration diagnostics and Gradio inference.*

- **Task & Dataset:** Binary sentiment classification on IMDb movie reviews (`keras.datasets.imdb`, top `10,000` words, sequence length `100` tokens with post-padding / post-truncation; `80/20` stratified train/validation split from the `25k` training set and `25k` held-out test set)
- **Architectures Compared (Identical Settings):** `Simple RNN` · `LSTM` · `Bi-LSTM` · `GRU`
  - Unified network: `Embedding(10000, 128) → recurrent layer (64 units) → Dense(1, sigmoid)`
  - Training setup: Adam optimizer, binary cross-entropy loss, batch size `64`, `10` epochs, `seed=42`
- **Evaluation & Deployment:** Evaluated on the `25,000`-review test set across accuracy, precision, recall, F1, specificity, MCC, Cohen's $\kappa$, ROC-AUC, PR-AUC, log loss, and Brier score, alongside calibration and error analysis; exports the top F1 model (`best_imdb_sentiment_model.keras`) and serves a Gradio demo (`app.py`)
- **Files:** `Lab05_IMDb_Sentiment_RNN_C301.ipynb` · `app.py` · `requirements.txt`

---

### 🔐 Assignment 06 · Siamese Neural Network-Based Face Recognition System
> *One-shot metric learning biometric verification suite with dual Streamlit & Tkinter interfaces.*

- **Dataset:** AT&T Database of Faces (`40` individuals, `10` images each, `112 × 92` Grayscale)
- **Model Architecture:** Siamese Neural Network with shared CNN feature extractor (`18,707,264` trainable parameters):
  ```text
  Input (112×92×1) ──▶ Conv2D (64, 3×3, ReLU) ──▶ MaxPooling2D ──▶ Conv2D (64, 3×3, ReLU) ──▶ Flatten ──▶ Dense (128, Sigmoid)
  ```
- **Loss Function & Metric:** Contrastive Loss ($m = 1.0$) with Euclidean distance ($L_2$ norm)
- **Performance:** `91.75%` validation pair accuracy with optimal decision threshold $T \approx 0.8896$
- **Deployment:** Full-featured **Streamlit Web Application** & native **Tkinter GUI** featuring:
  - **Home Dashboard:** Architecture workflow pipeline, live system health, and parameter indicators
  - **User Enrolment (Onboarding):** Register users via live webcam snapshots, multi-image upload, or AT&T dataset seeding with Viola-Jones Haar Cascade face detection, histogram equalization, and SQLite embedding storage
  - **Real-Time Face Recognition:** Live verification with dynamic colored bounding boxes (🟩 *Authenticated* vs. 🟥 *Unknown User*), threshold sensitivity slider, and sorted distance breakdown tables
  - **User Database Management:** Detailed registry table, reference thumbnail photo galleries, and user deletion
  - **Automated Validation Suite:** 1-click execution of all `12` functional test cases (`TC01–TC12`, `100%` pass rate) with CSV export
- **Files:** `sakal.ipynb` · `app.py` · `tkinter_gui.py` · `test_suite.py`

---

<div align="center">

*Built by **Group C301 (Group 1)** · CSE 4192 Machine Learning Projects with Python*

</div>
