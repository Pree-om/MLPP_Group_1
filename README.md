# MLPP_Group_1

Machine Learning Practice & Projects repository for Group 1.

## 📂 Assignments

### [ASSIGNMENT 4: Image Denoising Using Autoencoders](./ASSIGNMENT%204)
- **Dataset:** MNIST Handwritten Digits (28×28 Grayscale)
- **Models Implemented:** Undercomplete AE, Sparse AE, Denoising AE, Convolutional AE, Contractive AE
- **Best Model:** Denoising Autoencoder (PSNR: **20.18 dB**, SSIM: **0.8677**)
- **Deployment:** Interactive Web Application featuring:
  - Luxury Maroon & White glassmorphic aesthetic
  - Live Denoising Studio (canvas drawing, image upload, authentic test gallery)
  - Gaussian noise generator ($\sigma \in [0.0, 0.6]$)
  - 5-Way side-by-side model comparison & draggable before/after curtain
  - Real-time quantitative HUD (MSE, MAE, PSNR, SSIM)
  - Model benchmarks, parametric noise/latent sweep charts, and complete lab report dossier
- **Notebook:** [`finaldraft.ipynb`](./ASSIGNMENT%204/finaldraft.ipynb)

---

### [ASSIGNMENT 6: Siamese Neural Network-Based Face Recognition System](./ASSIGNMENT%206)
- **Dataset:** AT&T Database of Faces (40 individuals, 10 images each, 112×92 Grayscale)
- **Model Architecture:** Siamese Neural Network with shared CNN feature extractor:
  - Input: $112 \times 92 \times 1$
  - Conv2D (64 filters, $3 \times 3$, ReLU) $\to$ MaxPooling2D $\to$ Conv2D (64 filters, $3 \times 3$, ReLU) $\to$ Flatten $\to$ Dense (128 neurons, Sigmoid)
  - Trainable parameters: **18,707,264**
- **Loss Function & Metric:** Contrastive Loss ($m = 1.0$) with Euclidean distance ($L_2$ norm)
- **Performance:** **91.75%** validation pair accuracy with optimal decision threshold $T \approx 0.8896$
- **Deployment:** Full-featured Streamlit Web Application & native Tkinter GUI featuring:
  - **Home Dashboard:** Architecture workflow pipeline, live system health, and parameter indicators
  - **User Enrolment (Onboarding):** Register users via live webcam snapshots, multi-image upload, or AT&T dataset seeding with Viola-Jones Haar Cascade face detection, histogram equalization, and SQLite embedding storage
  - **Real-Time Face Recognition:** Live verification with dynamic colored bounding boxes (🟩 Authenticated vs. 🟥 Unknown User), threshold sensitivity slider, and sorted distance breakdown tables
  - **User Database Management:** Detailed registry table, reference thumbnail photo galleries, and user deletion
  - **Automated Validation Suite:** 1-Click execution of all 12 functional test cases (**TC01–TC12**, 100% Pass rate) with CSV export
- **Notebook & Scripts:** [`sakal.ipynb`](./ASSIGNMENT%206/sakal.ipynb), [`app.py`](./ASSIGNMENT%206/app.py), [`tkinter_gui.py`](./ASSIGNMENT%206/tkinter_gui.py), [`test_suite.py`](./ASSIGNMENT%206/test_suite.py)

