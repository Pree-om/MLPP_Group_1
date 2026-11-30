# Lab Assignment 04: Image Denoising Using Autoencoders

## 🚀 Deployed Interactive Web Application
The trained autoencoder denoising models from your prepared `finaldraft.ipynb` have been packaged and deployed into an enhanced showcase web application.

### 🌐 Live Access:
- **URL:** [http://localhost:3000](http://localhost:3000)
- **Local Network:** `http://127.0.0.1:3000`
- **Background Process:** Active on port 3000

---

## 🌟 Key Application Features

### 1. Live Denoising Studio (Deployment Section 11)
- **Selectable Models:** 
  - **Denoising Autoencoder (DAE)** — **Rank 1 / 5 🏆** (PSNR: **20.18 dB**, SSIM: **0.8677**, MSE: **0.01093**)
  - **Undercomplete Autoencoder** — **Rank 2 / 5** (PSNR: **19.69 dB**, SSIM: **0.8522**, 24.5× compression)
  - **Contractive Autoencoder (CAE)** — **Rank 3 / 5** (PSNR: **15.37 dB**, lowest latent shift under noise: 0.076)
  - **Sparse Autoencoder (SAE)** — **Rank 4 / 5** (PSNR: **11.86 dB**, 100% activation sparsity)
  - **Convolutional Autoencoder (Conv-AE)** — **Rank 5 / 5** (PSNR: **9.73 dB**, 46,857 parameters)
  - **Multi-Model 5-Way Mode:** Run and compare all 5 autoencoders simultaneously side-by-side.
- **Three Flexible Input Modes:**
  1. **MNIST Test Gallery:** 10 authentic test digits directly extracted from the notebook run.
  2. **Interactive Drawing Canvas:** 28×28 canvas with brush size control, clear, and invert to draw any digit.
  3. **Custom Image Upload:** Drag-and-drop or browse for any image (PNG, JPG) with automatic normalization, 28×28 resizing, and polarity detection.
- **Controllable Noise Generation:**
  - Gaussian noise slider ($\sigma \in [0.00, 0.60]$) with presets for $0.1, 0.2, 0.3, 0.4, 0.5$.
  - Re-roll noise seed button for stochastic testing.
- **Advanced Inspection Visualizers:**
  - **Triple View:** Clean Target | Noisy Corrupted Input | Cleaned Reconstruction.
  - **Interactive Curtain Split Slider:** Draggable before/after wipe.
  - **Residual Error Heatmap:** Inferno colormap displaying $|I_{\text{clean}} - I_{\text{cleaned}}|$.
- **Real-Time Quantitative Evaluation HUD:**
  - Live computation of **MSE**, **MAE**, **PSNR (dB)**, and **SSIM**.
  - Relative PSNR improvement calculation over the noisy baseline.
- **Export & Download Suite:**
  - Save reconstructed image as a 28×28 PNG.
  - Export a formatted 3-panel comparison strip with model details and metrics.

---

### 2. Model Benchmark & Comparative Analysis (Step 9)
- Full interactive comparison table matching the lab assignment requirements:
  - **Model Parameters** (46.8k to 1.08M)
  - **Training Time** (26.6s to 80.6s)
  - **Inference Latency** per 10k samples
  - **MSE, MAE, PSNR (dB), SSIM**
- High-resolution visual artifacts directly from your Colab run:
  - Loss convergence curves (Figure 04)
  - Multi-metric comparative bar charts (Figure 06A)
  - Pareto trade-off scatter plot (Figure 06B)
  - Latent representation sparsity and perturbation robustness (Figure 07)

---

### 3. Parametric Sensitivity Sweeps (Steps 10 & 11)
- **Step 10: Noise-Level Experiment:**
  - Quantitative degradation table and curves across noise factors $\{0.1, 0.2, 0.3, 0.4, 0.5\}$.
  - Graceful degradation analysis (DAE maintains 18.29 dB even at extreme $\sigma = 0.5$).
- **Step 11: Latent-Dimension Experiment:**
  - Bottleneck capacity sweep $\{8, 16, 32, 64, 128\}$.
  - Diminishing returns curve and compression vs. visual quality trade-offs.

---

### 4. Lab Report Dossier (Section 12)
- Formatted lab report covering:
  - Title, Aim, Problem Statement & Objectives
  - Dataset Description & Preprocessing Pipeline
  - Complete Mathematical Formulations of the 5 Autoencoders (MSE loss, $L_1$ activity regularization, Frobenius norm Jacobian penalty, and stochastic corruptions)
  - Comprehensive answers to all 10 Post-Lab / Analytical Questions
  - Evidence-based conclusions

---

## 🛠 How to Restart the App (If Needed)
To run or restart the web application in any terminal:
```bash
cd /Users/preeom/.gemini/antigravity/scratch/mnist-denoising-app
node server.js
```
Open your browser at `http://localhost:3000`.
