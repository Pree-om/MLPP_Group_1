/**
 * Experimental Benchmark Data, Model Parameters & Lab Documentation
 * Extracted directly from finaldraft.ipynb Colab Execution Run
 */

export const BENCHMARK_DATA = [
    {
        name: "Noisy input (baseline)",
        id: "baseline",
        params: 0,
        trainTime: 0.0,
        inferenceTime: 0.0,
        mse: 0.04662,
        mae: 0.1280,
        psnr: 13.33,
        ssim: 0.5279,
        rankSSIM: "-",
        rankPSNR: "-",
        badge: "Unprocessed Reference",
        observations: "Reference: Gaussian noise added (factor = 0.3), no model applied."
    },
    {
        name: "Denoising Autoencoder (DAE)",
        id: "denoising",
        params: 1083696,
        trainTime: 38.2,
        inferenceTime: 0.881,
        mse: 0.01093,
        mae: 0.0366,
        psnr: 20.18,
        ssim: 0.8677,
        psnrGain: "+6.85 dB",
        rankSSIM: "1 / 5",
        rankPSNR: "1 / 5",
        badge: "Top Performer 🏆",
        architecture: "Dense(512) → Dense(256) → Bottleneck(32) → Dense(256) → Dense(512)",
        regularization: "Dropout(0.1) + GaussianNoise(0.1) on input",
        observations: "Rank 1/5 across all quality metrics. Explicit noise corruption during training forces robust stroke extraction and sharp edge reconstruction."
    },
    {
        name: "Undercomplete Autoencoder",
        id: "undercomplete",
        params: 476720,
        trainTime: 29.1,
        inferenceTime: 1.013,
        mse: 0.01215,
        mae: 0.0384,
        psnr: 19.69,
        ssim: 0.8522,
        psnrGain: "+6.36 dB",
        rankSSIM: "2 / 5",
        rankPSNR: "2 / 5",
        badge: "Fast & Balanced",
        architecture: "Dense(256) → Bottleneck(32) → Dense(256)",
        regularization: "Structural compression bottleneck (32 ≪ 784, 24.5x ratio)",
        observations: "Rank 2/5 in PSNR and SSIM. Fast training, compact latent code, smooth digit reconstruction with minimal edge blur."
    },
    {
        name: "Contractive Autoencoder (CAE)",
        id: "contractive",
        params: 419120,
        trainTime: 26.7,
        inferenceTime: 0.498,
        mse: 0.03223,
        mae: 0.0829,
        psnr: 15.37,
        ssim: 0.6038,
        psnrGain: "+2.04 dB",
        rankSSIM: "3 / 5",
        rankPSNR: "3 / 5",
        badge: "Robust Latent Space",
        architecture: "Dense(256) → ContractiveDense(32) → Dense(256)",
        regularization: "Contractive penalty λ·||J_h(x)||_F² (λ = 1e-4)",
        observations: "Rank 3/5. Exhibits the lowest latent shift under noise (0.076 vs 0.198 for Undercomplete), making the hidden representation robust to perturbations."
    },
    {
        name: "Sparse Autoencoder (SAE)",
        id: "sparse",
        params: 468368,
        trainTime: 26.6,
        inferenceTime: 0.462,
        mse: 0.06749,
        mae: 0.1513,
        psnr: 11.86,
        ssim: 0.1746,
        psnrGain: "-1.47 dB",
        rankSSIM: "5 / 5",
        rankPSNR: "4 / 5",
        badge: "High Feature Sparsity",
        architecture: "Dense(256) → Bottleneck(128) → Dense(256)",
        regularization: "L1 activity regularizer on latent activations (λ = 1e-4)",
        observations: "Rank 5/5 SSIM. 100% of latent units have near-zero activations (<1e-3). Heavy sparsity penalty suppresses faint strokes and fine boundary details."
    },
    {
        name: "Convolutional Autoencoder (CAE-Conv)",
        id: "convolutional",
        params: 46857,
        trainTime: 80.6,
        inferenceTime: 2.594,
        mse: 0.11396,
        mae: 0.1325,
        psnr: 9.73,
        ssim: 0.2407,
        psnrGain: "-3.60 dB",
        rankSSIM: "4 / 5",
        rankPSNR: "5 / 5",
        badge: "Lowest Parameters",
        architecture: "Conv2D(32)→MaxPool→Conv2D(64)→MaxPool→Conv2D(8) [7×7×8]→Conv2D(64)→UpSample→Conv2D(32)→UpSample→Conv2D(1)",
        regularization: "Local receptive fields + Spatial pooling",
        observations: "Fewest parameters (46,857, 23x smaller than DAE), but slowest training (80.6s). Fixed 25 epochs without residual skip connections resulted in under-reconstruction."
    }
];

export const NOISE_SWEEP_DATA = [
    { noiseFactor: 0.1, mse: 0.00951, mae: 0.0332, psnr: 20.87, ssim: 0.8842 },
    { noiseFactor: 0.2, mse: 0.00987, mae: 0.0345, psnr: 20.69, ssim: 0.8757 },
    { noiseFactor: 0.3, mse: 0.01093, mae: 0.0366, psnr: 20.18, ssim: 0.8566 },
    { noiseFactor: 0.4, mse: 0.01298, mae: 0.0408, psnr: 19.35, ssim: 0.8240 },
    { noiseFactor: 0.5, mse: 0.01628, mae: 0.0482, psnr: 18.29, ssim: 0.7733 }
];

export const LATENT_SWEEP_DATA = [
    { latentDim: 8,   psnr: 17.03, ssim: 0.7113, params: 470552, compressionRatio: "98.0x" },
    { latentDim: 16,  psnr: 17.54, ssim: 0.7420, params: 472608, compressionRatio: "49.0x" },
    { latentDim: 32,  psnr: 18.77, ssim: 0.7965, params: 476720, compressionRatio: "24.5x" },
    { latentDim: 64,  psnr: 19.24, ssim: 0.8106, params: 484944, compressionRatio: "12.3x" },
    { latentDim: 128, psnr: 19.49, ssim: 0.8176, params: 501392, compressionRatio: "6.1x" }
];

export const POST_LAB_QA = [
    {
        q: "1. Why are noisy images the inputs and clean images the targets?",
        a: "If the target were the noisy input itself, the network could trivially minimize loss by learning the identity function and copying the noise. Using the clean image as the target forces the network to learn a mapping that retains structured, redundant digit morphology (strokes, curves) while discarding stochastic, unstructured noise."
    },
    {
        q: "2. Why is a smaller latent representation useful in an undercomplete AE?",
        a: "The bottleneck (32 ≪ 784) cannot memorize every individual pixel, forcing the model to retain only the most salient, highly correlated features. This yields 24.5× compression and, because high-frequency random noise lacks compressibility, the noise is naturally filtered out. However, if the bottleneck is too small (e.g., latent=8), fine stroke detail is lost."
    },
    {
        q: "3. How does sparsity regularisation affect the learned representation?",
        a: "The L1 penalty on the latent activations pushes most units to (near) zero for any given input, so each digit is represented by a sparse combination of specialized stroke detectors. In our run, 100% of latent units fell below 1e-3, but excessive regularization penalized weak strokes and degraded PSNR (11.86 dB)."
    },
    {
        q: "4. Why can convolutional AEs be advantageous for image denoising?",
        a: "Convolutions exploit local spatial pixel correlation and weight sharing: the same filters scan the entire image, learning translation-equivariant edge and stroke features with drastically fewer parameters (46,857 vs. 1,083,696 for DAE). Local kernel averaging dampens isolated noise pixels while preserving structural boundaries."
    },
    {
        q: "5. What is the purpose of the contractive regularisation term?",
        a: "The contractive penalty penalizes the Frobenius norm of the Jacobian of the encoder output with respect to the input (λ · ||J_h(x)||_F²). This explicitly flattens the manifold in directions orthogonal to the data, making the latent space robust to input perturbations. Our measurements confirmed that CAE had the lowest latent shift under noise (0.076 vs 0.198 for Undercomplete)."
    },
    {
        q: "6. How does increasing the noise factor affect MSE, PSNR, and SSIM?",
        a: "Higher noise factors destroy more pixel information, causing MSE and MAE to increase monotonically, while PSNR and SSIM degrade. In the DAE model, increasing noise from 0.1 to 0.5 decreased PSNR by 2.58 dB (from 20.87 dB to 18.29 dB) and SSIM from 0.8842 to 0.7733."
    },
    {
        q: "7. How does latent dimension affect the compression vs. quality trade-off?",
        a: "Small latent dimensions (8, 16) achieve high compression (98×) but lose fine stroke connections and suffer from blurred reconstructions. Increasing latent size to 32 and 64 brings dramatic improvements, but beyond 64 there are diminishing returns (PSNR improves by only 0.25 dB between 64 and 128) at the cost of higher parameter counts and potential noise leakage."
    },
    {
        q: "8. Why use multiple metrics (MSE, MAE, PSNR, SSIM) instead of a single metric?",
        a: "Image reconstruction is a regression problem without discrete accuracy. MSE/MAE measure average pixel discrepancy, and PSNR is a logarithmic rescaling. However, MSE can favor overly blurred images because blurring minimizes squared errors. SSIM evaluates perceptual structure, contrast, and luminance, providing essential insight into digit legibility."
    },
    {
        q: "9. Which architecture required the most computational resources?",
        a: "The Denoising Autoencoder had the most parameters (1,083,696), while the Convolutional Autoencoder took the longest training time (80.6 seconds vs. 26-38s for dense models). 2D convolutional filter sliding across feature maps incurs substantially higher FLOPs per epoch despite having 23× fewer weights."
    },
    {
        q: "10. Which artifacts or information loss were observed?",
        a: "Observed artifacts include stroke thickening or thinning, loss of thin stroke connections (e.g., in digits 4, 8, 9), faint residual speckle around digit edges at small latent dimensions, and over-smoothing on models with strong regularizers (Sparse and Contractive AE)."
    }
];
