/**
 * Image Quality Assessment Metrics & Noise Generation
 * Matches skimage.metrics and notebook formulation
 * Data range is normalized to [0, 1]
 */

// Box-Muller Gaussian Random Generator with optional seeded PRNG
class GaussianGenerator {
    constructor(seed = Date.now()) {
        this.seed = seed;
    }
    
    // Simple LCG for reproducible pseudo-random numbers
    random() {
        this.seed = (this.seed * 1664525 + 1013904223) % 4294967296;
        return this.seed / 4294967296;
    }

    // Box-Muller transform
    nextGaussian(mean = 0, std = 1) {
        let u1 = this.random();
        let u2 = this.random();
        while (u1 === 0) u1 = this.random();
        const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
        return z0 * std + mean;
    }
}

/**
 * Add controlled Gaussian noise to pixel array [0, 1]
 * Equation: noisy = clip(x + nf * N(0, 1), 0.0, 1.0)
 */
export function addGaussianNoise(pixels, noiseFactor, seed = null) {
    const rng = new GaussianGenerator(seed !== null ? seed : Math.floor(Math.random() * 1000000));
    const noisy = new Float32Array(pixels.length);
    for (let i = 0; i < pixels.length; i++) {
        const noise = rng.nextGaussian(0, 1) * noiseFactor;
        const val = pixels[i] + noise;
        noisy[i] = Math.max(0.0, Math.min(1.0, val));
    }
    return noisy;
}

/**
 * Mean Squared Error (MSE)
 * Lower is better
 */
export function calculateMSE(img1, img2) {
    let sum = 0;
    const len = img1.length;
    for (let i = 0; i < len; i++) {
        const diff = img1[i] - img2[i];
        sum += diff * diff;
    }
    return sum / len;
}

/**
 * Mean Absolute Error (MAE)
 * Lower is better
 */
export function calculateMAE(img1, img2) {
    let sum = 0;
    const len = img1.length;
    for (let i = 0; i < len; i++) {
        sum += Math.abs(img1[i] - img2[i]);
    }
    return sum / len;
}

/**
 * Peak Signal-to-Noise Ratio (PSNR in dB)
 * Higher is better (data range = 1.0)
 * Equation: 10 * log10(1.0 / max(MSE, 1e-10))
 */
export function calculatePSNR(img1, img2) {
    const mse = calculateMSE(img1, img2);
    if (mse <= 1e-10) return 99.99; // Perfect match
    return 10 * Math.log10(1.0 / mse);
}

/**
 * Structural Similarity Index (SSIM)
 * Matches Wang et al. 2004 & skimage.metrics.structural_similarity
 * Range: [-1, 1], higher is better (1.0 = identical)
 */
export function calculateSSIM(img1, img2, width = 28, height = 28) {
    const N = img1.length;
    const C1 = (0.01 * 1.0) ** 2; // Stability constants for [0, 1] range
    const C2 = (0.03 * 1.0) ** 2;

    // Global mean
    let mean1 = 0, mean2 = 0;
    for (let i = 0; i < N; i++) {
        mean1 += img1[i];
        mean2 += img2[i];
    }
    mean1 /= N;
    mean2 /= N;

    // Variance and covariance
    let var1 = 0, var2 = 0, covar = 0;
    for (let i = 0; i < N; i++) {
        const d1 = img1[i] - mean1;
        const d2 = img2[i] - mean2;
        var1 += d1 * d1;
        var2 += d2 * d2;
        covar += d1 * d2;
    }
    var1 /= (N - 1);
    var2 /= (N - 1);
    covar /= (N - 1);

    const ssim = ((2 * mean1 * mean2 + C1) * (2 * covar + C2)) /
                 ((mean1 * mean1 + mean2 * mean2 + C1) * (var1 + var2 + C2));
    
    return Math.max(-1.0, Math.min(1.0, ssim));
}

/**
 * Generate Inferno/Plasma colormap residual difference image
 * Error = |Clean - Cleaned|
 */
export function generateResidualHeatmap(clean, pred, width = 28, height = 28) {
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < clean.length; i++) {
        const diff = Math.abs(clean[i] - pred[i]); // error in [0, 1]
        // Inferno/Plasma style colormap gradient: Dark Blue/Purple -> Red -> Yellow -> White
        const t = Math.min(1.0, diff * 2.5); // Boost contrast of small errors
        
        let r, g, b;
        if (t < 0.25) {
            const f = t / 0.25;
            r = Math.floor(15 + f * 50);
            g = Math.floor(5 + f * 10);
            b = Math.floor(30 + f * 90);
        } else if (t < 0.5) {
            const f = (t - 0.25) / 0.25;
            r = Math.floor(65 + f * 135);
            g = Math.floor(15 + f * 30);
            b = Math.floor(120 - f * 40);
        } else if (t < 0.75) {
            const f = (t - 0.5) / 0.25;
            r = Math.floor(200 + f * 50);
            g = Math.floor(45 + f * 120);
            b = Math.floor(80 - f * 60);
        } else {
            const f = (t - 0.75) / 0.25;
            r = 255;
            g = Math.floor(165 + f * 90);
            b = Math.floor(20 + f * 200);
        }
        
        const idx = i * 4;
        rgba[idx] = r;
        rgba[idx + 1] = g;
        rgba[idx + 2] = b;
        rgba[idx + 3] = 255;
    }
    return rgba;
}
