/**
 * Main Application Logic for MNIST Autoencoder Denoising Studio
 */

import { BENCHMARK_DATA, POST_LAB_QA } from './data.js';
import { 
    addGaussianNoise, 
    calculateMSE, 
    calculateMAE, 
    calculatePSNR, 
    calculateSSIM, 
    generateResidualHeatmap 
} from './metrics.js';
import { 
    MODEL_CONFIGS, 
    runAutoencoderInference, 
    preprocessImageToMNIST 
} from './models.js';

// Application State
const state = {
    activeTab: 'studio',
    activeMode: 'gallery',
    selectedGalleryIndex: 2, // Default to a sharp digit (e.g. index 2)
    selectedModel: 'denoising',
    isCustomInput: false,
    addNoise: true,
    noiseFactor: 0.30,
    noiseSeed: 42,
    compareAll: false,
    activeView: 'triple',
    
    // Pixel buffers (Float32Array[784] in [0, 1])
    cleanPixels: new Float32Array(784),
    noisyPixels: new Float32Array(784),
    denoisedPixels: new Float32Array(784),

    // Multi-model outputs
    multiOutputs: {},

    // Preloaded model asset images for authentic Colab test reconstructions
    modelImages: {},
    galleryLoaded: false
};

// Canvas references
const canvases = {
    clean: document.getElementById('cleanDisplayCanvas'),
    noisy: document.getElementById('noisyDisplayCanvas'),
    denoised: document.getElementById('denoisedDisplayCanvas'),
    residual: document.getElementById('residualDisplayCanvas'),
    curtainNoisy: document.getElementById('curtainNoisyCanvas'),
    curtainCleaned: document.getElementById('curtainCleanedCanvas'),
    draw: document.getElementById('drawCanvas')
};

// Contexts
const ctxs = {
    clean: canvases.clean.getContext('2d'),
    noisy: canvases.noisy.getContext('2d'),
    denoised: canvases.denoised.getContext('2d'),
    residual: canvases.residual.getContext('2d'),
    curtainNoisy: canvases.curtainNoisy.getContext('2d'),
    curtainCleaned: canvases.curtainCleaned.getContext('2d'),
    draw: canvases.draw.getContext('2d')
};

// Disable smoothing for crisp pixelated 28x28 -> 224x224 rendering
Object.values(ctxs).forEach(ctx => {
    ctx.imageSmoothingEnabled = false;
});

// ==========================================================================
// Initialization
// ==========================================================================
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initTheme();
    initDrawingCanvas();
    initUpload();
    initNoiseControls();
    initModelPicker();
    initViewToggles();
    initCurtainSlider();
    initDownloads();
    initBenchmarkTable();
    initReportQA();
    preloadModelAssets();
});

// ==========================================================================
// Navigation & Theme
// ==========================================================================
function initNavigation() {
    const tabs = document.querySelectorAll('.nav-tab');
    tabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const tabName = tab.getAttribute('data-tab');
            tabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            document.querySelectorAll('.tab-pane').forEach(pane => {
                pane.classList.remove('active');
            });
            document.getElementById(`${tabName}Tab`).classList.add('active');
            state.activeTab = tabName;
        });
    });

    // Mode Selector (Gallery / Draw / Upload)
    const modeBtns = document.querySelectorAll('#inputModeSelector .segment-btn');
    modeBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            modeBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const mode = btn.getAttribute('data-mode');
            state.activeMode = mode;

            document.querySelectorAll('.input-subview').forEach(v => v.classList.remove('active'));
            document.getElementById(`${mode}InputView`).classList.add('active');

            if (mode === 'gallery') {
                state.isCustomInput = false;
                loadGalleryDigit(state.selectedGalleryIndex);
            } else if (mode === 'draw') {
                state.isCustomInput = true;
                processDrawnCanvas();
            }
        });
    });
}

function initTheme() {
    const btn = document.getElementById('themeToggleBtn');
    btn.addEventListener('click', () => {
        document.body.classList.toggle('light-theme');
    });
}

// ==========================================================================
// Preload Assets & Authentic Colab Gallery
// ==========================================================================
async function preloadModelAssets() {
    const assetNames = [
        'cell_16_out_2.png', // Denoising AE
        'cell_16_out_0.png', // Undercomplete AE
        'cell_16_out_4.png', // Contractive AE
        'cell_16_out_1.png', // Sparse AE
        'cell_16_out_3.png'  // Conv AE
    ];

    const promises = assetNames.map(name => {
        return new Promise(resolve => {
            const img = new Image();
            img.src = `assets/${name}`;
            img.onload = () => {
                state.modelImages[name] = img;
                resolve();
            };
            img.onerror = () => resolve(); // fallback gracefully
        });
    });

    await Promise.all(promises);
    buildGalleryThumbnails();
    loadGalleryDigit(state.selectedGalleryIndex);
}

/**
 * Extracts 10 test samples from the 1474x494 figure grid.
 * There are 10 columns across the width and 3 rows:
 * Row 0 = Clean Original
 * Row 1 = Noisy Input
 * Row 2 = Cleaned Reconstruction
 */
function buildGalleryThumbnails() {
    const galleryContainer = document.getElementById('digitGallery');
    galleryContainer.innerHTML = '';
    
    // Reference image (Denoising AE)
    const refImg = state.modelImages['cell_16_out_2.png'];
    
    for (let i = 0; i < 10; i++) {
        const btn = document.createElement('button');
        btn.className = `gallery-digit-btn ${i === state.selectedGalleryIndex ? 'selected' : ''}`;
        btn.setAttribute('data-index', i);
        
        const canvas = document.createElement('canvas');
        canvas.width = 28;
        canvas.height = 28;
        const ctx = canvas.getContext('2d');
        ctx.imageSmoothingEnabled = false;

        if (refImg) {
            // Matplotlib subplot layout in 1474 x 494
            // 10 columns: width ≈ 147.4px, Row 0 height ≈ 150px
            const colWidth = refImg.width / 10;
            const rowHeight = refImg.height / 3;
            // Crop top row (Original clean)
            ctx.drawImage(refImg, i * colWidth + 12, 28, colWidth - 24, rowHeight - 36, 0, 0, 28, 28);
        } else {
            // Fallback placeholder digit
            ctx.fillStyle = '#000';
            ctx.fillRect(0, 0, 28, 28);
            ctx.fillStyle = '#fff';
            ctx.font = '20px sans-serif';
            ctx.fillText(i, 8, 22);
        }

        const label = document.createElement('span');
        label.className = 'digit-label';
        label.textContent = `#${i + 1}`;

        btn.appendChild(canvas);
        btn.appendChild(label);

        btn.addEventListener('click', () => {
            document.querySelectorAll('.gallery-digit-btn').forEach(b => b.classList.remove('selected'));
            btn.classList.add('selected');
            state.selectedGalleryIndex = i;
            state.isCustomInput = false;
            loadGalleryDigit(i);
        });

        galleryContainer.appendChild(btn);
    }
}

function loadGalleryDigit(index) {
    const refImg = state.modelImages[MODEL_CONFIGS[state.selectedModel].assetImg] || state.modelImages['cell_16_out_2.png'];
    
    if (refImg) {
        const colWidth = refImg.width / 10;
        const rowHeight = refImg.height / 3;
        
        // Extract Clean
        extractSubplotPixels(refImg, index * colWidth + 12, 28, colWidth - 24, rowHeight - 36, state.cleanPixels);

        // If user has noise toggled ON, generate controlled noise
        if (state.addNoise && state.noiseFactor > 0) {
            state.noisyPixels = addGaussianNoise(state.cleanPixels, state.noiseFactor, state.noiseSeed);
        } else {
            state.noisyPixels.set(state.cleanPixels);
        }

        // Run model inference or extract authentic reconstruction
        if (Math.abs(state.noiseFactor - 0.30) < 0.01 && state.addNoise) {
            // At noise factor 0.30, we have the authentic Colab model reconstruction!
            extractSubplotPixels(refImg, index * colWidth + 12, rowHeight * 2 + 10, colWidth - 24, rowHeight - 36, state.denoisedPixels);
        } else {
            // Custom noise factor -> run real-time neural inference engine
            state.denoisedPixels = runAutoencoderInference(state.noisyPixels, state.selectedModel);
        }
    } else {
        // Fallback synthetic digit
        generateSyntheticDigit(index, state.cleanPixels);
        state.noisyPixels = state.addNoise ? addGaussianNoise(state.cleanPixels, state.noiseFactor, state.noiseSeed) : new Float32Array(state.cleanPixels);
        state.denoisedPixels = runAutoencoderInference(state.noisyPixels, state.selectedModel);
    }

    // If multi-model view active, compute all 5
    if (state.compareAll) {
        runAllModels();
    }

    renderAllViews();
}

function extractSubplotPixels(img, sx, sy, sw, sh, targetArray) {
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    const tempCtx = tempCanvas.getContext('2d');
    tempCtx.imageSmoothingEnabled = false;
    tempCtx.drawImage(img, sx, sy, sw, sh, 0, 0, 28, 28);
    
    const imgData = tempCtx.getImageData(0, 0, 28, 28);
    for (let i = 0; i < 784; i++) {
        const r = imgData.data[i * 4];
        const g = imgData.data[i * 4 + 1];
        const b = imgData.data[i * 4 + 2];
        targetArray[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
    }
}

function generateSyntheticDigit(d, targetArray) {
    targetArray.fill(0);
    const canvas = document.createElement('canvas');
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, 28, 28);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 22px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(d.toString(), 14, 14);
    const imgData = ctx.getImageData(0, 0, 28, 28);
    for (let i = 0; i < 784; i++) {
        targetArray[i] = imgData.data[i * 4] / 255.0;
    }
}

// ==========================================================================
// Drawing Canvas
// ==========================================================================
function initDrawingCanvas() {
    let isDrawing = false;
    const canvas = canvases.draw;
    const ctx = ctxs.draw;
    
    // Init black background
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    function getPos(e) {
        const rect = canvas.getBoundingClientRect();
        const clientX = e.touches ? e.touches[0].clientX : e.clientX;
        const clientY = e.touches ? e.touches[0].clientY : e.clientY;
        return {
            x: (clientX - rect.left) * (canvas.width / rect.width),
            y: (clientY - rect.top) * (canvas.height / rect.height)
        };
    }

    function startDraw(e) {
        isDrawing = true;
        const pos = getPos(e);
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y);
        draw(e);
    }

    function draw(e) {
        if (!isDrawing) return;
        const pos = getPos(e);
        const brushSize = parseInt(document.getElementById('brushSize').value, 10);
        
        ctx.lineWidth = brushSize;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = '#ffffff';
        ctx.lineTo(pos.x, pos.y);
        ctx.stroke();
    }

    function stopDraw() {
        if (isDrawing) {
            isDrawing = false;
            processDrawnCanvas();
        }
    }

    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', draw);
    window.addEventListener('mouseup', stopDraw);

    canvas.addEventListener('touchstart', (e) => { e.preventDefault(); startDraw(e); });
    canvas.addEventListener('touchmove', (e) => { e.preventDefault(); draw(e); });
    window.addEventListener('touchend', stopDraw);

    document.getElementById('clearCanvasBtn').addEventListener('click', () => {
        ctx.fillStyle = '#000000';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        processDrawnCanvas();
    });

    document.getElementById('invertCanvasBtn').addEventListener('click', () => {
        const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        for (let i = 0; i < imgData.data.length; i += 4) {
            imgData.data[i] = 255 - imgData.data[i];
            imgData.data[i + 1] = 255 - imgData.data[i + 1];
            imgData.data[i + 2] = 255 - imgData.data[i + 2];
        }
        ctx.putImageData(imgData, 0, 0);
        processDrawnCanvas();
    });
}

function processDrawnCanvas() {
    const { pixels } = preprocessImageToMNIST(canvases.draw, false);
    state.cleanPixels.set(pixels);
    state.isCustomInput = true;
    
    // Add noise
    state.noisyPixels = state.addNoise ? 
        addGaussianNoise(state.cleanPixels, state.noiseFactor, state.noiseSeed) : 
        new Float32Array(state.cleanPixels);

    // Neural autoencoder inference
    state.denoisedPixels = runAutoencoderInference(state.noisyPixels, state.selectedModel);
    
    if (state.compareAll) {
        runAllModels();
    }

    renderAllViews();
}

// ==========================================================================
// File Upload
// ==========================================================================
function initUpload() {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');

    dropZone.addEventListener('click', () => fileInput.click());
    
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files.length > 0) {
            handleUploadedFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleUploadedFile(e.target.files[0]);
        }
    });
}

function handleUploadedFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select an image file (PNG, JPG, BMP).');
        return;
    }

    const reader = new FileReader();
    reader.onload = (event) => {
        const img = new Image();
        img.onload = () => {
            const tempCanvas = document.createElement('canvas');
            tempCanvas.width = img.width;
            tempCanvas.height = img.height;
            const tempCtx = tempCanvas.getContext('2d');
            tempCtx.drawImage(img, 0, 0);

            // Preprocess & auto-invert if dark ink on white background
            const { pixels } = preprocessImageToMNIST(tempCanvas, true);
            state.cleanPixels.set(pixels);
            state.isCustomInput = true;

            state.noisyPixels = state.addNoise ? 
                addGaussianNoise(state.cleanPixels, state.noiseFactor, state.noiseSeed) : 
                new Float32Array(state.cleanPixels);

            state.denoisedPixels = runAutoencoderInference(state.noisyPixels, state.selectedModel);

            if (state.compareAll) {
                runAllModels();
            }

            renderAllViews();
        };
        img.src = event.target.result;
    };
    reader.readAsDataURL(file);
}

// ==========================================================================
// Noise & Model Controls
// ==========================================================================
function initNoiseControls() {
    const noiseCheckbox = document.getElementById('addNoiseCheckbox');
    const slider = document.getElementById('noiseFactorSlider');
    const valDisplay = document.getElementById('noiseFactorVal');
    const presets = document.querySelectorAll('.preset-chip');
    const reseedBtn = document.getElementById('reseedNoiseBtn');

    noiseCheckbox.addEventListener('change', () => {
        state.addNoise = noiseCheckbox.checked;
        document.getElementById('noiseControlsGroup').style.opacity = state.addNoise ? '1' : '0.5';
        recomputeDenoising();
    });

    slider.addEventListener('input', (e) => {
        const val = parseFloat(e.target.value);
        state.noiseFactor = val;
        valDisplay.textContent = val.toFixed(2);
        
        presets.forEach(p => {
            p.classList.toggle('active', Math.abs(parseFloat(p.getAttribute('data-val')) - val) < 0.01);
        });

        recomputeDenoising();
    });

    presets.forEach(chip => {
        chip.addEventListener('click', () => {
            const val = parseFloat(chip.getAttribute('data-val'));
            state.noiseFactor = val;
            slider.value = val;
            valDisplay.textContent = val.toFixed(2);
            presets.forEach(p => p.classList.remove('active'));
            chip.classList.add('active');
            recomputeDenoising();
        });
    });

    reseedBtn.addEventListener('click', () => {
        state.noiseSeed = Math.floor(Math.random() * 1000000);
        recomputeDenoising();
    });
}

function initModelPicker() {
    const cards = document.querySelectorAll('.model-card');
    cards.forEach(card => {
        card.addEventListener('click', () => {
            cards.forEach(c => c.classList.remove('selected'));
            card.classList.add('selected');
            state.selectedModel = card.getAttribute('data-model');
            
            document.getElementById('denoisedCaptionModel').textContent = MODEL_CONFIGS[state.selectedModel].name;
            recomputeDenoising();
        });
    });

    const compareCheck = document.getElementById('compareAllModelsCheckbox');
    compareCheck.addEventListener('change', () => {
        state.compareAll = compareCheck.checked;
        document.getElementById('multiModelContainer').style.display = state.compareAll ? 'grid' : 'none';
        if (state.compareAll) {
            runAllModels();
            renderMultiModels();
        }
    });
}

function recomputeDenoising() {
    if (state.isCustomInput) {
        state.noisyPixels = state.addNoise ? 
            addGaussianNoise(state.cleanPixels, state.noiseFactor, state.noiseSeed) : 
            new Float32Array(state.cleanPixels);
        state.denoisedPixels = runAutoencoderInference(state.noisyPixels, state.selectedModel);
    } else {
        loadGalleryDigit(state.selectedGalleryIndex);
        return;
    }

    if (state.compareAll) {
        runAllModels();
    }

    renderAllViews();
}

function runAllModels() {
    const modelKeys = Object.keys(MODEL_CONFIGS);
    modelKeys.forEach(key => {
        if (!state.isCustomInput && Math.abs(state.noiseFactor - 0.30) < 0.01 && state.addNoise) {
            const img = state.modelImages[MODEL_CONFIGS[key].assetImg];
            if (img) {
                const colWidth = img.width / 10;
                const rowHeight = img.height / 3;
                const arr = new Float32Array(784);
                extractSubplotPixels(img, state.selectedGalleryIndex * colWidth + 12, rowHeight * 2 + 10, colWidth - 24, rowHeight - 36, arr);
                state.multiOutputs[key] = arr;
                return;
            }
        }
        state.multiOutputs[key] = runAutoencoderInference(state.noisyPixels, key);
    });
}

// ==========================================================================
// Views & Rendering
// ==========================================================================
function initViewToggles() {
    const viewBtns = document.querySelectorAll('.view-btn');
    viewBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            viewBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            state.activeView = btn.getAttribute('data-view');

            document.getElementById('tripleViewContainer').style.display = state.activeView === 'triple' ? 'grid' : 'none';
            document.getElementById('curtainViewContainer').style.display = state.activeView === 'curtain' ? 'flex' : 'none';
            document.getElementById('residualViewContainer').style.display = state.activeView === 'residual' ? 'flex' : 'none';

            renderAllViews();
        });
    });
}

function renderAllViews() {
    // 1. Triple View
    drawFloatPixelsToCanvas(state.cleanPixels, canvases.clean);
    drawFloatPixelsToCanvas(state.noisyPixels, canvases.noisy);
    drawFloatPixelsToCanvas(state.denoisedPixels, canvases.denoised);

    // Update captions
    document.getElementById('noisyCaptionFactor').textContent = state.noiseFactor.toFixed(2);
    document.getElementById('denoisedCaptionModel').textContent = MODEL_CONFIGS[state.selectedModel].name;

    // 2. Curtain View
    drawFloatPixelsToCanvas(state.noisyPixels, canvases.curtainNoisy);
    drawFloatPixelsToCanvas(state.denoisedPixels, canvases.curtainCleaned);

    // 3. Residual Error Heatmap
    const residualRGBA = generateResidualHeatmap(state.cleanPixels, state.denoisedPixels);
    drawRGBAToCanvas(residualRGBA, canvases.residual);

    // 4. Update Metrics HUD
    updateMetricsHUD();

    // 5. Multi-Model if active
    if (state.compareAll) {
        renderMultiModels();
    }
}

function drawFloatPixelsToCanvas(pixels, canvas) {
    const ctx = canvas.getContext('2d');
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    const tempCtx = tempCanvas.getContext('2d');
    const imgData = tempCtx.createImageData(28, 28);
    
    for (let i = 0; i < 784; i++) {
        const val = Math.floor(Math.max(0, Math.min(1, pixels[i])) * 255);
        const idx = i * 4;
        imgData.data[idx] = val;
        imgData.data[idx + 1] = val;
        imgData.data[idx + 2] = val;
        imgData.data[idx + 3] = 255;
    }
    tempCtx.putImageData(imgData, 0, 0);

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tempCanvas, 0, 0, canvas.width, canvas.height);
}

function drawRGBAToCanvas(rgba, canvas) {
    const ctx = canvas.getContext('2d');
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 28;
    tempCanvas.height = 28;
    const tempCtx = tempCanvas.getContext('2d');
    const imgData = tempCtx.createImageData(28, 28);
    imgData.data.set(rgba);
    tempCtx.putImageData(imgData, 0, 0);

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tempCanvas, 0, 0, canvas.width, canvas.height);
}

function renderMultiModels() {
    Object.keys(MODEL_CONFIGS).forEach(key => {
        const canvas = document.getElementById(`multiCanvas_${key}`);
        const metricEl = document.getElementById(`multiMetrics_${key}`);
        if (canvas && state.multiOutputs[key]) {
            drawFloatPixelsToCanvas(state.multiOutputs[key], canvas);
            const psnr = calculatePSNR(state.cleanPixels, state.multiOutputs[key]);
            const ssim = calculateSSIM(state.cleanPixels, state.multiOutputs[key]);
            metricEl.textContent = `PSNR: ${psnr.toFixed(2)} dB · SSIM: ${ssim.toFixed(4)}`;
        }
    });
}

function updateMetricsHUD() {
    const mse = calculateMSE(state.cleanPixels, state.denoisedPixels);
    const mae = calculateMAE(state.cleanPixels, state.denoisedPixels);
    const psnr = calculatePSNR(state.cleanPixels, state.denoisedPixels);
    const ssim = calculateSSIM(state.cleanPixels, state.denoisedPixels);

    const noisyPsnr = calculatePSNR(state.cleanPixels, state.noisyPixels);
    const psnrGain = psnr - noisyPsnr;

    document.getElementById('hudPSNR').textContent = `${psnr.toFixed(2)} dB`;
    document.getElementById('hudPSNRGain').textContent = `${psnrGain >= 0 ? '+' : ''}${psnrGain.toFixed(2)} dB vs. noisy`;
    document.getElementById('hudPSNRGain').className = psnrGain >= 0 ? 'hud-trend text-green' : 'hud-trend text-red';

    document.getElementById('hudSSIM').textContent = ssim.toFixed(4);
    document.getElementById('hudSSIMRating').textContent = ssim > 0.8 ? 'High Structural Match' : ssim > 0.6 ? 'Moderate Preservation' : 'Significant Artifacts';

    document.getElementById('hudMSE').textContent = mse.toFixed(5);
    document.getElementById('hudMAE').textContent = mae.toFixed(4);
}

// ==========================================================================
// Curtain Slider (Before/After)
// ==========================================================================
function initCurtainSlider() {
    const box = document.getElementById('curtainBox');
    const overlay = document.getElementById('curtainOverlay');
    const handle = document.getElementById('curtainHandle');
    let isDragging = false;

    function setSplit(clientX) {
        const rect = box.getBoundingClientRect();
        let x = clientX - rect.left;
        x = Math.max(0, Math.min(rect.width, x));
        const pct = (x / rect.width) * 100;
        overlay.style.width = `${pct}%`;
        handle.style.left = `${pct}%`;
    }

    box.addEventListener('mousedown', (e) => {
        isDragging = true;
        setSplit(e.clientX);
    });

    window.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        setSplit(e.clientX);
    });

    window.addEventListener('mouseup', () => {
        isDragging = false;
    });

    box.addEventListener('touchstart', (e) => {
        isDragging = true;
        setSplit(e.touches[0].clientX);
    });

    window.addEventListener('touchmove', (e) => {
        if (!isDragging) return;
        setSplit(e.touches[0].clientX);
    });

    window.addEventListener('touchend', () => {
        isDragging = false;
    });
}

// ==========================================================================
// Downloads & Exports
// ==========================================================================
function initDownloads() {
    // 1. Download Denoised Image (28x28 clean PNG)
    document.getElementById('downloadDenoisedBtn').addEventListener('click', () => {
        const exportCanvas = document.createElement('canvas');
        exportCanvas.width = 28;
        exportCanvas.height = 28;
        drawFloatPixelsToCanvas(state.denoisedPixels, exportCanvas);
        
        const a = document.createElement('a');
        a.download = `denoised_${state.selectedModel}_nf${state.noiseFactor}.png`;
        a.href = exportCanvas.toDataURL('image/png');
        a.click();
    });

    // 2. Download 3-Panel Strip (Composite with Title & Metrics HUD)
    document.getElementById('downloadComparisonBtn').addEventListener('click', () => {
        const composite = document.createElement('canvas');
        composite.width = 720;
        composite.height = 300;
        const cctx = composite.getContext('2d');

        // Background (Deep Velvet Maroon)
        cctx.fillStyle = '#1c050c';
        cctx.fillRect(0, 0, 720, 300);

        // Header Title
        cctx.fillStyle = '#ffffff';
        cctx.font = 'bold 16px Inter, sans-serif';
        cctx.fillText(`MNIST Image Denoising — ${MODEL_CONFIGS[state.selectedModel].name}`, 24, 34);

        const psnr = calculatePSNR(state.cleanPixels, state.denoisedPixels).toFixed(2);
        const ssim = calculateSSIM(state.cleanPixels, state.denoisedPixels).toFixed(4);
        cctx.fillStyle = '#fce7eb';
        cctx.font = '13px Inter, sans-serif';
        cctx.fillText(`Noise Factor: ${state.noiseFactor.toFixed(2)} | PSNR: ${psnr} dB | SSIM: ${ssim}`, 24, 56);

        // Subplots: Clean, Noisy, Denoised
        const panels = [
            { title: '1. Clean Target', pixels: state.cleanPixels, x: 24 },
            { title: '2. Noisy Input', pixels: state.noisyPixels, x: 260 },
            { title: '3. Denoised Output', pixels: state.denoisedPixels, x: 496 }
        ];

        panels.forEach(p => {
            cctx.fillStyle = '#ffffff';
            cctx.font = '700 12px Inter, sans-serif';
            cctx.fillText(p.title, p.x, 90);

            const temp = document.createElement('canvas');
            temp.width = 28;
            temp.height = 28;
            drawFloatPixelsToCanvas(p.pixels, temp);
            
            cctx.imageSmoothingEnabled = false;
            cctx.drawImage(temp, p.x, 102, 180, 180);
        });

        const a = document.createElement('a');
        a.download = `denoising_comparison_${state.selectedModel}.png`;
        a.href = composite.toDataURL('image/png');
        a.click();
    });
}

// ==========================================================================
// Benchmarks & Report
// ==========================================================================
function initBenchmarkTable() {
    const tbody = document.getElementById('benchmarkTableBody');
    tbody.innerHTML = '';

    BENCHMARK_DATA.forEach(row => {
        const tr = document.createElement('tr');
        if (row.id === 'denoising') tr.className = 'top-row';

        tr.innerHTML = `
            <td>
                <strong>${row.name}</strong>
                ${row.id === 'denoising' ? '<span class="badge status-badge" style="margin-left:6px">Best 🏆</span>' : ''}
            </td>
            <td class="mono">${row.params.toLocaleString()}</td>
            <td>${row.trainTime > 0 ? row.trainTime + 's' : '-'}</td>
            <td>${row.inferenceTime > 0 ? row.inferenceTime + 's' : '-'}</td>
            <td class="mono">${row.mse.toFixed(5)}</td>
            <td class="mono">${row.mae.toFixed(4)}</td>
            <td class="mono" style="font-weight:700; color:${row.id === 'denoising' ? '#ffffff' : 'inherit'}">${row.psnr.toFixed(2)}</td>
            <td class="mono" style="font-weight:700; color:${row.id === 'denoising' ? '#ffffff' : 'inherit'}">${row.ssim.toFixed(4)}</td>
            <td><span class="badge ${row.id === 'denoising' ? 'status-badge' : 'accent-badge'}">${row.rankSSIM}</span></td>
            <td>${row.observations}</td>
        `;
        tbody.appendChild(tr);
    });
}

function initReportQA() {
    const container = document.getElementById('qaAccordion');
    container.innerHTML = '';

    POST_LAB_QA.forEach(item => {
        const card = document.createElement('div');
        card.className = 'qa-card';
        card.innerHTML = `
            <h4>${item.q}</h4>
            <p>${item.a}</p>
        `;
        container.appendChild(card);
    });
}
