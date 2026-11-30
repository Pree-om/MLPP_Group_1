"""utils.py - dataset loading, preprocessing, pair generation, CNN, distance & loss."""
import os, random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# ---------- paths / constants ----------
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR  = os.path.join(BASE_DIR, "dataset", "att_faces")
REG_DIR      = os.path.join(BASE_DIR, "registered_users")
MODEL_PATH   = os.path.join(BASE_DIR, "models", "siamese_nn.h5")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "shared_cnn.weights.h5")
THRESH_PATH  = os.path.join(BASE_DIR, "models", "threshold.json")
DB_PATH      = os.path.join(BASE_DIR, "registered_users", "users.db")
IMG_H, IMG_W = 112, 92
INPUT_SHAPE  = (IMG_H, IMG_W, 1)


# ---------- preprocessing ----------
def preprocess_face(gray):
    """uint8 grayscale image (any size) -> float32 array (112, 92, 1) in [0, 1]."""
    gray = cv2.resize(gray, (IMG_W, IMG_H))
    gray = cv2.equalizeHist(gray)          # reduces lighting differences (webcam vs dataset)
    return (gray.astype("float32") / 255.0).reshape(IMG_H, IMG_W, 1)

img_to_array = preprocess_face             # name suggested in the assignment

def load_img(path):
    """Read an image from disk as grayscale uint8."""
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

def get_data(dataset_dir=DATASET_DIR, num_train_ids=32):
    """Load AT&T faces. First `num_train_ids` people -> train, rest -> test (split by identity).
    Returns x_train, y_train, x_test, y_test, people_names."""
    num = lambda s: int("".join(c for c in s if c.isdigit()) or 0)
    people = sorted([d for d in os.listdir(dataset_dir)
                     if os.path.isdir(os.path.join(dataset_dir, d))], key=num)
    X, y = [], []
    for label, p in enumerate(people):
        folder = os.path.join(dataset_dir, p)
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".pgm", ".png", ".jpg", ".jpeg")):
                img = load_img(os.path.join(folder, f))
                if img is not None:
                    X.append(preprocess_face(img)); y.append(label)
    X, y = np.array(X, dtype="float32"), np.array(y)
    tr = y < num_train_ids
    return X[tr], y[tr], X[~tr], y[~tr], people


# ---------- pair generation ----------
def create_pairs(x, y, pairs_per_image=5, seed=0, return_ids=False):
    """Balanced positive (label 1) and negative (label 0) pairs, shuffled.
    For every image: `pairs_per_image` positives (same person) + the same number of negatives."""
    rng = random.Random(seed)
    classes = np.unique(y)
    idx = {c: np.where(y == c)[0] for c in classes}
    pairs, labels, ids = [], [], []
    for c in classes:
        for i in idx[c]:
            for _ in range(pairs_per_image):
                j = rng.choice([k for k in idx[c] if k != i])           # positive
                pairs.append([x[i], x[j]]); labels.append(1.0); ids.append((y[i], y[j]))
                c2 = rng.choice([k for k in classes if k != c])          # negative
                j = rng.choice(idx[c2])
                pairs.append([x[i], x[j]]); labels.append(0.0); ids.append((y[i], y[j]))
    order = list(range(len(pairs))); rng.shuffle(order)
    pairs  = np.array(pairs, dtype="float32")[order]
    labels = np.array(labels, dtype="float32")[order]
    ids    = np.array(ids)[order]
    return (pairs, labels, ids) if return_ids else (pairs, labels)


# ---------- visualisation ----------
def show_samples(x, y, n=10, title="Pre-processed images"):
    plt.figure(figsize=(1.6 * n, 2.2))
    for i, k in enumerate(np.linspace(0, len(x) - 1, n).astype(int)):
        plt.subplot(1, n, i + 1); plt.imshow(x[k].squeeze(), cmap="gray")
        plt.title(f"ID {y[k]}", fontsize=8); plt.axis("off")
    plt.suptitle(title); plt.show()

def show_pairs(pairs, labels, n=5):
    """Show n positive and n negative pairs."""
    pos = np.where(labels == 1)[0][:n]; neg = np.where(labels == 0)[0][:n]
    fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5))
    for row, (group, name) in enumerate([(pos, "Positive (1)"), (neg, "Negative (0)")]):
        for col, k in enumerate(group):
            ax[row, col].imshow(np.hstack([pairs[k, 0].squeeze(), pairs[k, 1].squeeze()]), cmap="gray")
            ax[row, col].set_title(name, fontsize=9); ax[row, col].axis("off")
    plt.tight_layout(); plt.show()


# ---------- model parts ----------
def create_shared_network(input_shape=INPUT_SHAPE):
    """Shared CNN feature extractor -> 128-d embedding."""
    return models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dense(128, activation="sigmoid"),
    ], name="shared_cnn")

def euclidean_distance(vects):
    a, b = vects
    s = tf.reduce_sum(tf.square(a - b), axis=1, keepdims=True)
    return tf.sqrt(tf.maximum(s, 1e-7))

def contrastive_loss(y_true, y_pred, margin=1.0):
    """y_true: 1 = same person, 0 = different. y_pred: Euclidean distance."""
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    d = tf.reshape(y_pred, [-1])
    return tf.reduce_mean(y_true * tf.square(d) + (1 - y_true) * tf.square(tf.maximum(margin - d, 0.0)))

def accuracy(y_true, y_pred, threshold=0.5):
    """Pair is predicted 'same' when distance < threshold."""
    y_true = tf.reshape(tf.cast(y_true, tf.float32), [-1])
    d = tf.reshape(y_pred, [-1])
    return tf.reduce_mean(tf.cast(tf.equal(y_true, tf.cast(d < threshold, tf.float32)), tf.float32))