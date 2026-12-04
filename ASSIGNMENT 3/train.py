"""
Cats vs Dogs - Transfer Learning Pipeline
Deep Learning Laboratory - Lab Assignment 03
Reference implementation (TensorFlow / Keras)
"""
import os, time, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, applications
from tensorflow.keras.preprocessing import image_dataset_from_directory
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc, precision_score, recall_score, f1_score)

# ----------------------------------------------------------------------
# 1. Configuration
# ----------------------------------------------------------------------
IMG_SIZE   = (128, 128)
BATCH_SIZE = 32
SEED       = 42
EPOCHS_FE = 10       # feature-extraction epochs
EPOCHS_FT = 10       # fine-tuning epochs
DATA_DIR   = "cats_and_dogs"          # contains train/ and test/
AUTOTUNE   = tf.data.AUTOTUNE

# ----------------------------------------------------------------------
# 2. Data loading (test set is held out, never used for tuning)
# ----------------------------------------------------------------------
train_ds = image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"), labels="inferred", label_mode="binary",
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED,
    validation_split=0.2, subset="training")
val_ds = image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"), labels="inferred", label_mode="binary",
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED,
    validation_split=0.2, subset="validation")
test_ds = image_dataset_from_directory(
    os.path.join(DATA_DIR, "test"), labels="inferred", label_mode="binary",
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False)

class_names = train_ds.class_names
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

# ----------------------------------------------------------------------
# 3. Augmentation + per-model preprocessing
# ----------------------------------------------------------------------
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.12),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.1, 0.1),
], name="augmentation")

BACKBONES = {
    "VGG16":          (applications.VGG16,          applications.vgg16.preprocess_input),
    "ResNet50":       (applications.ResNet50,       applications.resnet.preprocess_input),
    "MobileNetV2":    (applications.MobileNetV2,    applications.mobilenet_v2.preprocess_input),
    "EfficientNetB0": (applications.EfficientNetB0, applications.efficientnet.preprocess_input),
    "Xception":       (applications.Xception,       applications.xception.preprocess_input),
}

# ----------------------------------------------------------------------
# 4. Model builder (frozen base + new head)
# ----------------------------------------------------------------------
def build_model(name, dropout=0.3, dense_units=128):
    net_fn, preprocess = BACKBONES[name]
    base = net_fn(include_top=False, weights="imagenet",
                  input_shape=IMG_SIZE + (3,))
    base.trainable = False
    inp = layers.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inp)
    x = preprocess(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    model = models.Model(inp, out, name=name)
    return model, base

# ----------------------------------------------------------------------
# 5. Two-stage training: feature extraction, then fine-tuning
# ----------------------------------------------------------------------
def train_model(name, unfreeze_last=30, lr_fe=1e-3, lr_ft=1e-5):
    model, base = build_model(name)
    es = callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                 restore_best_weights=True)
    model.compile(optimizer=optimizers.Adam(lr_fe),
                  loss="binary_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=EPOCHS_FE, callbacks=[es], verbose=2)

    # --- fine-tuning: unfreeze the deepest layers only ---
    base.trainable = True
    for layer in base.layers[:-unfreeze_last]:
        layer.trainable = False
    model.compile(optimizer=optimizers.Adam(lr_ft),
                  loss="binary_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=EPOCHS_FT, callbacks=[es], verbose=2)
    train_time = time.time() - t0
    return model, (h1, h2), train_time

# ----------------------------------------------------------------------
# 6. Evaluation
# ----------------------------------------------------------------------
def evaluate(model):
    y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel()
    y_prob = model.predict(test_ds).ravel()
    y_pred = (y_prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "acc": float((y_pred == y_true).mean()),
        "prec": precision_score(y_true, y_pred),
        "rec": recall_score(y_true, y_pred),
        "f1":   f1_score(y_true, y_pred),
        "auc": auc(fpr, tpr),
        "cm":   confusion_matrix(y_true, y_pred),
        "report": classification_report(y_true, y_pred, target_names=class_names),
    }

# ----------------------------------------------------------------------
# 7. Run the controlled comparison over all five backbones
# ----------------------------------------------------------------------
results = {}
for name in BACKBONES:
    model, hist, t = train_model(name)
    metrics = evaluate(model)
    metrics["train_time"] = t
    metrics["params"] = model.count_params()
    results[name] = metrics
    model.save(f"model_{name}.keras")
    print(f"{name}: acc={metrics['acc']:.3f} auc={metrics['auc']:.3f} "
          f"time={t:.0f}s params={metrics['params']:,}")

# ----------------------------------------------------------------------
# 8. Deployment (Streamlit) - app.py
# ----------------------------------------------------------------------
STREAMLIT_APP = r'''
import streamlit as st, numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="Cat vs Dog Classifier", layout="centered")
st.title("Cat vs Dog Image Classifier")
model = tf.keras.models.load_model("model_EfficientNetB0.keras")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded image", width="stretch")
    x = np.array(img.resize((128, 128)))[None, ...].astype("float32")
    p = float(model.predict(x).ravel()[0])
    label = "Dog" if p >= 0.5 else "Cat"
    conf = p if p >= 0.5 else 1 - p
    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {conf*100:.2f}%")
'''
with open("app.py", "w") as f:
    f.write(STREAMLIT_APP)
# Launch with: streamlit run app.py
