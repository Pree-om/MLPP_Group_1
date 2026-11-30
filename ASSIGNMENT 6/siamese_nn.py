"""siamese_nn.py - build, train, evaluate and save the Siamese Neural Network."""
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, optimizers
from utils import (INPUT_SHAPE, DATASET_DIR, MODEL_PATH, WEIGHTS_PATH, THRESH_PATH,
                   get_data, create_pairs, create_shared_network,
                   euclidean_distance, contrastive_loss, accuracy)

def build_siamese(input_shape=INPUT_SHAPE):
    """Two inputs -> SAME shared CNN (shared weights) -> Euclidean distance."""
    shared = create_shared_network(input_shape)
    in_a = layers.Input(shape=input_shape, name="input_1")
    in_b = layers.Input(shape=input_shape, name="input_2")
    dist = layers.Lambda(euclidean_distance, output_shape=(1,), name="distance")(
        [shared(in_a), shared(in_b)])
    return models.Model([in_a, in_b], dist, name="siamese_network"), shared

def best_threshold(distances, labels):
    """Pick the distance threshold with the highest pair accuracy on validation data."""
    cands = np.linspace(distances.min(), distances.max(), 300)
    accs = [np.mean((distances < t) == (labels == 1)) for t in cands]
    return float(cands[int(np.argmax(accs))]), float(max(accs))

def plot_history(h):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h.history["loss"], label="train"); ax[0].plot(h.history["val_loss"], label="val")
    ax[0].set_title("Contrastive loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h.history["accuracy"], label="train"); ax[1].plot(h.history["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.show()

def train(epochs=10, batch_size=128, pairs_per_image=5):
    x_tr, y_tr, x_te, y_te, _ = get_data(DATASET_DIR)
    tr_pairs, tr_lab = create_pairs(x_tr, y_tr, pairs_per_image, seed=0)
    te_pairs, te_lab = create_pairs(x_te, y_te, pairs_per_image, seed=1)

    model, shared = build_siamese()
    model.compile(loss=contrastive_loss, optimizer=optimizers.Adam(), metrics=[accuracy])
    model.summary()

    hist = model.fit([tr_pairs[:, 0], tr_pairs[:, 1]], tr_lab,
                     batch_size=batch_size, epochs=epochs,
                     validation_data=([te_pairs[:, 0], te_pairs[:, 1]], te_lab))

    model.save(MODEL_PATH)                 # siamese_nn.h5 (required deliverable)
    shared.save_weights(WEIGHTS_PATH)      # backup used by the recognition module

    d = model.predict([te_pairs[:, 0], te_pairs[:, 1]], verbose=0).ravel()
    thr, acc = best_threshold(d, te_lab)
    json.dump({"threshold": thr, "val_accuracy": acc}, open(THRESH_PATH, "w"))
    print(f"\nSelected threshold = {thr:.4f}  (validation pair accuracy = {acc:.3f})")
    return model, shared, hist, (te_pairs, te_lab, d, thr)

if __name__ == "__main__":
    train()