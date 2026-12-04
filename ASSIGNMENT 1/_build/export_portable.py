"""
Export the trained pipeline to a TensorFlow-free, pickle-free form so the deployed
Streamlit app only needs numpy + pandas.

Produces:
  artifacts/pipeline.json   — preprocessing params (scaler stats, one-hot categories, feature order)
  artifacts/mlp_numpy.npz   — the MLP weights (Dense + BatchNorm) as plain arrays
"""
import json
from pathlib import Path

import numpy as np
import joblib
from tensorflow import keras

ART = Path(__file__).resolve().parents[1] / "artifacts"

cfg = json.loads((ART / "feature_config.json").read_text(encoding="utf-8"))
pre = joblib.load(ART / "preprocessor.joblib")
model = keras.models.load_model(ART / "diabetes_mlp.keras")

# ---- preprocessing params -------------------------------------------------
num_tf = pre.named_transformers_["num"]        # StandardScaler
ohe = pre.named_transformers_["cat"]           # OneHotEncoder
eng_num = list(pre.transformers_[0][2])
eng_cat = list(pre.transformers_[1][2])
eng_bin = list(pre.transformers_[2][2])

pipeline = {
    "eng_num": eng_num,
    "eng_cat": eng_cat,
    "eng_bin": eng_bin,
    "scaler_mean": num_tf.mean_.tolist(),
    "scaler_scale": num_tf.scale_.tolist(),
    "ohe_categories": [c.tolist() for c in ohe.categories_],
    "feature_order": list(pre.get_feature_names_out()),
    "decision_threshold": cfg["decision_threshold"],
    "input_ranges": cfg["input_ranges"],
    "categories": cfg["categories"],
}
(ART / "pipeline.json").write_text(json.dumps(pipeline, indent=2), encoding="utf-8")
print("wrote pipeline.json |", len(pipeline["feature_order"]), "features")

# ---- MLP weights --------------------------------------------------------
# architecture: repeated [Dense -> BatchNorm -> Activation -> Dropout], then Dense(1, sigmoid)
arrays, layers_meta = {}, []
idx = 0
for lyr in model.layers:
    cls = lyr.__class__.__name__
    w = lyr.get_weights()
    if cls == "Dense":
        arrays[f"dense{idx}_W"], arrays[f"dense{idx}_b"] = w[0], w[1]
        layers_meta.append({"type": "dense", "i": idx,
                            "units": int(w[1].shape[0]),
                            "activation": keras.activations.serialize(lyr.activation)})
        idx += 1
    elif cls == "BatchNormalization":
        gamma, beta, mean, var = w
        j = idx - 1
        arrays[f"bn{j}_gamma"], arrays[f"bn{j}_beta"] = gamma, beta
        arrays[f"bn{j}_mean"], arrays[f"bn{j}_var"] = mean, var
        layers_meta.append({"type": "batchnorm", "i": j, "epsilon": float(lyr.epsilon)})
    elif cls == "Activation":
        layers_meta.append({"type": "activation", "i": idx - 1,
                            "fn": keras.activations.serialize(lyr.activation)})
    # Dropout / InputLayer -> identity at inference, skip

np.savez(ART / "mlp_numpy.npz", **arrays)
(ART / "mlp_arch.json").write_text(json.dumps(layers_meta, indent=2), encoding="utf-8")
print("wrote mlp_numpy.npz + mlp_arch.json |", [m["type"] for m in layers_meta])

# ---- self-check: numpy forward pass must match Keras ----
def np_forward(x):
    a = x.astype(np.float64)
    for m in layers_meta:
        if m["type"] == "dense":
            i = m["i"]
            a = a @ arrays[f"dense{i}_W"] + arrays[f"dense{i}_b"]
            if m["activation"] == "sigmoid":
                a = 1 / (1 + np.exp(-a))
        elif m["type"] == "batchnorm":
            j = m["i"]
            a = (a - arrays[f"bn{j}_mean"]) / np.sqrt(arrays[f"bn{j}_var"] + m["epsilon"])
            a = a * arrays[f"bn{j}_gamma"] + arrays[f"bn{j}_beta"]
        elif m["type"] == "activation":
            if m["fn"] == "relu":
                a = np.maximum(a, 0.0)
            elif m["fn"] == "tanh":
                a = np.tanh(a)
    return a.ravel()

rng = np.random.default_rng(0)
xt = rng.standard_normal((200, len(pipeline["feature_order"]))).astype("float32")
keras_out = model.predict(xt, verbose=0).ravel()
np_out = np_forward(xt)
max_err = float(np.max(np.abs(keras_out - np_out)))
print(f"max |keras - numpy| over 200 random inputs = {max_err:.2e}")
assert max_err < 1e-4, "numpy forward pass does not match Keras"
print("OK - portable export matches the Keras model")
