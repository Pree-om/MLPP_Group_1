"""
Pure prediction logic for the C301 diabetes app.

Runtime dependencies: numpy + pandas only. No TensorFlow, no pickle — the trained
MLP and the preprocessing are loaded from plain JSON / .npz produced by the notebook,
so the deployed app stays small and fast. Mirrors the notebook's engineer() exactly.
"""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"

RAW_NUMERIC = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
RAW_BINARY = ["hypertension", "heart_disease"]
RAW_CATEGORICAL = ["gender", "smoking_history"]
RAW_FEATURES = RAW_NUMERIC + RAW_BINARY + RAW_CATEGORICAL


def artifacts_present() -> bool:
    return all((ART / f).exists() for f in
               ("pipeline.json", "mlp_numpy.npz", "mlp_arch.json"))


@lru_cache(maxsize=1)
def load_bundle():
    pipe = json.loads((ART / "pipeline.json").read_text(encoding="utf-8"))
    arch = json.loads((ART / "mlp_arch.json").read_text(encoding="utf-8"))
    weights = {k: v for k, v in np.load(ART / "mlp_numpy.npz").items()}
    return pipe, arch, weights


def engineer(d: pd.DataFrame) -> pd.DataFrame:
    """Deterministic function of the 8 raw inputs — identical to the notebook."""
    d = d.copy()
    d["hba1c_diabetic"] = (d["HbA1c_level"] >= 6.5).astype(int)
    d["hba1c_prediabetic"] = ((d["HbA1c_level"] >= 5.7) & (d["HbA1c_level"] < 6.5)).astype(int)
    d["glucose_diabetic"] = (d["blood_glucose_level"] >= 200).astype(int)
    d["glucose_prediabetic"] = ((d["blood_glucose_level"] >= 140) & (d["blood_glucose_level"] < 200)).astype(int)
    d["hba1c_glucose"] = d["HbA1c_level"] * d["blood_glucose_level"] / 100.0
    d["bmi_obese"] = (d["bmi"] >= 30).astype(int)
    d["bmi_imputed_flag"] = (d["bmi"].sub(27.32).abs() < 0.01).astype(int)
    d["age_group"] = pd.cut(d["age"], bins=[-1, 13, 40, 60, 200], labels=False).astype(int)
    d["comorbidity_count"] = d["hypertension"] + d["heart_disease"] + d["bmi_obese"]
    return d


def _transform(fe: pd.DataFrame, pipe: dict) -> np.ndarray:
    """Reproduce the notebook's ColumnTransformer (scale + one-hot + passthrough)."""
    parts = []
    # numeric -> StandardScaler
    mean = np.asarray(pipe["scaler_mean"]); scale = np.asarray(pipe["scaler_scale"])
    parts.append((fe[pipe["eng_num"]].to_numpy(float) - mean) / scale)
    # categorical -> one-hot in the trained category order (unknown -> all zeros)
    for col, cats in zip(pipe["eng_cat"], pipe["ohe_categories"]):
        v = fe[col].astype(str).to_numpy()
        parts.append(np.stack([(v == str(c)).astype(float) for c in cats], axis=1))
    # binary flags -> passthrough
    parts.append(fe[pipe["eng_bin"]].to_numpy(float))
    return np.hstack(parts)


def _mlp_forward(x: np.ndarray, arch: list, w: dict) -> np.ndarray:
    a = x.astype(np.float64)
    for m in arch:
        if m["type"] == "dense":
            i = m["i"]
            a = a @ w[f"dense{i}_W"] + w[f"dense{i}_b"]
            if m["activation"] == "sigmoid":
                a = 1.0 / (1.0 + np.exp(-a))
        elif m["type"] == "batchnorm":
            j = m["i"]
            a = (a - w[f"bn{j}_mean"]) / np.sqrt(w[f"bn{j}_var"] + m["epsilon"])
            a = a * w[f"bn{j}_gamma"] + w[f"bn{j}_beta"]
        elif m["type"] == "activation":
            if m["fn"] == "relu":
                a = np.maximum(a, 0.0)
            elif m["fn"] == "tanh":
                a = np.tanh(a)
    return a.ravel()


def predict(raw: dict):
    """raw: dict with the 8 RAW_FEATURES. Returns (probability, threshold, engineered_frame)."""
    pipe, arch, w = load_bundle()
    row = pd.DataFrame([{
        "gender": str(raw["gender"]),
        "age": float(raw["age"]),
        "hypertension": int(raw["hypertension"]),
        "heart_disease": int(raw["heart_disease"]),
        "smoking_history": str(raw["smoking_history"]),
        "bmi": float(raw["bmi"]),
        "HbA1c_level": float(raw["HbA1c_level"]),
        "blood_glucose_level": float(raw["blood_glucose_level"]),
    }])
    fe = engineer(row)
    x = _transform(fe, pipe)
    p = float(_mlp_forward(x, arch, w)[0])
    return p, float(pipe["decision_threshold"]), fe
