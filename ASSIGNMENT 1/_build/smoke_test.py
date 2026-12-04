"""Headless checks: portable artifacts load, features finite, predictions sane, no overfitting."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from core import ART, artifacts_present, engineer, load_bundle, predict  # noqa: E402

assert artifacts_present(), "portable artifacts missing — run the notebook first"

pipe, arch, w = load_bundle()
print("features:", len(pipe["feature_order"]), "| threshold:", pipe["decision_threshold"])
assert w["dense0_W"].shape[0] == len(pipe["feature_order"])

HIGH = dict(gender="Male", age=62, hypertension=1, heart_disease=1, smoking_history="former",
            bmi=33.5, HbA1c_level=7.4, blood_glucose_level=210)
LOW = dict(gender="Female", age=27, hypertension=0, heart_disease=0, smoking_history="never",
           bmi=23.0, HbA1c_level=5.1, blood_glucose_level=95)
EDGE = dict(gender="Other", age=1, hypertension=0, heart_disease=0, smoking_history="No Info",
            bmi=10.0, HbA1c_level=3.5, blood_glucose_level=50)

for name, case in [("high-risk", HIGH), ("low-risk", LOW), ("edge/min", EDGE)]:
    p, thr, fe = predict(case)
    assert 0.0 <= p <= 1.0
    assert np.isfinite(fe.select_dtypes("number").to_numpy()).all(), f"{name}: non-finite feature"
    print(f"{name:12s} p={p:.4f} thr={thr:.2f} -> {'Diabetic' if p >= thr else 'Non-diabetic'}")

assert predict(HIGH)[0] > predict(LOW)[0], "high-risk should score above low-risk"

# cross-check numpy predictor vs the Keras model, if TensorFlow is available
try:
    import joblib
    from tensorflow import keras
    m = keras.models.load_model(ART / "diabetes_mlp.keras")
    prep = joblib.load(ART / "preprocessor.joblib")
    for case in (HIGH, LOW, EDGE):
        row = pd.DataFrame([case])
        fe = engineer(row)
        kp = float(m.predict(prep.transform(fe).astype("float32"), verbose=0).ravel()[0])
        npp = predict(case)[0]
        assert abs(kp - npp) < 1e-4, f"numpy {npp} vs keras {kp}"
    print("numpy predictor matches the Keras model (max err < 1e-4)")
except ImportError:
    print("(TensorFlow not installed — skipped Keras cross-check)")

m = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
fm = m["final_mlp"]
print("\nfinal MLP @0.50 :", {k: fm["at_0.5"][k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")})
assert fm["at_0.5"]["accuracy"] > 0.90, "expected >90% accuracy"

cv = pd.read_csv(ART / "cross_validation.csv", index_col=0)
gap = cv.loc["MLP (Keras)", "overfit_gap"]
print(f"MLP CV train-val accuracy gap: {gap:.4f}")
assert abs(gap) < 0.02, "train/val gap too large — possible overfitting"

print("\nALL SMOKE CHECKS PASSED")
