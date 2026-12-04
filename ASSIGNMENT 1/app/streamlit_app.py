"""
C301 · Diabetes Risk Screener  —  Streamlit deployment for Lab Assignment 01
"Doctors can move aside — the engineers will take it from here."

Run:  streamlit run app/streamlit_app.py
Loads the artifacts produced by Diabetes_MLP_Lab1_C301.ipynb (folder: artifacts/).
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
ART = ROOT / "artifacts"
ASSETS = APP_DIR / "assets"
PLOTS = ART / "plots"

sys.path.insert(0, str(APP_DIR))
from core import artifacts_present, predict  # noqa: E402

TEAM = [
    ("Madhusikta Tanaya Singh", "2341019496", 45),
    ("Pree Om Priyadarshi Kamila", "2341011004", 10),
    ("P Om Prakash", "2341015006", 23),
    ("Aditya Hrudaya Samal", "2341019295", 41),
]

st.set_page_config(page_title="C301 · Diabetes Screener", page_icon="🩺", layout="wide")


@st.cache_data(show_spinner=False)
def load_json(name):
    p = ART / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# --------------------------------------------------------------------------- #
#  Header                                                                     #
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div style="padding:1.1rem 1.4rem;border-radius:16px;
        background:linear-gradient(120deg,#0f172a,#1e3a8a);color:#e2e8f0">
      <h1 style="margin:0;color:#fff">🩺➡️🤖 Doctors can move aside —
      the <span style="color:#38bdf8">engineers</span> will take it from here.</h1>
      <p style="margin:.4rem 0 0;font-size:1.02rem">
      A Multilayer Perceptron that screens for diabetes from 8 clinical & demographic inputs.
      Built by <b>Group C301</b> for CSE 4192 · Lab Assignment 01.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("Team: " + "  ·  ".join(f"{n} ({r})" for n, r, _ in TEAM))

if not artifacts_present():
    st.error(
        "Trained artifacts not found in `artifacts/`.\n\n"
        "Run **Diabetes_MLP_Lab1_C301.ipynb** top-to-bottom first (~15 min on Colab), "
        "then copy its `artifacts/` folder next to this app."
    )
    st.stop()

tab_predict, tab_learn, tab_arch, tab_eval, tab_memes = st.tabs(
    ["🔮 Predict", "🧠 Learn the model", "🏗️ Architecture", "📊 Evaluation", "😂 Meme wall"]
)

SMOKING = ["never", "No Info", "former", "current", "not current", "ever"]
GENDER = ["Female", "Male", "Other"]

# --------------------------------------------------------------------------- #
#  TAB 1 — Predict                                                            #
# --------------------------------------------------------------------------- #
with tab_predict:
    DEFAULTS = dict(gender="Female", age=45, hypertension=0, heart_disease=0,
                    smoking_history="never", bmi=27.0, HbA1c_level=5.6, blood_glucose_level=130)
    HIGH_RISK = dict(gender="Male", age=62, hypertension=1, heart_disease=1,
                     smoking_history="former", bmi=33.5, HbA1c_level=7.4, blood_glucose_level=210)
    LOW_RISK = dict(gender="Female", age=27, hypertension=0, heart_disease=0,
                    smoking_history="never", bmi=23.0, HbA1c_level=5.1, blood_glucose_level=95)
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

    c1, c2 = st.columns([1.05, 1])
    with c1:
        st.subheader("New patient data")
        d1, d2, d3 = st.columns(3)
        if d1.button("🎲 High-risk example", width="stretch"):
            st.session_state.update(HIGH_RISK); st.rerun()
        if d2.button("🍏 Low-risk example", width="stretch"):
            st.session_state.update(LOW_RISK); st.rerun()
        if d3.button("↺ Reset", width="stretch"):
            st.session_state.update(DEFAULTS); st.rerun()

        with st.form("patient"):
            a, b = st.columns(2)
            gender = a.selectbox("Gender", GENDER, key="gender")
            age = b.number_input("Age (years)", 1, 100, step=1, key="age")
            smoking = a.selectbox("Smoking history", SMOKING, key="smoking_history")
            bmi = b.number_input("BMI (kg/m²)", 10.0, 70.0, step=0.1, key="bmi")
            hba1c = a.number_input("HbA1c level (%)", 3.0, 9.5, step=0.1, key="HbA1c_level")
            glucose = b.number_input("Blood glucose (mg/dL)", 50, 400, step=1, key="blood_glucose_level")
            htn = a.checkbox("Hypertension", value=bool(st.session_state["hypertension"]))
            hd = b.checkbox("Heart disease", value=bool(st.session_state["heart_disease"]))
            st.caption("HbA1c ≥ 6.5% or blood glucose ≥ 200 mg/dL are the clinical diabetes "
                       "thresholds — the model has learned these too.")
            submitted = st.form_submit_button("🔮 Predict", width="stretch")

    raw = dict(gender=gender, age=age, hypertension=int(htn), heart_disease=int(hd),
               smoking_history=smoking, bmi=bmi, HbA1c_level=hba1c, blood_glucose_level=glucose)

    with c2:
        st.subheader("Model output")
        if submitted:
            try:
                p, thr, fe = predict(raw)
                pct = p * 100
                hit = p >= thr
                verdict = "DIABETIC — refer for a confirmatory blood test" if hit \
                    else "NON-DIABETIC — screening negative"
                colour = "#ef4444" if hit else "#22c55e"
                st.markdown(
                    f"""<div style="border:2px solid {colour};border-radius:14px;padding:1rem 1.2rem">
                    <div style="font-size:.85rem;color:#64748b">PREDICTION</div>
                    <div style="font-size:1.4rem;font-weight:700;color:{colour}">{verdict}</div>
                    <div style="font-size:2.6rem;font-weight:800;margin-top:.3rem">{pct:.2f}%</div>
                    <div style="color:#64748b">estimated probability of diabetes ·
                    decision threshold {thr:.2f} (tuned for recall)</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
                st.progress(min(max(p, 0.0), 1.0))
                if 0.30 <= p <= 0.70:
                    st.info("🤔 Borderline — small input changes flip this. Exactly where a real "
                            "clinician and a lab test matter most.")
                with st.expander("Engineered features the model received (pre-scaling)"):
                    show = fe.T.rename(columns={fe.index[0]: "value"}).copy()
                    show["value"] = show["value"].astype(str)
                    st.table(show)
                st.warning("⚕️ Not medical advice. Coursework model; HbA1c & glucose are themselves "
                           "diagnostic, so this reflects an easy labelling task. See *Learn the model*.")
            except Exception as e:  # noqa: BLE001
                st.exception(e)
        else:
            st.info("Fill in the form and hit **Predict**.")

    st.divider()
    st.image(str(ASSETS / "meme_doctors_aside.png"), width=430, caption="the C301 mission statement")

# --------------------------------------------------------------------------- #
#  TAB 2 — Learn                                                              #
# --------------------------------------------------------------------------- #
with tab_learn:
    st.subheader("🧠 How this thing works (no jargon left un-explained)")
    st.markdown(
        """
**The problem.** From 8 numbers about a patient, output one number in [0, 1] — the probability of
diabetes. Above the decision threshold → *diabetic*. This is **binary classification**.

**Why a Multilayer Perceptron (MLP)?** It's the simplest neural network: stacked layers of neurons,
each computing `activation(weights · inputs + bias)`. Stack two with a **non-linear** activation
(ReLU) and the network can bend the input space to separate diabetic from non-diabetic patients —
patterns a straight-line model would miss.

**The full pipeline (identical in the notebook and this app):**

| Step | What happens | Why |
|---|---|---|
| 1. De-duplicate | drop ~3.9k identical rows | stops the same record landing in train *and* test |
| 2. Feature engineering | clinical-threshold flags, an HbA1c×glucose interaction, BMI/age bands, a comorbidity count | give the network hints it would otherwise need lots of data to learn |
| 3. Encode + scale | one-hot `gender`/`smoking`; `StandardScaler` on continuous features | gradient descent converges far faster with same-scale inputs |
| 4. MLP forward pass | Dense → BatchNorm → ReLU → Dropout, ×2, then Dense → Sigmoid | produces the probability |
| 5. Threshold | compare to a tuned cut-off (not 0.5) | a missed diabetic is worse than a false alarm |

**How it learned.** *Forward propagation*: features flow through the layers to a predicted
probability. *Loss*: **binary cross-entropy** scores how wrong it is. *Backpropagation*: the chain
rule pushes that error backwards into a **gradient** for every weight and bias. *Adam*: nudges each
weight down its gradient. Repeat over mini-batches for many epochs; **early stopping** keeps the best
version.

**Why not just accuracy?** Only ~8.5% of patients are diabetic, so "always predict healthy" already
scores ~91.5%. And a **false negative** (missed diabetic) is worse than a **false positive**. So we
watch **recall**, **precision**, **F1** and **ROC-AUC** — see the Evaluation tab.

**Is 97% real?** Yes — but honest about *why*: `HbA1c` and `blood glucose` are part of how diabetes
is *diagnosed*, so this is an easy labelling task, not future-risk prediction from lifestyle alone.
        """
    )
    cfg = load_json("feature_config.json")
    st.markdown(f"**Decision threshold in use:** `{cfg['decision_threshold']:.2f}`  ·  "
                f"**Model features after encoding:** `{len(cfg['feature_order'])}`")
    with st.expander("Engineered feature list & input ranges"):
        st.json({"feature_order": cfg["feature_order"], "input_ranges": cfg["input_ranges"],
                 "categories": cfg["categories"]})

# --------------------------------------------------------------------------- #
#  TAB 3 — Architecture                                                       #
# --------------------------------------------------------------------------- #
with tab_arch:
    st.subheader("🏗️ Final MLP architecture")
    metrics = load_json("metrics.json")
    best_hp = (metrics or {}).get("best_hyperparameters", {})
    st.markdown(
        """
```
Input  (encoded + scaled features)
   │
   ▼  Dense(u₁) → BatchNorm → activation → Dropout(p)
   ▼  Dense(u₂) → BatchNorm → activation → Dropout(p)   (× n_layers)
   │
   ▼  Dense(1) → Sigmoid   →   P(diabetes) ∈ [0, 1]
```
        """
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Best hyperparameters (KerasTuner · RandomSearch · 12 trials · objective val-AUC)**")
        if best_hp:
            st.table(pd.DataFrame({"value": best_hp}).astype(str))
    with c2:
        st.markdown("**Design rationale**")
        st.markdown(
            "- Baseline: 2 hidden layers (64→32); the tuned final model uses 3 (32→64→16) — "
            "~4.4k parameters, small enough that 67k rows never overfit it\n"
            "- ReLU hidden · Sigmoid output (a probability)\n"
            "- Dropout + L2 + BatchNorm + EarlyStopping → regularisation\n"
            "- Adam · binary cross-entropy · no loss re-weighting: the 11:1 imbalance is handled by "
            "moving the decision threshold to 0.40\n"
            "- Wider/deeper nets were searched and gave **no** meaningful gain in val-AUC"
        )
    summ = ART / "model_summary.txt"
    if summ.exists():
        with st.expander("Keras `model.summary()`", expanded=True):
            st.code(summ.read_text(encoding="utf-8"), language="text")

# --------------------------------------------------------------------------- #
#  TAB 4 — Evaluation                                                         #
# --------------------------------------------------------------------------- #
with tab_eval:
    st.subheader("📊 Evaluation on the held-out test set")
    metrics = load_json("metrics.json")

    comp_csv = ART / "model_comparison.csv"
    if comp_csv.exists():
        comp = pd.read_csv(comp_csv, index_col=0)
        st.markdown("**Model comparison** (sorted by ROC-AUC)")
        st.dataframe(
            comp.sort_values("roc_auc", ascending=False)
                .style.background_gradient(cmap="Greens", subset=["accuracy", "recall", "roc_auc", "f1"])
                .format("{:.3f}"),
            width="stretch",
        )

    if metrics:
        fm = metrics["final_mlp"]
        a, b, c, d = st.columns(4)
        a.metric("Test accuracy @0.50", f"{fm['at_0.5']['accuracy']:.3f}")
        b.metric("Test ROC-AUC", f"{fm['at_0.5']['roc_auc']:.3f}")
        c.metric("Recall (tuned thr)", f"{fm['at_tuned']['recall']:.3f}")
        d.metric("F1 (tuned thr)", f"{fm['at_tuned']['f1']:.3f}")
        cm = fm["at_tuned"]["confusion_matrix"]
        st.markdown(
            f"Confusion matrix @ threshold {fm['tuned_threshold']:.2f} — "
            f"TN {cm[0][0]} · FP {cm[0][1]} · **FN {cm[1][0]}** · TP {cm[1][1]}. "
            f"A 'predict everyone healthy' baseline would already score "
            f"~{100 * metrics['class_distribution']['test'].get('0', 0) / sum(metrics['class_distribution']['test'].values()):.1f}% accuracy — "
            f"which is why we report recall / F1 / AUC too."
        )

    cv_csv = ART / "cross_validation.csv"
    if cv_csv.exists():
        cv = pd.read_csv(cv_csv, index_col=0)
        st.markdown("**5-fold stratified cross-validation — the overfitting check**")
        st.dataframe(cv.style.format("{:.4f}"), width="stretch")
        if "overfit_gap" in cv.columns and "MLP (Keras)" in cv.index:
            st.success(f"MLP train − validation accuracy gap over 5 folds: "
                       f"**{cv.loc['MLP (Keras)', 'overfit_gap']:.4f}** → no overfitting.")

    plot_grid = [
        ("cv_overfitting.png", "5-fold CV: train vs validation accuracy"),
        ("final_learning_curves.png", "Final MLP — loss & AUC vs epoch"),
        ("roc_pr_curves.png", "ROC & Precision–Recall curves (all models)"),
        ("final_confusion_matrix.png", "Final MLP confusion matrix @ tuned threshold"),
        ("eda_correlation.png", "Feature correlation matrix"),
        ("eda_bivariate.png", "Numeric features by class"),
    ]
    cols = st.columns(2)
    for i, (fname, cap) in enumerate(plot_grid):
        fp = PLOTS / fname
        if fp.exists():
            cols[i % 2].image(str(fp), caption=cap, width="stretch")

    pi = load_json("permutation_importance.json")
    if pi:
        st.markdown("**Permutation importance on the final MLP** (drop in test ROC-AUC when a "
                    "feature is shuffled)")
        st.bar_chart(pd.Series(pi).sort_values(ascending=False).head(12))

# --------------------------------------------------------------------------- #
#  TAB 5 — Memes                                                              #
# --------------------------------------------------------------------------- #
with tab_memes:
    st.subheader("😂 The C301 meme wall")
    st.caption("Every meme below encodes a real lesson from the assignment. Mostly.")
    memes = sorted(ASSETS.glob("meme_*.png"))
    cols = st.columns(2)
    for i, m in enumerate(memes):
        cols[i % 2].image(str(m), width="stretch")
    st.balloons()

st.divider()
st.dataframe(pd.DataFrame(TEAM, columns=["Group member", "Regd. No.", "Sl. No."]),
             hide_index=True, width="stretch")
st.caption("© Group C301 · CSE 4192 Machine Learning Projects with Python · Keras MLP · Not for clinical use.")
