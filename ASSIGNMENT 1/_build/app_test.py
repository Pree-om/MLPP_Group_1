"""Render the Streamlit app headlessly with AppTest and assert no exceptions."""
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"

at = AppTest.from_file(str(APP), default_timeout=120)
at.run()
assert not at.exception, f"initial render raised: {at.exception}"
print("initial render OK  | tabs:", [t.label for t in at.tabs] if hasattr(at, "tabs") else "n/a")

# click the high-risk example button, then predict
def click(label):
    for b in at.button:
        if label in b.label:
            b.click(); return True
    return False

assert click("High-risk"), "high-risk button not found"
at.run()
assert not at.exception, f"after high-risk click: {at.exception}"

# submit the prediction form
for fb in at.button:
    if "Predict" in fb.label:
        fb.click()
at.run()
assert not at.exception, f"after predict: {at.exception}"

md_text = " ".join(m.value for m in at.markdown)
assert "%" in md_text
print("prediction render OK")
print("ALL APP TESTS PASSED")
