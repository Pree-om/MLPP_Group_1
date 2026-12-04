"""Gradio app: IMDb movie-review sentiment with the best saved RNN model.

Expects best_imdb_sentiment_model.keras (written by the notebook) next to this file.
Run:  python app.py
"""
import os
import re

import gradio as gr
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB_SIZE = 10000          # must match the notebook
MAX_LEN = 100
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_imdb_sentiment_model.keras")

model = tf.keras.models.load_model(MODEL_PATH)
word_index = imdb.get_word_index()


def encode_review(text):
    """Same encoding as keras.datasets.imdb: word rank + 3, 2 = <UNK>, padded/truncated at the end."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    ids = []
    for w in words:
        idx = word_index.get(w)
        ids.append(idx + 3 if idx is not None and idx + 3 < VOCAB_SIZE else 2)
    return pad_sequences([ids], maxlen=MAX_LEN, padding="post", truncating="post")


def predict(review):
    if not review or not review.strip():
        return "—", "—"
    p = float(model.predict(encode_review(review), verbose=0)[0][0])
    label = "Positive" if p >= 0.5 else "Negative"
    conf = p if p >= 0.5 else 1 - p
    return label, f"{conf * 100:.2f}%"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=6, placeholder="Enter a movie review here..."),
    outputs=[gr.Textbox(label="Sentiment"), gr.Textbox(label="Confidence")],
    title="IMDb Movie Review Sentiment Classifier",
    description="Enter a movie review to predict whether it is Positive or Negative.",
    examples=[
        ["This movie was fantastic. I really enjoyed every moment of it."],
        ["This movie was boring, disappointing and poorly made."],
    ],
)

if __name__ == "__main__":
    demo.launch()
