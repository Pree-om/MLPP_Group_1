"""face_recognition_system.py - load model, embed faces, compare, authenticate."""
import json
import os
import cv2
import numpy as np
import tensorflow as tf
from database import get_all_users
from face_detection import capture_frames, crop_face, detect_faces, draw_box
from utils import (MODEL_PATH, THRESH_PATH, WEIGHTS_PATH, accuracy,
                   contrastive_loss, create_shared_network, euclidean_distance)

_shared = None

def load_embedding_model():
    """Load trained Siamese model and return its shared CNN (128-d embedding extractor)."""
    global _shared
    if _shared is None:
        try:
            full = tf.keras.models.load_model(
                MODEL_PATH, safe_mode=False, compile=False,
                custom_objects={"euclidean_distance": euclidean_distance,
                                "contrastive_loss": contrastive_loss, "accuracy": accuracy})
            _shared = full.get_layer("shared_cnn")
        except Exception as e:                      # fallback: rebuild + load saved weights
            print("Full-model load failed, using saved weights instead:", type(e).__name__)
            _shared = create_shared_network()
            _shared.load_weights(WEIGHTS_PATH)
    return _shared

def get_embeddings(faces):
    """faces: array (k,112,92,1) -> (k,128)."""
    faces = np.asarray(faces, dtype="float32")
    if faces.ndim == 3:
        faces = np.expand_dims(faces, axis=0)
    return load_embedding_model().predict(faces, verbose=0)

def get_threshold(default=0.8896):
    """Load calculated threshold or fallback."""
    if os.path.exists(THRESH_PATH):
        try:
            with open(THRESH_PATH, "r") as f:
                return float(json.load(f)["threshold"])
        except Exception:
            pass
    return default

def verify(embedding, users, threshold):
    """Compare one embedding with every registered user (mean of the 3 closest references).
    Returns (name or None, best_distance, {name: distance})."""
    scores = {}
    for name, E in users:
        d = np.sort(np.linalg.norm(E - embedding, axis=1))
        scores[name] = float(d[:min(3, len(d))].mean())
    if not scores:
        return None, float("inf"), scores
    best = min(scores, key=scores.get)
    return (best if scores[best] < threshold else None), scores[best], scores

def verify_single_face(face_arr, threshold=None):
    """Verify a single preprocessed face array (112, 92, 1)."""
    users = get_all_users()
    if not users:
        return None, float("inf"), {}
    thr = get_threshold() if threshold is None else threshold
    emb = get_embeddings([face_arr])[0]
    name, dist, scores = verify(emb, users, thr)
    return name, dist, scores

def process_frame(frame, threshold=None):
    """Detect faces, authenticate each, and annotate the frame.
    Returns (annotated_frame, detections_list)."""
    users = get_all_users()
    thr = get_threshold() if threshold is None else threshold
    annotated = frame.copy()
    boxes = detect_faces(frame)
    detections = []

    for b in boxes:
        face = crop_face(frame, b)
        emb = get_embeddings([face])[0]
        if users:
            name, dist, scores = verify(emb, users, thr)
        else:
            name, dist, scores = None, float("inf"), {}

        is_auth = (name is not None)
        label = f"{name} ({dist:.2f})" if is_auth else f"Unknown ({dist:.2f})" if dist != float("inf") else "Unknown"
        color = (0, 200, 0) if is_auth else (0, 0, 220)  # Green for auth, Red for unknown
        annotated = draw_box(annotated, b, label, color=color)

        detections.append({
            "box": b,
            "face": face,
            "embedding": emb,
            "name": name,
            "authenticated": is_auth,
            "distance": dist,
            "scores": scores
        })

    return annotated, detections

def run_recognition(num_frames=1, threshold=None):
    """Capture frames from the webcam and authenticate every face found."""
    users = get_all_users()
    if not users:
        print("No registered users. Register someone first.")
        return
    thr = get_threshold() if threshold is None else threshold
    print(f"Decision threshold T = {thr:.4f}")
    for frame in capture_frames(num_frames, interval=1.0):
        annotated, detections = process_frame(frame, threshold=thr)
        if not detections:
            print("No face detected in frame - please face the camera.")
        for d in detections:
            if d["authenticated"]:
                print(f"AUTHENTICATED: {d['name']} (distance {d['distance']:.3f} < {thr:.3f})")
            else:
                print(f"UNKNOWN USER (closest distance {d['distance']:.3f} >= {thr:.3f})")
        cv2.imshow("Recognition", annotated)
        cv2.waitKey(1000)
    cv2.destroyAllWindows()