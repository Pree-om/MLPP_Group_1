"""onboarding.py - register a new user from webcam images or uploaded images."""
import os
import cv2
import numpy as np
from database import add_user, init_db, user_exists
from face_detection import capture_frames, crop_face, detect_and_crop, detect_faces
from face_recognition_system import get_embeddings
from utils import REG_DIR, preprocess_face

def register_user_from_faces(name, face_arrays):
    """Register a user from a list of preprocessed face arrays (112, 92, 1)."""
    init_db()
    name = name.strip()
    if not name:
        return False, "Name cannot be empty."
    if user_exists(name):
        return False, f"User '{name}' is already registered."
    if len(face_arrays) < 1:
        return False, "No valid face images provided."

    folder = os.path.join(REG_DIR, name)
    os.makedirs(folder, exist_ok=True)
    for i, face in enumerate(face_arrays):
        save_img = (face.squeeze() * 255).astype("uint8")
        cv2.imwrite(os.path.join(folder, f"{i + 1}.png"), save_img)

    emb = get_embeddings(np.array(face_arrays))
    uid = add_user(name, emb)
    return True, f"User '{name}' registered successfully with {len(face_arrays)} reference embeddings (User ID: {uid})."

def register_user_from_frames(name, frames):
    """Register a user from a list of BGR/RGB image frames."""
    face_arrays = []
    for f in frames:
        face, box, count = detect_and_crop(f)
        if face is not None:
            face_arrays.append(face)
    if not face_arrays:
        return False, "No faces could be detected in the provided images."
    return register_user_from_faces(name, face_arrays)

def register_user(name, n_images=10):
    """Register a new user from live webcam frames."""
    init_db()
    name = name.strip()
    if not name:
        print("Name cannot be empty.")
        return False
    if user_exists(name):
        print(f"User '{name}' is already registered.")
        return False

    frames = capture_frames(n_images, interval=0.5)
    if not frames:
        print("Failed to capture frames from webcam.")
        return False
    ok, msg = register_user_from_frames(name, frames)
    print(msg)
    return ok