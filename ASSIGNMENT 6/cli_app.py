"""cli_app.py - terminal menu-driven interface."""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils import MODEL_PATH
from database import init_db, list_users, delete_user
from onboarding import register_user
from face_recognition_system import run_recognition, get_threshold

MENU = """
========== FACE RECOGNITION SYSTEM ==========
 1. Home
 2. Register New User
 3. Start Face Recognition
 4. View Registered Users
 5. Delete Registered User
 6. Exit Application
=============================================
"""

def home():
    print("\nSiamese Neural Network - Face Verification System")
    print("Model file :", "found" if os.path.exists(MODEL_PATH) else "NOT FOUND (train first)")
    print("Threshold  :", round(get_threshold(), 4))
    print("Users      :", len(list_users()))

def view_users():
    rows = list_users()
    if not rows:
        print("No registered users.")
        return
    print(f"\n{'ID':<6}{'Name':<24}{'Registered At':<24}{'Embeddings'}")
    print("-" * 65)
    for r in rows:
        print(f"{r[0]:<6}{r[1]:<24}{r[2]:<24}{r[3]}")

def main():
    init_db()
    while True:
        print(MENU)
        c = input("Enter choice (1-6): ").strip()
        if c == "1":
            home()
        elif c == "2":
            name = input("Enter name/ID: ").strip()
            if name:
                register_user(name)
        elif c == "3":
            try:
                n = int(input("Frames to check (e.g. 1): ") or 1)
            except ValueError:
                n = 1
            run_recognition(num_frames=n)
        elif c == "4":
            view_users()
        elif c == "5":
            n = input("Name to delete: ").strip()
            if n:
                print("Deleted." if delete_user(n) else "User not found.")
        elif c == "6":
            print("Goodbye.")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
