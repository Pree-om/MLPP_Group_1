"""tkinter_gui.py - Native Tkinter Desktop GUI for Lab Assignment 06.
Implements the 6 required menu options using Tkinter and OpenCV.
"""
import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from PIL import Image, ImageTk

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils import DATASET_DIR, MODEL_PATH, REG_DIR, load_img, preprocess_face
from database import init_db, list_users, add_user, delete_user, get_all_users, user_exists, get_user_images
from face_detection import detect_faces, crop_face, detect_and_crop, draw_box
from face_recognition_system import get_embeddings, get_threshold, verify_single_face, process_frame

class FaceRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Siamese Neural Network Face Recognition System")
        self.root.geometry("980x680")
        self.root.minsize(850, 600)

        init_db()

        # Styles
        style = ttk.Style()
        style.theme_use("clam")

        # Top Banner
        banner = tk.Frame(root, bg="#1E3A8A", height=60)
        banner.pack(fill="x", side="top")
        tk.Label(banner, text="Siamese Face Recognition System", font=("Helvetica", 18, "bold"), fg="white", bg="#1E3A8A").pack(side="left", padx=20, pady=12)

        # Main layout: Left navigation, Right content
        main_frame = tk.Frame(root)
        main_frame.pack(fill="both", expand=True)

        self.nav_frame = tk.Frame(main_frame, width=220, bg="#F3F4F6", relief="groove", bd=1)
        self.nav_frame.pack(side="left", fill="y")
        self.nav_frame.pack_propagate(False)

        self.content_frame = tk.Frame(main_frame, bg="white", padx=20, pady=20)
        self.content_frame.pack(side="right", fill="both", expand=True)

        # Nav Buttons
        nav_items = [
            ("🏠 1. Home", self.show_home),
            ("📝 2. Register New User", self.show_register),
            ("🔍 3. Start Face Recognition", self.show_recognition),
            ("👥 4. View Registered Users", self.show_view_users),
            ("🗑️ 5. Delete Registered User", self.show_delete_user),
            ("🚪 6. Exit Application", self.exit_app)
        ]

        tk.Label(self.nav_frame, text="NAVIGATION", font=("Helvetica", 10, "bold"), fg="#6B7280", bg="#F3F4F6").pack(anchor="w", padx=15, pady=(15, 10))

        for text, cmd in nav_items:
            btn = tk.Button(self.nav_frame, text=text, font=("Helvetica", 11), anchor="w",
                            bg="#FFFFFF", relief="flat", padx=15, pady=8, command=cmd)
            btn.pack(fill="x", padx=10, pady=4)

        self.show_home()

    def clear_content(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    # 1. HOME PAGE
    def show_home(self):
        self.clear_content()
        tk.Label(self.content_frame, text="Home Page: System Overview", font=("Helvetica", 16, "bold"), bg="white", fg="#1E3A8A").pack(anchor="w", pady=(0, 15))

        info_text = (
            "Welcome to the Siamese Neural Network Face Recognition System.\n\n"
            "• Architecture: Shared CNN Feature Extractor (112×92×1 → 128-d vector)\n"
            "• Loss Function: Contrastive Loss (Margin = 1.0)\n"
            "• Distance Metric: Euclidean Distance (L2 Norm)\n"
            "• Face Detection: Viola–Jones Haar Cascade (OpenCV)\n"
            f"• Decision Threshold: {get_threshold():.4f}\n"
            f"• Registered Users in DB: {len(list_users())}\n"
        )
        tk.Label(self.content_frame, text=info_text, font=("Helvetica", 11), justify="left", bg="white").pack(anchor="w", pady=10)

        # Quick action cards
        cards = tk.Frame(self.content_frame, bg="white")
        cards.pack(fill="x", pady=20)

        tk.Button(cards, text="Register New User", bg="#3B82F6", fg="white", font=("Helvetica", 11, "bold"),
                  padx=15, pady=10, command=self.show_register).pack(side="left", padx=10)
        tk.Button(cards, text="Start Recognition", bg="#10B981", fg="white", font=("Helvetica", 11, "bold"),
                  padx=15, pady=10, command=self.show_recognition).pack(side="left", padx=10)
        tk.Button(cards, text="View Database", bg="#6B7280", fg="white", font=("Helvetica", 11, "bold"),
                  padx=15, pady=10, command=self.show_view_users).pack(side="left", padx=10)

    # 2. REGISTER USER
    def show_register(self):
        self.clear_content()
        tk.Label(self.content_frame, text="Register New User", font=("Helvetica", 16, "bold"), bg="white", fg="#1E3A8A").pack(anchor="w", pady=(0, 15))

        f_form = tk.Frame(self.content_frame, bg="white")
        f_form.pack(anchor="w", pady=10)

        tk.Label(f_form, text="User Name / ID:", font=("Helvetica", 11, "bold"), bg="white").grid(row=0, column=0, sticky="w", pady=5)
        self.name_entry = ttk.Entry(f_form, width=30, font=("Helvetica", 11))
        self.name_entry.grid(row=0, column=1, sticky="w", padx=10, pady=5)

        tk.Button(self.content_frame, text="📁 Choose Photo Files to Register", font=("Helvetica", 11),
                  command=self.register_via_files).pack(anchor="w", pady=10)
        tk.Button(self.content_frame, text="📷 Capture from Live Webcam", font=("Helvetica", 11),
                  command=self.register_via_webcam).pack(anchor="w", pady=5)

        self.reg_status = tk.Label(self.content_frame, text="", font=("Helvetica", 11, "italic"), bg="white")
        self.reg_status.pack(anchor="w", pady=15)

    def register_via_files(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please enter a user name first.")
            return
        if user_exists(name):
            messagebox.showwarning("Warning", f"User '{name}' is already registered.")
            return

        files = filedialog.askopenfilenames(title="Select Face Images", filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.pgm")])
        if not files:
            return

        faces = []
        user_folder = os.path.join(REG_DIR, name)
        os.makedirs(user_folder, exist_ok=True)

        for i, path in enumerate(files):
            img = cv2.imread(path)
            face, box, _ = detect_and_crop(img)
            if face is None:
                # Fallback to direct preprocess if image is already a face crop
                face = preprocess_face(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            faces.append(face)
            cv2.imwrite(os.path.join(user_folder, f"{i+1}.png"), (face.squeeze()*255).astype("uint8"))

        embs = get_embeddings(np.array(faces))
        uid = add_user(name, embs)
        self.reg_status.config(text=f"✅ User '{name}' registered successfully! (ID: {uid}, {len(faces)} photos)", fg="#065F46")
        messagebox.showinfo("Success", f"User '{name}' registered with {len(faces)} face embeddings.")

    def register_via_webcam(self):
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showwarning("Warning", "Please enter a user name first.")
            return
        if user_exists(name):
            messagebox.showwarning("Warning", f"User '{name}' is already registered.")
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return

        messagebox.showinfo("Webcam", "Capturing 5 face samples. Please face the camera and press OK.")
        faces = []
        user_folder = os.path.join(REG_DIR, name)
        os.makedirs(user_folder, exist_ok=True)

        for _ in range(5): cap.read() # warm up
        for i in range(5):
            ok, frame = cap.read()
            if ok:
                face, box, _ = detect_and_crop(frame)
                if face is not None:
                    faces.append(face)
                    cv2.imwrite(os.path.join(user_folder, f"{i+1}.png"), (face.squeeze()*255).astype("uint8"))
            cv2.waitKey(400)
        cap.release()

        if len(faces) < 1:
            messagebox.showerror("Error", "No faces detected during capture. Please try again.")
            return

        embs = get_embeddings(np.array(faces))
        uid = add_user(name, embs)
        self.reg_status.config(text=f"✅ User '{name}' registered via webcam! (ID: {uid}, {len(faces)} photos)", fg="#065F46")
        messagebox.showinfo("Success", f"User '{name}' registered with {len(faces)} photos.")

    # 3. FACE RECOGNITION
    def show_recognition(self):
        self.clear_content()
        tk.Label(self.content_frame, text="Start Face Recognition", font=("Helvetica", 16, "bold"), bg="white", fg="#1E3A8A").pack(anchor="w", pady=(0, 15))

        btn_bar = tk.Frame(self.content_frame, bg="white")
        btn_bar.pack(anchor="w", pady=10)

        tk.Button(btn_bar, text="📁 Verify an Image File", font=("Helvetica", 11), command=self.verify_file).pack(side="left", padx=5)
        tk.Button(btn_bar, text="📷 Verify via Webcam", font=("Helvetica", 11), command=self.verify_webcam).pack(side="left", padx=5)

        self.rec_img_label = tk.Label(self.content_frame, bg="#E5E7EB", width=400, height=300)
        self.rec_img_label.pack(side="left", padx=10, pady=15)

        self.rec_res_label = tk.Label(self.content_frame, text="Select an image or webcam to verify.",
                                      font=("Helvetica", 12), justify="left", bg="white")
        self.rec_res_label.pack(side="left", padx=20, pady=15, anchor="n")

    def verify_file(self):
        path = filedialog.askopenfilename(title="Select Face Image", filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.pgm")])
        if not path: return
        img = cv2.imread(path)
        self.run_verify_on_frame(img)

    def verify_webcam(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Could not open webcam.")
            return
        for _ in range(5): cap.read()
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            messagebox.showerror("Error", "Failed to capture webcam frame.")
            return
        self.run_verify_on_frame(frame)

    def run_verify_on_frame(self, frame):
        thr = get_threshold()
        annotated, detections = process_frame(frame, threshold=thr)

        # Display annotated image
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(rgb)
        im_pil.thumbnail((420, 320))
        img_tk = ImageTk.PhotoImage(im_pil)
        self.rec_img_label.config(image=img_tk, width=im_pil.width, height=im_pil.height)
        self.rec_img_label.image = img_tk

        if not detections:
            self.rec_res_label.config(text="⚠️ No face detected in frame.\nPlease face the camera directly.", fg="#DC2626")
            return

        res_text = f"Faces detected: {len(detections)}\nThreshold T = {thr:.4f}\n\n"
        for i, det in enumerate(detections):
            status = "AUTHENTICATED" if det["authenticated"] else "UNKNOWN USER"
            color = "#065F46" if det["authenticated"] else "#991B1B"
            res_text += f"Face #{i+1}: {status}\nName: {det['name'] or 'Unknown'}\nDistance: {det['distance']:.4f}\n\n"
        self.rec_res_label.config(text=res_text, fg="#1F2937")

    # 4. VIEW USERS
    def show_view_users(self):
        self.clear_content()
        tk.Label(self.content_frame, text="View Registered Users", font=("Helvetica", 16, "bold"), bg="white", fg="#1E3A8A").pack(anchor="w", pady=(0, 15))

        users = list_users()
        cols = ("ID", "Name", "Registered At", "Embedding Count")
        tree = ttk.Treeview(self.content_frame, columns=cols, show="headings", height=12)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=160)

        for u in users:
            tree.insert("", "end", values=u)
        tree.pack(fill="x", pady=10)

        tk.Label(self.content_frame, text=f"Total Users: {len(users)}", font=("Helvetica", 11, "bold"), bg="white").pack(anchor="w", pady=5)

    # 5. DELETE USER
    def show_delete_user(self):
        self.clear_content()
        tk.Label(self.content_frame, text="Delete Registered User", font=("Helvetica", 16, "bold"), bg="white", fg="#1E3A8A").pack(anchor="w", pady=(0, 15))

        users = list_users()
        if not users:
            tk.Label(self.content_frame, text="No registered users found.", bg="white", font=("Helvetica", 11)).pack(anchor="w")
            return

        user_names = [u[1] for u in users]
        tk.Label(self.content_frame, text="Select User to Delete:", font=("Helvetica", 11), bg="white").pack(anchor="w", pady=5)
        self.del_combo = ttk.Combobox(self.content_frame, values=user_names, state="readonly", width=30, font=("Helvetica", 11))
        self.del_combo.current(0)
        self.del_combo.pack(anchor="w", pady=5)

        tk.Button(self.content_frame, text="🗑️ Delete Selected User", bg="#DC2626", fg="white", font=("Helvetica", 11, "bold"),
                  padx=15, pady=8, command=self.do_delete).pack(anchor="w", pady=15)

    def do_delete(self):
        name = self.del_combo.get()
        if not name: return
        if messagebox.askyesno("Confirm Delete", f"Are you sure you want to delete user '{name}'?"):
            if delete_user(name):
                messagebox.showinfo("Success", f"User '{name}' deleted.")
                self.show_delete_user()
            else:
                messagebox.showerror("Error", "Failed to delete user.")

    # 6. EXIT
    def exit_app(self):
        if messagebox.askokcancel("Exit", "Do you want to exit the application?"):
            self.root.destroy()

def main():
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
