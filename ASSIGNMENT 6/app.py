"""app.py - Streamlit graphical user interface for the Siamese Face Recognition System.
Implements all requirements of Lab Assignment 06 (Task 9):
1. Home page
2. Register New User
3. Start Face Recognition
4. View Registered Users
5. Delete Registered User
6. Test Cases & Validation (TC01-TC12)
7. Exit / Session Control
"""
import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Ensure project directory is in path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from utils import (DATASET_DIR, MODEL_PATH, REG_DIR, THRESH_PATH,
                   create_shared_network, get_data, load_img, preprocess_face)
from database import (add_user, delete_user, get_all_users, get_user_images,
                      init_db, list_users, user_exists)
from face_detection import crop_face, detect_and_crop, detect_faces, draw_box
from face_recognition_system import (get_embeddings, get_threshold,
                                     load_embedding_model, process_frame,
                                     verify, verify_single_face)
from test_suite import run_all_tests

# ----------------- Page Configuration & Styling -----------------
st.set_page_config(
    page_title="Siamese Face Recognition",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F3F4F6;
        border-radius: 10px;
        padding: 15px 20px;
        border-left: 5px solid #3B82F6;
        margin-bottom: 15px;
    }
    .auth-success {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        border-radius: 8px;
        padding: 12px 18px;
        color: #065F46;
        font-weight: 600;
        font-size: 1.15rem;
    }
    .auth-failure {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 8px;
        padding: 12px 18px;
        color: #991B1B;
        font-weight: 600;
        font-size: 1.15rem;
    }
    .badge-pass {
        background-color: #D1FAE5;
        color: #065F46;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Initialize database
init_db()

# ----------------- Sidebar -----------------
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/facial-recognition.png", width=64)
    st.title("Face Recognition SNN")
    st.caption("Lab Assignment 06 • Deep Learning")

    menu = st.radio(
        "Navigation Menu",
        [
            "🏠 1. Home",
            "📝 2. Register New User",
            "🔍 3. Start Face Recognition",
            "👥 4. View Registered Users",
            "🗑️ 5. Delete Registered User",
            "🧪 6. Test Cases & Validation",
            "🚪 7. Exit / Reset"
        ],
        index=0
    )

    st.markdown("---")
    st.subheader("System Status")

    # Check model status
    model_exists = os.path.exists(MODEL_PATH)
    if model_exists:
        st.success("Model: `siamese_nn.h5` Active")
    else:
        st.error("Model: Not Found (Run training)")

    # Current threshold with slider
    default_thr = get_threshold()
    curr_threshold = st.slider(
        "Decision Threshold (T)",
        min_value=0.2,
        max_value=1.5,
        value=float(round(default_thr, 4)),
        step=0.01,
        help="Distances below T are Authenticated; above T are Rejected."
    )

    # Users count
    user_rows = list_users()
    st.metric("Registered Users", len(user_rows))
    total_embs = sum(r[3] for r in user_rows) if user_rows else 0
    st.metric("Face Embeddings Stored", total_embs)

    st.markdown("---")
    st.caption("Shared CNN: 112×92×1 → 128-d\nContrastive Loss Margin: 1.0\nViola-Jones Haar Cascade")


# ==============================================================================
# OPTION 1: HOME PAGE
# ==============================================================================
if menu == "🏠 1. Home":
    st.markdown('<div class="main-header">Siamese Neural Network Face Recognition</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">One-Shot Facial Verification and Enrolment System using Shared CNN Embeddings & Contrastive Loss</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Architecture", "Siamese CNN")
    with col2:
        st.metric("Feature Vector", "128 Dimensions")
    with col3:
        st.metric("Base Dataset", "AT&T Database (40 IDs)")
    with col4:
        st.metric("Selected Threshold", f"{curr_threshold:.4f}")

    st.markdown("### System Architecture & Pipeline")
    st.markdown("""
    Unlike conventional multi-class CNNs that predict fixed identity categories, this **Siamese Neural Network (SNN)** learns a continuous metric space where facial images of the same individual are mapped close together, and different individuals are pushed apart.
    """)

    st.markdown("""
    <div style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: center; background: #F9FAFB; padding: 18px; border-radius: 10px; border: 1px solid #E5E7EB; margin: 15px 0;">
        <div style="background: #2563EB; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">📹 Input Frame<br><span style="font-size:0.75rem; font-weight:normal;">Webcam / Image</span></div>
        <span style="font-weight: bold; color: #9CA3AF; font-size: 1.1rem;">➜</span>
        <div style="background: #374151; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">🔍 Viola-Jones<br><span style="font-size:0.75rem; font-weight:normal;">Haar Cascade</span></div>
        <span style="font-weight: bold; color: #9CA3AF; font-size: 1.1rem;">➜</span>
        <div style="background: #4B5563; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">✂️ Crop & Equalize<br><span style="font-size:0.75rem; font-weight:normal;">112×92×1</span></div>
        <span style="font-weight: bold; color: #9CA3AF; font-size: 1.1rem;">➜</span>
        <div style="background: #7C3AED; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">🧠 Shared CNN<br><span style="font-size:0.75rem; font-weight:normal;">Feature Extractor</span></div>
        <span style="font-weight: bold; color: #9CA3AF; font-size: 1.1rem;">➜</span>
        <div style="background: #4F46E5; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">📊 128-d Embedding<br><span style="font-size:0.75rem; font-weight:normal;">Feature Vector</span></div>
        <span style="font-weight: bold; color: #9CA3AF; font-size: 1.1rem;">➜</span>
        <div style="background: #D97706; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">📏 Euclidean Dist<br><span style="font-size:0.75rem; font-weight:normal;">vs Database Users</span></div>
        <span style="font-weight: bold; color: #9CA3AF; font-size: 1.1rem;">➜</span>
        <div style="background: #059669; color: white; padding: 8px 14px; border-radius: 6px; font-weight: 600; font-size: 0.85rem; text-align: center;">✅ / ❌ Decision<br><span style="font-size:0.75rem; font-weight:normal;">d &lt; Threshold</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Key Module Capabilities")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        **1. Shared CNN & Metric Learning**
        - Twin convolutional branches sharing identical weights.
        - 2 × Conv2D (64 filters, 3×3, ReLU) + MaxPooling + Dense(128, Sigmoid).
        - Contrastive Loss with margin $m = 1.0$.
        """)
    with c2:
        st.markdown("""
        **2. Real-Time Detection & Onboarding**
        - Viola–Jones Haar Cascade classifier (`detectMultiScale`).
        - Histogram equalization to normalize lighting variations.
        - Multiple reference face capture and SQLite storage.
        """)
    with c3:
        st.markdown("""
        **3. Verification & Database**
        - Euclidean metric comparison: $d = \\|e_1 - e_2\\|_2$.
        - Mean of top 3 closest reference embeddings for robustness.
        - Instant user addition, gallery inspection, and deletion.
        """)

    # Quick demo seed helper if database is empty
    if len(user_rows) == 0 and os.path.isdir(DATASET_DIR):
        st.info("💡 **Quick Start Demo:** The database is currently empty. Would you like to pre-register benchmark subjects from the AT&T dataset for instant testing?")
        if st.button("🚀 Seed Demo Users (Subject 1 as 'Alice_Demo', Subject 2 as 'Bob_Demo')"):
            with st.spinner("Enrolling demo users..."):
                try:
                    s1_imgs = [preprocess_face(load_img(os.path.join(DATASET_DIR, "s1", f"{i}.pgm"))) for i in range(1, 8)]
                    s2_imgs = [preprocess_face(load_img(os.path.join(DATASET_DIR, "s2", f"{i}.pgm"))) for i in range(1, 8)]
                    add_user("Alice_Demo", get_embeddings(np.array(s1_imgs)))
                    add_user("Bob_Demo", get_embeddings(np.array(s2_imgs)))
                    # Save sample images for thumbnail viewing
                    os.makedirs(os.path.join(REG_DIR, "Alice_Demo"), exist_ok=True)
                    os.makedirs(os.path.join(REG_DIR, "Bob_Demo"), exist_ok=True)
                    for i, img in enumerate(s1_imgs):
                        cv2.imwrite(os.path.join(REG_DIR, "Alice_Demo", f"{i+1}.png"), (img.squeeze()*255).astype("uint8"))
                    for i, img in enumerate(s2_imgs):
                        cv2.imwrite(os.path.join(REG_DIR, "Bob_Demo", f"{i+1}.png"), (img.squeeze()*255).astype("uint8"))
                    st.success("Successfully enrolled Alice_Demo (7 images) and Bob_Demo (7 images)! Try 'Start Face Recognition'.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error seeding demo users: {e}")


# ==============================================================================
# OPTION 2: REGISTER NEW USER
# ==============================================================================
elif menu == "📝 2. Register New User":
    st.markdown('<div class="main-header">User Enrolment & Onboarding</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Capture reference facial images, extract 128-d embeddings, and store them in SQLite</div>', unsafe_allow_html=True)

    name = st.text_input("Enter User Name or ID:", placeholder="e.g. John Doe, Student_123").strip()

    if user_exists(name):
        st.warning(f"⚠️ A user named '{name}' is already registered. Choose another name or delete the existing user first.")

    reg_source = st.radio(
        "Choose Registration Source:",
        ["📷 Live Webcam Capture", "📁 Upload Face Images", "🖼️ Enroll from AT&T Dataset Subject"],
        horizontal=True
    )

    captured_faces = []

    # 1. LIVE WEBCAM
    if reg_source == "📷 Live Webcam Capture":
        st.write("Take a clear picture of your face facing the camera directly:")
        cam_img = st.camera_input("Capture Face")
        if cam_img is not None:
            bytes_data = cam_img.getvalue()
            cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            face_arr, box, n_faces = detect_and_crop(cv_img)
            if face_arr is not None:
                st.success(f"Face detected ({n_faces} face(s) in frame)")
                c1, c2 = st.columns([2, 1])
                with c1:
                    annotated = draw_box(cv_img.copy(), box, "Detected Face", (0, 255, 0))
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detected Bounding Box", width=360)
                with c2:
                    st.image(face_arr.squeeze(), caption="Cropped & Normalized (112×92)", width=120, clamp=True)
                captured_faces = [face_arr]
            else:
                st.error("No face detected in the captured photo. Please reposition and try again.")

    # 2. UPLOAD IMAGES
    elif reg_source == "📁 Upload Face Images":
        uploaded_files = st.file_uploader("Upload 1 to 10 photos of the person:", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
        if uploaded_files:
            st.write(f"Processing {len(uploaded_files)} images...")
            cols = st.columns(min(len(uploaded_files), 5))
            for i, uf in enumerate(uploaded_files):
                bytes_data = uf.getvalue()
                cv_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
                face_arr, box, _ = detect_and_crop(cv_img)
                if face_arr is not None:
                    captured_faces.append(face_arr)
                    with cols[i % len(cols)]:
                        st.image(face_arr.squeeze(), caption=f"Photo {i+1}", width=92, clamp=True)
                else:
                    st.warning(f"No face detected in '{uf.name}' - skipped.")

    # 3. AT&T DATASET SUBJECT
    elif reg_source == "🖼️ Enroll from AT&T Dataset Subject":
        if os.path.isdir(DATASET_DIR):
            sub_dirs = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d)) and d.startswith("s")],
                              key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
            selected_sub = st.selectbox("Select AT&T Dataset Subject to Register:", sub_dirs)
            sub_path = os.path.join(DATASET_DIR, selected_sub)
            files = sorted([f for f in os.listdir(sub_path) if f.lower().endswith((".pgm", ".png"))])[:7]
            st.write(f"Using {len(files)} reference images from `{selected_sub}`:")
            cols = st.columns(len(files))
            for i, f in enumerate(files):
                img = load_img(os.path.join(sub_path, f))
                face_arr = preprocess_face(img)
                captured_faces.append(face_arr)
                with cols[i]:
                    st.image(face_arr.squeeze(), caption=f"Img {i+1}", width=80, clamp=True)
        else:
            st.error("AT&T Dataset directory not found.")

    # Save button
    st.markdown("---")
    if st.button("💾 Complete Registration", type="primary"):
        if not name:
            st.error("Please enter a valid User Name.")
        elif user_exists(name):
            st.error(f"User '{name}' is already registered. Please choose another name.")
        elif len(captured_faces) == 0:
            st.error("No valid face images available for registration. Please capture or upload a face.")
        else:
            with st.spinner("Extracting 128-dimensional embeddings and saving to database..."):
                try:
                    # Save images to disk
                    user_folder = os.path.join(REG_DIR, name)
                    os.makedirs(user_folder, exist_ok=True)
                    for i, face in enumerate(captured_faces):
                        cv2.imwrite(os.path.join(user_folder, f"{i+1}.png"), (face.squeeze() * 255).astype("uint8"))

                    # Compute embeddings and store in SQLite
                    embs = get_embeddings(np.array(captured_faces))
                    uid = add_user(name, embs)
                    st.success(f"🎉 User '{name}' successfully registered with ID {uid} and {len(embs)} reference embeddings!")
                    st.balloons()
                except Exception as e:
                    st.error(f"Error during registration: {e}")


# ==============================================================================
# OPTION 3: START FACE RECOGNITION
# ==============================================================================
elif menu == "🔍 3. Start Face Recognition":
    st.markdown('<div class="main-header">Face Recognition & Verification</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Verify if the person appearing in the input matches any registered user using Euclidean distance</div>', unsafe_allow_html=True)

    registered_users = get_all_users()
    if not registered_users:
        st.warning("⚠️ No users currently registered in database! Please register at least one user in 'Register New User' before testing.")

    input_mode = st.radio(
        "Choose Verification Mode:",
        ["📷 Webcam Snapshot", "📁 Upload Image / Photo", "🖼️ Test Subject from AT&T Dataset"],
        horizontal=True
    )

    query_frame = None

    if input_mode == "📷 Webcam Snapshot":
        cam_snap = st.camera_input("Take Verification Photo")
        if cam_snap is not None:
            query_frame = cv2.imdecode(np.frombuffer(cam_snap.getvalue(), np.uint8), cv2.IMREAD_COLOR)

    elif input_mode == "📁 Upload Image / Photo":
        test_file = st.file_uploader("Upload an image to verify:", type=["png", "jpg", "jpeg", "pgm"])
        if test_file is not None:
            query_frame = cv2.imdecode(np.frombuffer(test_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)

    elif input_mode == "🖼️ Test Subject from AT&T Dataset":
        if os.path.isdir(DATASET_DIR):
            c_sub, c_img = st.columns(2)
            with c_sub:
                sub_dirs = sorted([d for d in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, d)) and d.startswith("s")],
                                  key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
                pick_sub = st.selectbox("Select Subject:", sub_dirs, index=0)
            with c_img:
                sub_path = os.path.join(DATASET_DIR, pick_sub)
                files = sorted([f for f in os.listdir(sub_path) if f.lower().endswith((".pgm", ".png"))])
                pick_file = st.selectbox("Select Image Index:", files, index=len(files)-1)
            raw = cv2.imread(os.path.join(sub_path, pick_file))
            # resize for detection
            query_frame = cv2.resize(raw, (184, 224))

    # Processing and Results Display
    if query_frame is not None:
        st.markdown("---")
        st.subheader("Verification Analysis")

        boxes = detect_faces(query_frame)

        if len(boxes) == 0:
            # TC11: No face in webcam frame
            st.markdown('<div class="auth-failure">⚠️ No face detected in frame. Please face the camera with proper lighting.</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(query_frame, cv2.COLOR_BGR2RGB), caption="Input Frame (No face detected)", width=400)
        else:
            if len(boxes) > 1:
                # TC12: Multiple faces
                st.info(f"👥 {len(boxes)} faces detected in frame. Authenticating each individual:")

            annotated_frame, detections = process_frame(query_frame, threshold=curr_threshold)

            col_res1, col_res2 = st.columns([3, 2])

            with col_res1:
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), caption="Recognition Output with Viola-Jones Bounding Boxes", use_container_width=True)

            with col_res2:
                for idx, det in enumerate(detections):
                    st.markdown(f"#### Face #{idx+1}")
                    st.image(det["face"].squeeze(), caption="Cropped Face (112×92)", width=92, clamp=True)

                    name = det["name"]
                    dist = det["distance"]
                    is_auth = det["authenticated"]

                    if is_auth:
                        st.markdown(f"""
                        <div class="auth-success">
                            ✅ AUTHENTICATED: {name}<br>
                            <span style="font-size:0.9rem; font-weight:normal;">Distance: {dist:.4f} &lt; Threshold: {curr_threshold:.4f}</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="auth-failure">
                            ❌ UNKNOWN USER<br>
                            <span style="font-size:0.9rem; font-weight:normal;">Closest Distance: {dist:.4f} &ge; Threshold: {curr_threshold:.4f}</span>
                        </div>
                        """, unsafe_allow_html=True)

                    # Show distance breakdown across all registered users
                    if det["scores"]:
                        st.markdown("##### Distance Scores by Registered User:")
                        score_data = []
                        for u_name, u_dist in det["scores"].items():
                            score_data.append({
                                "Registered User": u_name,
                                "Euclidean Distance": round(u_dist, 4),
                                "Decision": "Match (< T)" if u_dist < curr_threshold else "Mismatch (≥ T)"
                            })
                        df_scores = pd.DataFrame(score_data).sort_values("Euclidean Distance")
                        st.dataframe(df_scores, use_container_width=True)

                    st.markdown("---")


# ==============================================================================
# OPTION 4: VIEW REGISTERED USERS
# ==============================================================================
elif menu == "👥 4. View Registered Users":
    st.markdown('<div class="main-header">Registered Users Database</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Explore enrolled users, timestamps, reference photos, and embedding records</div>', unsafe_allow_html=True)

    users = list_users()

    if not users:
        st.info("ℹ️ No registered users found in the database. Use 'Register New User' to enroll someone.")
    else:
        st.write(f"Total Enrolled Users: **{len(users)}**")

        df = pd.DataFrame(users, columns=["User ID", "Name", "Registered At", "Embedding Count"])
        st.dataframe(df, use_container_width=True)

        st.markdown("### Reference Photo Galleries")
        for u_id, u_name, u_date, u_count in users:
            with st.expander(f"👤 {u_name} (ID: {u_id}) — {u_count} reference embeddings"):
                st.caption(f"Registered on: {u_date}")
                img_paths = get_user_images(u_name)
                if img_paths:
                    cols = st.columns(min(len(img_paths), 6))
                    for idx, p in enumerate(img_paths):
                        with cols[idx % len(cols)]:
                            st.image(p, caption=f"Ref #{idx+1}", width=90)
                else:
                    st.caption("No cached thumbnail images on disk (embeddings stored in SQLite).")


# ==============================================================================
# OPTION 5: DELETE REGISTERED USER
# ==============================================================================
elif menu == "🗑️ 5. Delete Registered User":
    st.markdown('<div class="main-header">Delete Registered User</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Permanently remove a user record, reference images, and facial embeddings</div>', unsafe_allow_html=True)

    users = list_users()
    if not users:
        st.info("ℹ️ Database is currently empty. No users to delete.")
    else:
        user_names = [u[1] for u in users]
        selected_user = st.selectbox("Select User to Remove:", user_names)

        # Show preview
        img_paths = get_user_images(selected_user)
        if img_paths:
            st.image(img_paths[0], caption=f"User: {selected_user}", width=100)

        st.warning(f"⚠️ Deleting '{selected_user}' will erase all stored embeddings and photos permanently.")

        if st.button(f"🗑️ Confirm Delete '{selected_user}'", type="primary"):
            ok = delete_user(selected_user)
            if ok:
                st.success(f"User '{selected_user}' has been deleted successfully.")
                time.sleep(1)
                st.rerun()
            else:
                st.error("Failed to delete user. User may not exist.")


# ==============================================================================
# OPTION 6: TEST CASES & VALIDATION
# ==============================================================================
elif menu == "🧪 6. Test Cases & Validation":
    st.markdown('<div class="main-header">Functional Test Suite (TC01 - TC12)</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated testing of all system requirements specified in Lab 06 Section 6 & 7.5</div>', unsafe_allow_html=True)

    st.markdown("""
    This test runner executes all 12 functional test cases required by the lab specification:
    - **TC01 - TC06**: Dataset, image pairs, CNN feature extractor, Euclidean metric, and Siamese training.
    - **TC07 - TC12**: Viola-Jones face detector, user onboarding, authentication, unknown rejection, no-face handling, and multiple-face detection.
    """)

    if st.button("▶️ Execute Full Test Suite (TC01 - TC12)", type="primary"):
        with st.spinner("Running automated tests across all modules..."):
            test_df = run_all_tests()
            st.dataframe(test_df, use_container_width=True)

            all_passed = (test_df["Status"] == "Pass").all()
            if all_passed:
                st.success("🎉 All 12 Functional Test Cases PASSED successfully! Ready for Lab Report submission.")
            else:
                st.warning("Some test cases encountered unexpected results. Check details above.")

            # CSV Download
            csv = test_df.to_csv(index=False)
            st.download_button("📥 Download Test Results as CSV", csv, "test_cases_results.csv", "text/csv")


# ==============================================================================
# OPTION 7: EXIT / RESET
# ==============================================================================
elif menu == "🚪 7. Exit / Reset":
    st.markdown('<div class="main-header">Application Session Control</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Manage application session, clear caches, or shut down</div>', unsafe_allow_html=True)

    st.info("You can close this browser tab at any time to exit the application.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Clear App Cache & Reload"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Cache cleared!")
            st.rerun()

    with c2:
        if st.button("⚠️ Reset Database (Delete All Users)"):
            all_u = list_users()
            for _, u_name, _, _ in all_u:
                delete_user(u_name)
            st.warning("All users deleted from database.")
            st.rerun()

    st.markdown("---")
    st.caption("Siamese Neural Network Face Recognition • Developed for Lab Assignment 06")