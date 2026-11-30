# Face Recognition System Using Siamese Neural Network (SNN)

A complete, production-ready implementation of **Lab Assignment 06: Development of a Siamese Neural Network-Based Face Recognition System**.

---

## 📌 Project Overview

This project implements a one-shot face recognition application using a **Siamese Neural Network (SNN)**. Unlike conventional CNN classification models that predict fixed identity classes, a Siamese network learns a continuous facial metric representation space using a **shared convolutional feature extractor** and **contrastive loss**. It determines whether an unseen face matches a previously enrolled user using **Euclidean distance**.

---

## 🏗️ Architecture & Modules

The repository adheres strictly to the modular architecture specified in the assignment:

```
Face_Recognition_Project/
├── dataset/
│   └── att_faces/               # AT&T Database of Faces (40 individuals, 10 images each)
├── registered_users/            # Enrolled user photos and SQLite database
│   └── users.db                 # SQLite database storing users and 128-d embeddings
├── models/
│   ├── siamese_nn.h5            # Trained Siamese Neural Network (HDF5 format)
│   ├── shared_cnn.weights.h5    # Extracted weights of the 128-d feature extractor
│   └── threshold.json           # Optimal decision threshold (T ≈ 0.8896)
├── utils.py                     # Dataset loading, preprocessing, pairs, shared CNN, loss & distance
├── siamese_nn.py                # Siamese network construction, compilation, training & history
├── face_detection.py            # Viola-Jones Haar Cascade face detection & frame cropping
├── onboarding.py                # User enrolment, photo capture, and embedding generation
├── face_recognition_system.py   # Embedding extraction, Euclidean distance verification & scoring
├── database.py                  # SQLite CRUD operations for users and facial representations
├── app.py                       # Modern Streamlit Graphical User Interface (6 main options)
├── tkinter_gui.py               # Native Tkinter Desktop GUI interface
├── cli_app.py                   # Terminal interactive menu interface
├── run_app.py                   # Master launcher script
├── test_suite.py                # Automated runner for TC01 to TC12
├── requirements.txt             # Python dependencies
└── test_cases/
    └── test_results.csv         # Exported execution report for all test cases
```

---

## 🚀 Quick Start & How to Run the UI

### 1. Launch the Graphical User Interface (Streamlit)
Run the master launcher:
```bash
./run_app.py
```
Or directly via Streamlit:
```bash
.venv/bin/streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your web browser.

### 2. Available Application Options in the UI
As required by **Task 9**, the interface provides:
1. **🏠 Home Page**: System overview, architecture diagram, model status, and threshold indicator.
2. **📝 Register New User**: Enrol via **Live Webcam**, **Image File Upload**, or **AT&T Dataset Subject** (one-click demo enrollment).
3. **🔍 Start Face Recognition**: Real-time authentication via **Webcam Snapshot**, **Image Upload**, or **AT&T Dataset Benchmark Subject**, with live bounding boxes, Euclidean distance scores, and full database comparison charts.
4. **👥 View Registered Users**: Explore registered user records, timestamps, and thumbnail photo galleries.
5. **🗑️ Delete Registered User**: Select and permanently remove users and embeddings from the SQLite database.
6. **🧪 Test Cases & Validation**: Automated one-click execution of **TC01 through TC12** with CSV export.
7. **🚪 Exit Application**: Clean session management and database reset controls.

---

## 🧪 Functional Testing Summary (TC01 - TC12)

All 12 test cases specified in **Section 6** pass with 100% success rate:

| Test Case ID | Description | Input / Action | Expected Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **TC01** | Load face dataset | Dataset directory | 400 images loaded across 40 subjects | **Pass** |
| **TC02** | Generate positive pairs | Same-class images | Label = 1.0 (100% same individual) | **Pass** |
| **TC03** | Generate negative pairs | Different-class images | Label = 0.0 (100% different individuals) | **Pass** |
| **TC04** | Generate feature vectors | Input face crop | 128-dimensional embedding vector | **Pass** |
| **TC05** | Calculate Euclidean distance | Image pair embeddings | Single scalar distance metric | **Pass** |
| **TC06** | Train Siamese model | Training pairs | Contrastive loss minimized, `siamese_nn.h5` saved | **Pass** |
| **TC07** | Detect a face | Input frame | Viola-Jones bounding box generated | **Pass** |
| **TC08** | Register a new user | Reference faces | Reference representations saved in SQLite | **Pass** |
| **TC09** | Recognise registered user | Registered user's face | Authenticated ($d < T$) | **Pass** |
| **TC10** | Test an unknown user | Unregistered face | Rejected as Unknown ($d \ge T$) | **Pass** |
| **TC11** | No face in frame | Blank / no-face frame | Warning displayed, gracefully handled | **Pass** |
| **TC12** | Multiple faces in frame | Image with $\ge 2$ faces | Detects all faces, verifies independently | **Pass** |

---

## ⚙️ Alternative Interfaces

- **Native Tkinter Desktop GUI**:
  ```bash
  .venv/bin/python run_app.py --gui
  ```
- **Terminal CLI Interface**:
  ```bash
  .venv/bin/python run_app.py --cli
  ```
