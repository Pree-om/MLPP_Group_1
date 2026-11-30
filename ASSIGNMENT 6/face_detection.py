"""face_detection.py - Viola-Jones (Haar cascade) detection + webcam capture."""
import base64
import time
import cv2
import numpy as np
from utils import preprocess_face

CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

try:
    from google.colab.output import eval_js
    from IPython.display import display, Javascript
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

_JS = """
async function capture(n, intervalMs) {
  const div = document.createElement('div');
  const label = document.createElement('div');
  const video = document.createElement('video');
  video.style.width = '320px'; video.style.display = 'block';
  div.appendChild(label); div.appendChild(video); document.body.appendChild(div);
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  video.srcObject = stream; await video.play();
  for (let s = 2; s > 0; s--) { label.innerText = 'Get ready... ' + s; await new Promise(r => setTimeout(r, 1000)); }
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  const out = [];
  for (let i = 0; i < n; i++) {
    label.innerText = 'Capturing ' + (i + 1) + '/' + n + ' - move your head slightly';
    canvas.getContext('2d').drawImage(video, 0, 0);
    out.push(canvas.toDataURL('image/jpeg', 0.92));
    await new Promise(r => setTimeout(r, intervalMs));
  }
  stream.getVideoTracks()[0].stop(); div.remove();
  return out;
}
"""

def capture_frames(n=1, interval=0.5, cam_idx=0):
    """Capture n BGR frames from the webcam."""
    if IN_COLAB:
        display(Javascript(_JS))
        data = eval_js(f"capture({n}, {int(interval * 1000)})")
        frames = []
        for d in data:
            buf = np.frombuffer(base64.b64decode(d.split(",")[1]), np.uint8)
            frames.append(cv2.imdecode(buf, cv2.IMREAD_COLOR))
        return frames
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        print("Warning: Could not open webcam at index", cam_idx)
        return []
    # Warm up camera sensor
    for _ in range(5):
        cap.read()
    frames = []
    for _ in range(n):
        ok, f = cap.read()
        if ok and f is not None:
            frames.append(f)
        time.sleep(interval)
    cap.release()
    return frames

def detect_faces(frame):
    """Return list of (x, y, w, h) face boxes found in a BGR or grayscale frame."""
    if frame is None or frame.size == 0:
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame.copy()
    boxes = CASCADE.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
    return [tuple(int(v) for v in b) for b in boxes]

def crop_face(frame, box):
    """Crop a face box, convert to grayscale, resize to 112x92, normalise -> (112,92,1)."""
    x, y, w, h = box
    x, y = max(0, x), max(0, y)
    h_max, w_max = frame.shape[:2]
    crop = frame[y:min(h_max, y + h), x:min(w_max, x + w)]
    if crop.size == 0:
        return np.zeros((112, 92, 1), dtype="float32")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    return preprocess_face(gray)

def detect_and_crop(frame):
    """Largest face only. Returns (face_array or None, box or None, number_of_faces)."""
    boxes = detect_faces(frame)
    if not boxes:
        return None, None, 0
    box = max(boxes, key=lambda b: b[2] * b[3])
    return crop_face(frame, box), box, len(boxes)

def draw_box(frame, box, text="", color=(0, 255, 0)):
    """Draw bounding box and label banner on frame."""
    frame = frame.copy()
    x, y, w, h = box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    if text:
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top_y = max(0, y - text_h - 10)
        cv2.rectangle(frame, (x, top_y), (x + text_w + 8, top_y + text_h + 8), color, -1)
        # text color: black for bright boxes, white for dark
        cv2.putText(frame, text, (x + 4, top_y + text_h + 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255) if sum(color) < 400 else (0, 0, 0), 2)
    return frame

def show(frame):
    cv2.imshow("Face Recognition", frame)
    cv2.waitKey(1)

def demo_detection():
    """Task 6 demo: capture one frame, draw bounding boxes, show cropped face."""
    frames = capture_frames(1)
    if not frames:
        print("No frame captured.")
        return
    frame = frames[0]
    boxes = detect_faces(frame)
    for b in boxes:
        draw_box(frame, b, "face")
    show(frame)
    print(f"{len(boxes)} face(s) detected" if boxes else "No face detected")
    face, _, _ = detect_and_crop(frame)
    if face is not None:
        cv2.imshow("Cropped Face", (face.squeeze() * 255).astype("uint8"))
        cv2.waitKey(0)
        cv2.destroyAllWindows()