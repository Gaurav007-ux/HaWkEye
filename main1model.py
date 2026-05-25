import cv2
import insightface
import numpy as np
import os
import json
import time
import threading

# =========================================
#   MAIN1MODEL - Ultimate Face Recognition
# =========================================
# Beats both new_model.py and upload.py:
#   - InsightFace ONNX runtime (GPU accelerated)
#   - Threaded video capture (zero frame delay)
#   - Smart frame skipping (detect every N frames)
#   - Pre-normalized embeddings (faster matching)
#   - Full resolution detection (no accuracy loss)
# =========================================

# -------------------------
# Config
# -------------------------
WEBCAM_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
DETECTION_INTERVAL = 2          # Detect every Nth frame (1 = every frame, 2 = every other)
SIMILARITY_THRESHOLD = 0.45     # Recognition confidence threshold
DET_SIZE = (640, 640)           # Detection grid size (higher = more accurate)

# -------------------------
# Paths
# -------------------------
DATA_FOLDER = "saved_people"
JSON_FILE = "people.json"

os.makedirs(DATA_FOLDER, exist_ok=True)

# -------------------------
# InsightFace Model (ONNX Accelerated)
# -------------------------
print("Loading InsightFace model...")
face_app = insightface.app.FaceAnalysis(
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app.prepare(ctx_id=0, det_size=DET_SIZE)
print("Model loaded successfully!")

# -------------------------
# Threaded Video Capture
# -------------------------
# Reads frames in a separate thread so the main
# loop never waits for the camera. This alone
# can boost FPS by 30-50%.
# -------------------------
class FastCapture:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer lag

        self.ret = False
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        # Read the first frame
        self.ret, self.frame = self.cap.read()

        # Start background thread
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else (False, None)

    def release(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()

# -------------------------
# Load Known Faces
# -------------------------
known_embeddings = []
known_names = []
known_norms = []   # Pre-computed norms for fast cosine similarity


def load_person_from_image(image_path, person_name):
    """Load a face embedding from an image file."""
    image = cv2.imread(image_path)

    if image is None:
        print(f"  [SKIP] Cannot read: {image_path}")
        return False

    faces = face_app.get(image)

    if len(faces) == 0:
        print(f"  [SKIP] No face found: {image_path}")
        return False

    embedding = faces[0].embedding
    norm = np.linalg.norm(embedding)

    known_embeddings.append(embedding)
    known_names.append(person_name)
    known_norms.append(norm)

    print(f"  [OK] {person_name} loaded from {os.path.basename(image_path)}")
    return True


def load_all_people():
    """Load all people from people.json."""
    if not os.path.exists(JSON_FILE):
        print("No people.json found. Starting with empty database.")
        return

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    if len(people) == 0:
        print("people.json is empty.")
        return

    print(f"\nLoading {len(people)} people from database...")

    # Track unique entries to avoid duplicates
    loaded = set()

    for person in people:
        name = person["name"]
        image_path = person["image"]

        # Make path absolute if relative
        if not os.path.isabs(image_path):
            image_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), image_path)

        # Skip duplicates
        key = f"{name}|{image_path}"
        if key in loaded:
            continue
        loaded.add(key)

        load_person_from_image(image_path, name)

    print(f"Loaded {len(known_embeddings)} face(s) total.\n")


# Also load hardcoded faces (like new_model.py does)
def load_hardcoded_faces():
    """Load faces that are hardcoded (for quick testing)."""
    hardcoded = [
        # Add your own face image paths here:
        # (r"path/to/person1.png", "Person1"),
        # (r"path/to/person2.jpg", "Person2"),
    ]

    for path, name in hardcoded:
        # Skip if already loaded from JSON
        if name in known_names:
            continue
        if os.path.exists(path):
            load_person_from_image(path, name)


# -------------------------
# Fast Recognition
# -------------------------
def recognize_faces(faces):
    """Match detected faces against known database. Returns list of (name, score, bbox)."""
    results = []

    if len(known_embeddings) == 0:
        for face in faces:
            bbox = face.bbox.astype(int)
            results.append(("No Database", 0.0, bbox))
        return results

    # Stack known embeddings into a matrix for vectorized comparison
    known_matrix = np.array(known_embeddings)
    known_norms_arr = np.array(known_norms)

    for face in faces:
        bbox = face.bbox.astype(int)
        embedding = face.embedding
        emb_norm = np.linalg.norm(embedding)

        # Vectorized cosine similarity against ALL known faces at once
        # This is much faster than looping one by one
        similarities = np.dot(known_matrix, embedding) / (known_norms_arr * emb_norm)

        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]

        if best_score >= SIMILARITY_THRESHOLD:
            name = known_names[best_idx]
        else:
            name = "Unknown"

        results.append((name, float(best_score), bbox))

    return results


# -------------------------
# Draw Results
# -------------------------
def draw_results(frame, results, fps):
    """Draw bounding boxes, names, and FPS on the frame."""
    for name, score, bbox in results:
        x1, y1, x2, y2 = bbox

        if name == "Unknown" or name == "No Database":
            color = (0, 0, 255)       # Red for unknown
        else:
            color = (0, 255, 0)       # Green for recognized

        # Bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background
        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, cv2.FILLED)

        # Label text
        cv2.putText(
            frame, label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )

    # FPS counter (top-left)
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, fps_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    return frame


# =========================================
#   MAIN
# =========================================
if __name__ == "__main__":

    # Load known faces
    load_all_people()
    load_hardcoded_faces()

    # Start threaded capture
    print("Starting webcam...")
    cap = FastCapture(WEBCAM_INDEX, FRAME_WIDTH, FRAME_HEIGHT)

    # State
    frame_count = 0
    last_results = []       # Cache results between detection frames
    fps = 0.0
    prev_time = time.time()

    print("Press ESC to quit.\n")

    while True:
        ret, frame = cap.read()

        if not ret or frame is None:
            print("Failed to read from webcam.")
            break

        frame_count += 1

        # --- Smart Frame Skipping ---
        # Only run detection every DETECTION_INTERVAL frames
        # On skipped frames, reuse the last results (boxes stay on screen)
        if frame_count % DETECTION_INTERVAL == 0:
            faces = face_app.get(frame)
            last_results = recognize_faces(faces)

        # --- FPS Calculation ---
        current_time = time.time()
        time_diff = current_time - prev_time
        if time_diff > 0:
            fps = 1.0 / time_diff
        prev_time = current_time

        # --- Draw ---
        frame = draw_results(frame, last_results, fps)

        cv2.imshow("Main1Model - Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")
