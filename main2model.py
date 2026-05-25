import customtkinter as ctk
from tkinter import filedialog, messagebox
import cv2
import insightface
import numpy as np
import os
import json
import time
import threading
import shutil
from collections import defaultdict
import torch
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO

# ===============================================
#   MAIN2MODEL - Accurate Face Recognition
#   with Upload Dashboard
# ===============================================

# -------------------------
# Config
# -------------------------
WEBCAM_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
DETECTION_INTERVAL = 2
SIMILARITY_THRESHOLD = 0.32
HIGH_CONFIDENCE_THRESHOLD = 0.50
HISTORY_LENGTH = 12
IOU_THRESHOLD = 0.3
DET_SIZE = (640, 640)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
OBJECT_MATCH_THRESHOLD = 0.80   # Cosine similarity for object matching

# -------------------------
# Paths
# -------------------------
DATA_FOLDER = "saved_people"
JSON_FILE = "people.json"
os.makedirs(DATA_FOLDER, exist_ok=True)

if not os.path.exists(JSON_FILE):
    with open(JSON_FILE, "w") as f:
        json.dump([], f)

# -------------------------
# InsightFace Model
# -------------------------
print("Loading InsightFace model...")
face_app = insightface.app.FaceAnalysis(
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
face_app.prepare(ctx_id=0, det_size=DET_SIZE)
print("InsightFace loaded!")

# -------------------------
# YOLOv8 Model (Object Detection)
# -------------------------
print("Loading YOLOv8 model...")
yolo_model = YOLO("yolov8n.pt")
print(f"YOLOv8 loaded! ({len(yolo_model.names)} classes)")

# -------------------------
# ResNet18 Feature Extractor (Object Embeddings)
# -------------------------
print("Loading ResNet18 feature extractor...")
_device = "cuda" if torch.cuda.is_available() else "cpu"
_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
_resnet.fc = torch.nn.Identity()  # Remove classifier, keep 512-dim features
_resnet.eval()
_resnet.to(_device)

_obj_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
print(f"ResNet18 loaded! (device: {_device})")

# -------------------------
# Paths — Objects
# -------------------------
OBJECTS_FOLDER = "saved_objects"
OBJECTS_JSON = "objects_db.json"
os.makedirs(OBJECTS_FOLDER, exist_ok=True)

if not os.path.exists(OBJECTS_JSON):
    with open(OBJECTS_JSON, "w") as f:
        json.dump([], f)

print("All models loaded!\n")

# -------------------------
# Threaded Video Capture
# -------------------------
class FastCapture:
    def __init__(self, src=0, width=1280, height=720):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.ret = False
        self.frame = None
        self.lock = threading.Lock()
        self.running = True

        self.ret, self.frame = self.cap.read()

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
            if self.frame is not None:
                return self.ret, cv2.flip(self.frame.copy(), 1)  # Mirror flip
            return False, None

    def release(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


# -------------------------
# Face Database
# -------------------------
person_db = defaultdict(list)


def add_embedding(name, embedding):
    norm = np.linalg.norm(embedding)
    if norm > 0:
        person_db[name].append(embedding / norm)


def enroll_face_image(image, person_name):
    enrolled = 0

    faces = face_app.get(image)
    if len(faces) > 0:
        add_embedding(person_name, faces[0].embedding)
        enrolled += 1

    flipped = cv2.flip(image, 1)
    faces_flip = face_app.get(flipped)
    if len(faces_flip) > 0:
        add_embedding(person_name, faces_flip[0].embedding)
        enrolled += 1

    return enrolled


def load_person_from_file(image_path, person_name):
    image = cv2.imread(image_path)
    if image is None:
        print(f"  [SKIP] Cannot read: {image_path}")
        return False

    count = enroll_face_image(image, person_name)
    if count > 0:
        print(f"  [OK] {person_name}: {count} embeddings from {os.path.basename(image_path)}")
        return True
    else:
        print(f"  [SKIP] No face found: {image_path}")
        return False


def load_all_people():
    """Load all people from people.json (supports single images and folders)."""
    person_db.clear()

    if not os.path.exists(JSON_FILE):
        return

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    if len(people) == 0:
        return

    print(f"Loading {len(people)} entries from database...")

    loaded_keys = set()
    for person in people:
        name = person["name"]

        # --- Folder entry: has "folder" key with list of images ---
        if "folder" in person:
            folder_path = person["folder"]
            if not os.path.isabs(folder_path):
                folder_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_path)

            images = person.get("images", [])
            for img_name in images:
                img_path = os.path.join(folder_path, img_name)
                key = f"{name}|{img_path}"
                if key in loaded_keys:
                    continue
                loaded_keys.add(key)
                load_person_from_file(img_path, name)

        # --- Single image entry: has "image" key ---
        elif "image" in person:
            image_path = person["image"]
            if not os.path.isabs(image_path):
                image_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), image_path)

            key = f"{name}|{image_path}"
            if key in loaded_keys:
                continue
            loaded_keys.add(key)
            load_person_from_file(image_path, name)

    total = sum(len(v) for v in person_db.values())
    print(f"Database: {len(person_db)} people, {total} total embeddings.\n")


# -------------------------
# Face Tracker
# -------------------------
class FaceTracker:
    def __init__(self, history_length=12):
        self.tracks = {}
        self.next_id = 0
        self.history_length = history_length

    def _iou(self, box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    def update(self, detections):
        if len(detections) == 0:
            expired = [tid for tid, t in self.tracks.items() if t["missed"] > 10]
            for tid in expired:
                del self.tracks[tid]
            return []

        track_ids = list(self.tracks.keys())
        matched_tracks = set()
        matched_detections = set()
        results = []

        if len(track_ids) > 0:
            ious = np.zeros((len(track_ids), len(detections)))
            for i, tid in enumerate(track_ids):
                for j, (_, _, bbox) in enumerate(detections):
                    ious[i, j] = self._iou(self.tracks[tid]["bbox"], bbox)

            while True:
                if ious.size == 0:
                    break
                best = np.unravel_index(np.argmax(ious), ious.shape)
                if ious[best] < IOU_THRESHOLD:
                    break

                tid = track_ids[best[0]]
                det_idx = best[1]
                name, score, bbox = detections[det_idx]

                track = self.tracks[tid]
                track["bbox"] = bbox
                track["missed"] = 0
                track["history"].append((name, score))
                if len(track["history"]) > self.history_length:
                    track["history"] = track["history"][-self.history_length:]

                smoothed_name, smoothed_score = self._smooth(track, name, score)
                results.append((smoothed_name, smoothed_score, bbox))

                matched_tracks.add(best[0])
                matched_detections.add(det_idx)

                ious[best[0], :] = 0
                ious[:, best[1]] = 0

        for j, (name, score, bbox) in enumerate(detections):
            if j not in matched_detections:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "bbox": bbox,
                    "missed": 0,
                    "history": [(name, score)]
                }
                results.append((name, score, bbox))

        for i, tid in enumerate(track_ids):
            if i not in matched_tracks:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > 10:
                    del self.tracks[tid]

        return results

    def _smooth(self, track, current_name, current_score):
        if current_score >= HIGH_CONFIDENCE_THRESHOLD and current_name != "Unknown":
            return current_name, current_score

        history = track["history"]
        vote_counts = defaultdict(float)

        for idx, (name, score) in enumerate(history):
            recency_weight = (idx + 1) / len(history)
            score_weight = max(score, 0.1)
            vote_counts[name] += recency_weight * score_weight

        known_votes = {k: v for k, v in vote_counts.items() if k != "Unknown"}

        if known_votes:
            best_name = max(known_votes, key=known_votes.get)
            person_scores = [s for n, s in history if n == best_name]
            avg_score = np.mean(person_scores) if person_scores else current_score
            return best_name, avg_score
        else:
            return "Unknown", current_score


# -------------------------
# Recognition Engine
# -------------------------
def recognize_faces(faces):
    results = []

    if len(person_db) == 0:
        for face in faces:
            bbox = face.bbox.astype(int)
            results.append(("No Database", 0.0, bbox))
        return results

    all_embeddings = []
    all_names = []
    for name, embs in person_db.items():
        for emb in embs:
            all_embeddings.append(emb)
            all_names.append(name)

    emb_matrix = np.array(all_embeddings)

    for face in faces:
        bbox = face.bbox.astype(int)
        embedding = face.embedding
        emb_norm = np.linalg.norm(embedding)

        if emb_norm == 0:
            results.append(("Unknown", 0.0, bbox))
            continue

        normalized = embedding / emb_norm
        similarities = np.dot(emb_matrix, normalized)

        person_best = {}
        for i, sim in enumerate(similarities):
            name = all_names[i]
            if name not in person_best or sim > person_best[name]:
                person_best[name] = sim

        if person_best:
            best_name = max(person_best, key=person_best.get)
            best_score = person_best[best_name]

            if best_score >= SIMILARITY_THRESHOLD:
                results.append((best_name, float(best_score), bbox))
            else:
                results.append(("Unknown", float(best_score), bbox))
        else:
            results.append(("Unknown", 0.0, bbox))

    return results


# ===================================================
#   OBJECT DATABASE (ResNet18 Embeddings)
# ===================================================
object_db = defaultdict(list)  # name -> [embedding1, ...]


def get_object_embedding(pil_image):
    """Get ResNet18 feature vector for an image."""
    try:
        input_tensor = _obj_transform(pil_image).unsqueeze(0).to(_device)
        with torch.no_grad():
            features = _resnet(input_tensor)
        features = features.cpu().numpy()[0]
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
        return features
    except Exception as e:
        print(f"Object embedding error: {e}")
        return None


def enroll_object_image(image_cv2, object_name):
    """Enroll an object from a CV2 image. Returns number of embeddings created."""
    enrolled = 0
    rgb = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    emb = get_object_embedding(pil_img)
    if emb is not None:
        object_db[object_name].append(emb)
        enrolled += 1

    # Flipped version
    flipped = cv2.flip(image_cv2, 1)
    rgb_f = cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)
    pil_f = Image.fromarray(rgb_f)
    emb_f = get_object_embedding(pil_f)
    if emb_f is not None:
        object_db[object_name].append(emb_f)
        enrolled += 1

    return enrolled


def load_all_objects():
    """Load all objects from objects_db.json."""
    object_db.clear()

    if not os.path.exists(OBJECTS_JSON):
        return

    with open(OBJECTS_JSON, "r") as f:
        entries = json.load(f)

    if len(entries) == 0:
        return

    print(f"Loading {len(entries)} object entries...")
    loaded_keys = set()

    for entry in entries:
        name = entry["name"]

        if "folder" in entry:
            folder = entry["folder"]
            if not os.path.isabs(folder):
                folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder)
            for img_name in entry.get("images", []):
                img_path = os.path.join(folder, img_name)
                key = f"{name}|{img_path}"
                if key in loaded_keys:
                    continue
                loaded_keys.add(key)
                img = cv2.imread(img_path)
                if img is not None:
                    count = enroll_object_image(img, name)
                    if count > 0:
                        print(f"  [OK] {name}: {count} obj embeddings from {img_name}")
        elif "image" in entry:
            img_path = entry["image"]
            if not os.path.isabs(img_path):
                img_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), img_path)
            key = f"{name}|{img_path}"
            if key in loaded_keys:
                continue
            loaded_keys.add(key)
            img = cv2.imread(img_path)
            if img is not None:
                count = enroll_object_image(img, name)
                if count > 0:
                    print(f"  [OK] {name}: {count} obj embeddings from {os.path.basename(img_path)}")

    total = sum(len(v) for v in object_db.values())
    print(f"Objects DB: {len(object_db)} objects, {total} embeddings.\n")


def match_object(crop_cv2):
    """Match a crop against the object database. Returns (name, score) or (None, 0)."""
    if len(object_db) == 0:
        return None, 0.0

    rgb = cv2.cvtColor(crop_cv2, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    emb = get_object_embedding(pil_img)
    if emb is None:
        return None, 0.0

    all_embs = []
    all_names = []
    for name, embs in object_db.items():
        for e in embs:
            all_embs.append(e)
            all_names.append(name)

    emb_matrix = np.array(all_embs)
    sims = np.dot(emb_matrix, emb)

    obj_best = {}
    for i, sim in enumerate(sims):
        n = all_names[i]
        if n not in obj_best or sim > obj_best[n]:
            obj_best[n] = sim

    if obj_best:
        best_name = max(obj_best, key=obj_best.get)
        best_score = obj_best[best_name]
        if best_score >= OBJECT_MATCH_THRESHOLD:
            return best_name, float(best_score)
    return None, 0.0


# -------------------------
# Drawing
# -------------------------
def draw_results(frame, face_results, object_results, fps):
    # --- Draw faces ---
    for name, score, bbox in face_results:
        x1, y1, x2, y2 = bbox

        if name == "Unknown" or name == "No Database":
            color = (0, 0, 255)
        elif score >= HIGH_CONFIDENCE_THRESHOLD:
            color = (0, 255, 0)
        else:
            color = (0, 200, 255)

        thickness = 2 if score < HIGH_CONFIDENCE_THRESHOLD else 3
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        label = f"{name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 6, y1), color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 3, y1 - 7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # --- Draw objects ---
    for name, score, bbox, source in object_results:
        x1, y1, x2, y2 = bbox

        if source == "custom":
            color = (255, 180, 0)     # Blue for custom objects
            label = f"[OBJ] {name} {score:.2f}"
        else:
            color = (255, 255, 0)     # Cyan for YOLO objects
            label = f"{name} {score:.0%}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # --- HUD ---
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f"Faces: {len(person_db)} | Objects: {len(object_db)}",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame


# -------------------------
# Start Recognition (runs in thread)
# -------------------------
def start_recognition():
    """Combined face + object recognition."""

    load_all_people()
    load_all_objects()

    if len(person_db) == 0 and len(object_db) == 0:
        messagebox.showerror("Error", "No saved faces or objects. Add some first!")
        return

    total_face_emb = sum(len(v) for v in person_db.values())
    total_obj_emb = sum(len(v) for v in object_db.values())
    print(f"\nStarting recognition:")
    print(f"  Faces: {len(person_db)} people, {total_face_emb} embeddings")
    print(f"  Objects: {len(object_db)} items, {total_obj_emb} embeddings")

    tracker = FaceTracker(history_length=HISTORY_LENGTH)
    cap = FastCapture(WEBCAM_INDEX, FRAME_WIDTH, FRAME_HEIGHT)

    frame_count = 0
    raw_face_results = []
    raw_obj_results = []
    fps = 0.0
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Webcam read failed.")
            break

        frame_count += 1

        if frame_count % DETECTION_INTERVAL == 0:
            # --- Face detection ---
            faces = face_app.get(frame)
            raw_face_results = recognize_faces(faces)

            # --- Object detection (YOLOv8) ---
            raw_obj_results = []
            yolo_results = yolo_model(frame, conf=0.40, verbose=False)

            for r in yolo_results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = yolo_model.names[cls_id]

                    # Skip "person" — handled by InsightFace
                    if cls_name == "person":
                        continue

                    # Try matching against custom objects
                    crop = frame[y1:y2, x1:x2]
                    if crop.size > 0 and len(object_db) > 0:
                        custom_name, custom_score = match_object(crop)
                        if custom_name:
                            raw_obj_results.append((custom_name, custom_score, [x1, y1, x2, y2], "custom"))
                            continue

                    raw_obj_results.append((cls_name, conf, [x1, y1, x2, y2], "yolo"))

        # Smooth face results
        smoothed_faces = tracker.update(raw_face_results)

        # FPS
        now = time.time()
        dt = now - prev_time
        if dt > 0:
            fps = 1.0 / dt
        prev_time = now

        # Draw everything
        frame = draw_results(frame, smoothed_faces, raw_obj_results, fps)
        cv2.imshow("Main2Model - Face + Object Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Recognition stopped.\n")


# ===============================================
#   UPLOAD DASHBOARD (CustomTkinter GUI)
# ===============================================

selected_image_path = ""
selected_folder_path = ""

# -------------------------
# App Window
# -------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app_ui = ctk.CTk()
app_ui.title("Main2Model - Face Recognition Dashboard")

# Fullscreen dashboard
screen_w = app_ui.winfo_screenwidth()
screen_h = app_ui.winfo_screenheight()
app_ui.geometry(f"{screen_w}x{screen_h}+0+0")
app_ui.state("zoomed")

# Scrollable frame for all content
main_scroll = ctk.CTkScrollableFrame(app_ui, width=screen_w - 40, height=screen_h - 20)
main_scroll.pack(padx=10, pady=10, fill="both", expand=True)


# -------------------------
# Upload Image
# -------------------------
def upload_image():
    global selected_image_path

    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp")]
    )

    if file_path:
        selected_image_path = file_path
        image_label.configure(text=os.path.basename(file_path))


# -------------------------
# Save Person
# -------------------------
def save_person():
    global selected_image_path

    person_name = name_entry.get().strip()

    if person_name == "":
        messagebox.showerror("Error", "Please enter a name")
        return

    if selected_image_path == "":
        messagebox.showerror("Error", "Please upload an image")
        return

    # Check if face is detectable in the image
    image = cv2.imread(selected_image_path)
    if image is None:
        messagebox.showerror("Error", "Cannot read the selected image")
        return

    faces = face_app.get(image)
    if len(faces) == 0:
        messagebox.showerror("Error", "No face found in the selected image")
        return

    # Copy image to saved_people folder
    extension = os.path.splitext(selected_image_path)[1]
    saved_image_path = os.path.join(DATA_FOLDER, person_name + extension)
    shutil.copy(selected_image_path, saved_image_path)

    # Update people.json
    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    people.append({
        "name": person_name,
        "image": saved_image_path
    })

    with open(JSON_FILE, "w") as f:
        json.dump(people, f, indent=4)

    # Enroll into memory immediately (with augmentation)
    enroll_face_image(image, person_name)

    messagebox.showinfo("Success", f"{person_name} saved successfully!")

    # Refresh UI
    refresh_people_list()
    name_entry.delete(0, "end")
    image_label.configure(text="No image selected")
    selected_image_path = ""


# -------------------------
# Upload Folder
# -------------------------
def upload_folder():
    global selected_folder_path

    folder_path = filedialog.askdirectory(title="Select Folder with Photos")

    if folder_path:
        # Count valid images in the folder
        image_files = [
            f for f in os.listdir(folder_path)
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        ]

        if len(image_files) == 0:
            messagebox.showerror("Error", "No image files found in selected folder.")
            selected_folder_path = ""
            folder_label.configure(text="No folder selected")
            return

        selected_folder_path = folder_path
        folder_label.configure(
            text=f"{os.path.basename(folder_path)} ({len(image_files)} photos)"
        )


# -------------------------
# Save Person from Folder
# -------------------------
def save_person_folder():
    global selected_folder_path

    person_name = folder_name_entry.get().strip()

    if person_name == "":
        messagebox.showerror("Error", "Please enter a name")
        return

    if selected_folder_path == "":
        messagebox.showerror("Error", "Please select a folder first")
        return

    # Get all image files from the folder
    image_files = [
        f for f in os.listdir(selected_folder_path)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ]

    if len(image_files) == 0:
        messagebox.showerror("Error", "No image files found in the folder")
        return

    # Create a subfolder in saved_people for this person
    person_folder = os.path.join(DATA_FOLDER, person_name)
    os.makedirs(person_folder, exist_ok=True)

    # Copy all images and enroll each one
    success_count = 0
    saved_filenames = []

    for img_file in image_files:
        src = os.path.join(selected_folder_path, img_file)
        dst = os.path.join(person_folder, img_file)
        shutil.copy(src, dst)

        image = cv2.imread(dst)
        if image is None:
            continue

        count = enroll_face_image(image, person_name)
        if count > 0:
            success_count += 1
            saved_filenames.append(img_file)
            print(f"  [OK] {person_name}: {count} embeddings from {img_file}")
        else:
            print(f"  [SKIP] No face in {img_file}")

    if success_count == 0:
        messagebox.showerror("Error", "No faces found in any of the images.")
        return

    # Save folder entry to people.json
    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    people.append({
        "name": person_name,
        "folder": person_folder,
        "images": saved_filenames
    })

    with open(JSON_FILE, "w") as f:
        json.dump(people, f, indent=4)

    total_emb = len(person_db.get(person_name, []))
    messagebox.showinfo(
        "Success",
        f"{person_name} saved!\n"
        f"{success_count}/{len(image_files)} photos processed\n"
        f"{total_emb} total embeddings created"
    )

    # Refresh UI
    refresh_people_list()
    folder_name_entry.delete(0, "end")
    folder_label.configure(text="No folder selected")
    selected_folder_path = ""


# -------------------------
# Delete Person
# -------------------------
def delete_person():
    person_name = delete_entry.get().strip()

    if person_name == "":
        messagebox.showerror("Error", "Please enter a name to delete")
        return

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    # Find and remove
    new_people = []
    removed = False
    for person in people:
        if person["name"].lower() == person_name.lower():
            # Handle folder entry (multiple photos)
            if "folder" in person:
                folder_path = person["folder"]
                if os.path.exists(folder_path):
                    import shutil as _shutil
                    _shutil.rmtree(folder_path, ignore_errors=True)
            # Handle single image entry
            elif "image" in person:
                if os.path.exists(person["image"]):
                    os.remove(person["image"])
            removed = True
        else:
            new_people.append(person)

    if not removed:
        messagebox.showerror("Error", f"{person_name} not found in database")
        return

    with open(JSON_FILE, "w") as f:
        json.dump(new_people, f, indent=4)

    # Remove from memory
    if person_name in person_db:
        del person_db[person_name]

    messagebox.showinfo("Success", f"{person_name} deleted!")
    refresh_people_list()
    delete_entry.delete(0, "end")


# -------------------------
# Refresh People List
# -------------------------
def refresh_people_list():
    people_box.configure(state="normal")
    people_box.delete("0.0", "end")

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    # Show unique names with embedding counts
    seen = set()
    for person in people:
        name = person["name"]
        if name not in seen:
            emb_count = len(person_db.get(name, []))
            if "folder" in person:
                img_count = len(person.get("images", []))
                people_box.insert("end", f"  • {name}  [{img_count} photos, {emb_count} embeddings]\n")
            else:
                people_box.insert("end", f"  • {name}  [{emb_count} embeddings]\n")
            seen.add(name)

    if len(seen) == 0:
        people_box.insert("end", "  No people saved yet.\n")

    people_box.configure(state="disabled")


# -------------------------
# Start Recognition Button Handler
# -------------------------
def on_start_recognition():
    """Run recognition in a thread so GUI doesn't freeze."""
    thread = threading.Thread(target=start_recognition, daemon=True)
    thread.start()


# -------------------------
# Live Camera Training
# -------------------------
def live_train_person():
    """Train a person using live camera feed."""
    person_name = live_name_entry.get().strip()

    if person_name == "":
        messagebox.showerror("Error", "Please enter a name first")
        return

    # Run in thread so GUI stays responsive
    thread = threading.Thread(target=_run_live_training, args=(person_name,), daemon=True)
    thread.start()


def _run_live_training(person_name):
    """Live training loop — captures face snapshots from camera."""
    CAPTURE_INTERVAL = 1.5   # Seconds between captures
    MAX_CAPTURES = 20        # Max snapshots to take

    cap = FastCapture(WEBCAM_INDEX, FRAME_WIDTH, FRAME_HEIGHT)
    captured_images = []
    last_capture_time = 0
    training_done = False

    person_folder = os.path.join(DATA_FOLDER, person_name)
    os.makedirs(person_folder, exist_ok=True)

    print(f"\nLive training started for: {person_name}")
    print("Move your head slowly in different angles...")
    print("Press SPACE to finish early | ESC to cancel\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        display = frame.copy()
        h, w = display.shape[:2]
        now = time.time()

        # Try to detect face
        faces = face_app.get(frame)
        face_found = len(faces) > 0

        if face_found:
            face = faces[0]
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox

            # Auto-capture at intervals
            if now - last_capture_time >= CAPTURE_INTERVAL and len(captured_images) < MAX_CAPTURES:
                # Save the frame
                img_name = f"{person_name}_{len(captured_images)+1}.jpg"
                img_path = os.path.join(person_folder, img_name)
                cv2.imwrite(img_path, frame)
                captured_images.append(img_path)
                last_capture_time = now

                # Flash effect
                cv2.rectangle(display, (0, 0), (w, h), (255, 255, 255), 15)
                print(f"  Captured {len(captured_images)}/{MAX_CAPTURES}")

            # Draw face box
            color = (0, 255, 0) if face_found else (0, 0, 255)
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        else:
            # No face — show warning
            cv2.putText(display, "No face detected - look at camera",
                        (w // 2 - 250, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        # --- Overlay UI ---
        # Top bar
        cv2.rectangle(display, (0, 0), (w, 70), (30, 30, 30), cv2.FILLED)
        cv2.putText(display, f"Training: {person_name}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, f"Captures: {len(captured_images)}/{MAX_CAPTURES}  |  Move head slowly",
                    (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Progress bar
        progress = len(captured_images) / MAX_CAPTURES
        bar_w = int((w - 40) * progress)
        cv2.rectangle(display, (20, 62), (w - 20, 68), (80, 80, 80), cv2.FILLED)
        cv2.rectangle(display, (20, 62), (20 + bar_w, 68), (0, 255, 0), cv2.FILLED)

        # Bottom hint
        cv2.putText(display, "SPACE=Finish Early | ESC=Cancel",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Live Training", display)
        key = cv2.waitKey(30) & 0xFF

        if key == 27:  # ESC — cancel
            print("Training cancelled.")
            cap.release()
            cv2.destroyWindow("Live Training")
            return

        if key == 32 or len(captured_images) >= MAX_CAPTURES:  # SPACE or max reached
            training_done = True
            break

    cap.release()

    if not training_done or len(captured_images) == 0:
        cv2.destroyWindow("Live Training")
        print("No captures taken.")
        return

    # --- Process all captured images ---
    print(f"\nProcessing {len(captured_images)} captures...")
    success_count = 0
    saved_filenames = []

    for img_path in captured_images:
        image = cv2.imread(img_path)
        if image is None:
            continue

        count = enroll_face_image(image, person_name)
        if count > 0:
            success_count += 1
            saved_filenames.append(os.path.basename(img_path))

    # Save to people.json
    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    people.append({
        "name": person_name,
        "folder": person_folder,
        "images": saved_filenames
    })

    with open(JSON_FILE, "w") as f:
        json.dump(people, f, indent=4)

    total_emb = len(person_db.get(person_name, []))
    print(f"Training complete! {success_count} photos, {total_emb} embeddings")

    # --- Show success screen ---
    success_frame = np.zeros((400, 700, 3), dtype=np.uint8)
    cv2.putText(success_frame, "Training Successful!",
                (120, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    cv2.putText(success_frame, f"{person_name}: {success_count} photos, {total_emb} embeddings",
                (100, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
    cv2.putText(success_frame, "Press ENTER to start detection",
                (140, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(success_frame, "Press ESC to go back to dashboard",
                (140, 320), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1)

    cv2.imshow("Live Training", success_frame)

    # Wait for Enter or ESC
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == 13:  # ENTER — start detection
            cv2.destroyWindow("Live Training")
            # Refresh the GUI list
            app_ui.after(0, refresh_people_list)
            # Start detection directly
            start_recognition()
            return
        elif key == 27:  # ESC — back to dashboard
            cv2.destroyWindow("Live Training")
            app_ui.after(0, refresh_people_list)
            return


# ===============================================
#   BUILD THE GUI
# ===============================================

# Title
title_label = ctk.CTkLabel(
    main_scroll,
    text="🎯 Face Recognition Dashboard",
    font=("Arial", 28, "bold")
)
title_label.pack(pady=(20, 5))

subtitle = ctk.CTkLabel(
    main_scroll,
    text="Main2Model — Accurate + Fast Recognition",
    font=("Arial", 14),
    text_color="gray"
)
subtitle.pack(pady=(0, 15))

# --- Add Person Section ---
add_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
add_frame.pack(padx=20, pady=5, fill="x")

add_title = ctk.CTkLabel(add_frame, text="Add New Person (Single Photo)", font=("Arial", 16, "bold"))
add_title.pack(pady=(10, 5))

name_entry = ctk.CTkEntry(
    add_frame,
    width=300,
    height=40,
    placeholder_text="Enter Person Name"
)
name_entry.pack(pady=5)

upload_button = ctk.CTkButton(
    add_frame,
    text="📁 Upload Image",
    width=200,
    height=35,
    command=upload_image
)
upload_button.pack(pady=5)

image_label = ctk.CTkLabel(add_frame, text="No image selected", text_color="gray")
image_label.pack(pady=2)

save_button = ctk.CTkButton(
    add_frame,
    text="💾 Save Person",
    width=200,
    height=35,
    fg_color="#2ecc71",
    hover_color="#27ae60",
    command=save_person
)
save_button.pack(pady=(5, 10))

# --- Upload Folder Section ---
folder_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
folder_frame.pack(padx=20, pady=5, fill="x")

folder_title = ctk.CTkLabel(
    folder_frame,
    text="Add Person (Multiple Photos)",
    font=("Arial", 16, "bold")
)
folder_title.pack(pady=(10, 5))

folder_name_entry = ctk.CTkEntry(
    folder_frame,
    width=300,
    height=40,
    placeholder_text="Enter Person Name"
)
folder_name_entry.pack(pady=5)

folder_upload_btn = ctk.CTkButton(
    folder_frame,
    text="📂 Select Folder",
    width=200,
    height=35,
    fg_color="#8e44ad",
    hover_color="#7d3c98",
    command=upload_folder
)
folder_upload_btn.pack(pady=5)

folder_label = ctk.CTkLabel(folder_frame, text="No folder selected", text_color="gray")
folder_label.pack(pady=2)

folder_save_btn = ctk.CTkButton(
    folder_frame,
    text="💾 Save All Photos",
    width=200,
    height=35,
    fg_color="#2ecc71",
    hover_color="#27ae60",
    command=save_person_folder
)
folder_save_btn.pack(pady=(5, 10))

# --- Live Camera Training Section ---
live_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
live_frame.pack(padx=20, pady=5, fill="x")

live_title = ctk.CTkLabel(
    live_frame,
    text="Train from Live Camera 📷",
    font=("Arial", 16, "bold")
)
live_title.pack(pady=(10, 5))

live_info = ctk.CTkLabel(
    live_frame,
    text="No photo? Train directly from your camera!\nLook at camera and move head slowly — captures automatically.",
    font=("Arial", 11),
    text_color="lightgray",
    justify="center"
)
live_info.pack(pady=(0, 5))

live_name_entry = ctk.CTkEntry(
    live_frame,
    width=300,
    height=40,
    placeholder_text="Enter Person Name"
)
live_name_entry.pack(pady=5)

live_train_btn = ctk.CTkButton(
    live_frame,
    text="📷 Start Live Training",
    width=220,
    height=40,
    font=("Arial", 13, "bold"),
    fg_color="#e67e22",
    hover_color="#d35400",
    command=live_train_person
)
live_train_btn.pack(pady=(5, 10))

# --- Delete Person Section ---
delete_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
delete_frame.pack(padx=20, pady=5, fill="x")

delete_entry = ctk.CTkEntry(
    delete_frame,
    width=300,
    height=35,
    placeholder_text="Enter Name to Delete"
)
delete_entry.pack(side="left", padx=(15, 5), pady=10)

delete_button = ctk.CTkButton(
    delete_frame,
    text="🗑️ Delete",
    width=100,
    height=35,
    fg_color="#e74c3c",
    hover_color="#c0392b",
    command=delete_person
)
delete_button.pack(side="left", padx=(5, 15), pady=10)

# --- Saved People List ---
people_title = ctk.CTkLabel(
    main_scroll,
    text="Saved People",
    font=("Arial", 16, "bold")
)
people_title.pack(pady=(15, 5))

people_box = ctk.CTkTextbox(
    main_scroll,
    width=450,
    height=150,
    corner_radius=8
)
people_box.pack(pady=5)

# --- Start Recognition Button ---
start_button = ctk.CTkButton(
    main_scroll,
    text="🚀 Start Face + Object Recognition",
    width=400,
    height=55,
    font=("Arial", 18, "bold"),
    fg_color="#3498db",
    hover_color="#2980b9",
    command=on_start_recognition
)
start_button.pack(pady=15)

# ===============================================
#   OBJECTS SECTION
# ===============================================

obj_section_title = ctk.CTkLabel(
    main_scroll,
    text="📦 Object Recognition",
    font=("Arial", 22, "bold")
)
obj_section_title.pack(pady=(20, 5))

obj_subtitle = ctk.CTkLabel(
    main_scroll,
    text="Teach the model to recognize your everyday objects",
    font=("Arial", 12),
    text_color="gray"
)
obj_subtitle.pack(pady=(0, 10))

selected_obj_image = ""
selected_obj_folder = ""


# --- Upload Object Image ---
def upload_obj_image():
    global selected_obj_image
    path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp")])
    if path:
        selected_obj_image = path
        obj_image_label.configure(text=os.path.basename(path))


def save_obj_single():
    global selected_obj_image
    obj_name = obj_name_entry.get().strip()
    if not obj_name:
        messagebox.showerror("Error", "Enter an object name")
        return
    if not selected_obj_image:
        messagebox.showerror("Error", "Upload an image first")
        return

    image = cv2.imread(selected_obj_image)
    if image is None:
        messagebox.showerror("Error", "Cannot read the image")
        return

    ext = os.path.splitext(selected_obj_image)[1]
    saved_path = os.path.join(OBJECTS_FOLDER, obj_name + ext)
    shutil.copy(selected_obj_image, saved_path)

    count = enroll_object_image(image, obj_name)

    with open(OBJECTS_JSON, "r") as f:
        entries = json.load(f)
    entries.append({"name": obj_name, "image": saved_path})
    with open(OBJECTS_JSON, "w") as f:
        json.dump(entries, f, indent=4)

    messagebox.showinfo("Success", f"{obj_name} saved! ({count} embeddings)")
    refresh_objects_list()
    obj_name_entry.delete(0, "end")
    obj_image_label.configure(text="No image selected")
    selected_obj_image = ""


# --- Upload Object Folder ---
def upload_obj_folder():
    global selected_obj_folder
    path = filedialog.askdirectory(title="Select folder with object photos")
    if path:
        imgs = [f for f in os.listdir(path) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
        if len(imgs) == 0:
            messagebox.showerror("Error", "No images in folder")
            selected_obj_folder = ""
            obj_folder_label.configure(text="No folder selected")
            return
        selected_obj_folder = path
        obj_folder_label.configure(text=f"{os.path.basename(path)} ({len(imgs)} photos)")


def save_obj_folder():
    global selected_obj_folder
    obj_name = obj_folder_name_entry.get().strip()
    if not obj_name:
        messagebox.showerror("Error", "Enter an object name")
        return
    if not selected_obj_folder:
        messagebox.showerror("Error", "Select a folder first")
        return

    imgs = [f for f in os.listdir(selected_obj_folder) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
    if not imgs:
        messagebox.showerror("Error", "No images found")
        return

    obj_folder = os.path.join(OBJECTS_FOLDER, obj_name)
    os.makedirs(obj_folder, exist_ok=True)

    success = 0
    saved_names = []
    for f in imgs:
        src = os.path.join(selected_obj_folder, f)
        dst = os.path.join(obj_folder, f)
        shutil.copy(src, dst)
        img = cv2.imread(dst)
        if img is not None and enroll_object_image(img, obj_name) > 0:
            success += 1
            saved_names.append(f)

    with open(OBJECTS_JSON, "r") as f:
        entries = json.load(f)
    entries.append({"name": obj_name, "folder": obj_folder, "images": saved_names})
    with open(OBJECTS_JSON, "w") as f:
        json.dump(entries, f, indent=4)

    total = len(object_db.get(obj_name, []))
    messagebox.showinfo("Success", f"{obj_name}: {success} photos, {total} embeddings")
    refresh_objects_list()
    obj_folder_name_entry.delete(0, "end")
    obj_folder_label.configure(text="No folder selected")
    selected_obj_folder = ""


# --- Live Camera Object Capture ---
def live_capture_object():
    obj_name = obj_live_name_entry.get().strip()
    if not obj_name:
        messagebox.showerror("Error", "Enter an object name")
        return
    thread = threading.Thread(target=_run_live_object_capture, args=(obj_name,), daemon=True)
    thread.start()


def _run_live_object_capture(obj_name):
    CAPTURE_INTERVAL = 1.5
    MAX_CAPTURES = 15

    cap = FastCapture(WEBCAM_INDEX, FRAME_WIDTH, FRAME_HEIGHT)
    captures = []
    last_time = 0

    obj_folder = os.path.join(OBJECTS_FOLDER, obj_name)
    os.makedirs(obj_folder, exist_ok=True)

    print(f"\nObject capture started for: {obj_name}")
    print("Hold the object in front of camera, rotate it slowly...")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        display = frame.copy()
        h, w = display.shape[:2]
        now = time.time()

        # Auto capture
        if now - last_time >= CAPTURE_INTERVAL and len(captures) < MAX_CAPTURES:
            img_name = f"{obj_name}_{len(captures)+1}.jpg"
            img_path = os.path.join(obj_folder, img_name)
            cv2.imwrite(img_path, frame)
            captures.append((img_path, img_name))
            last_time = now
            cv2.rectangle(display, (0, 0), (w, h), (255, 255, 255), 15)
            print(f"  Captured {len(captures)}/{MAX_CAPTURES}")

        # Overlay
        cv2.rectangle(display, (0, 0), (w, 70), (30, 30, 30), cv2.FILLED)
        cv2.putText(display, f"Capturing: {obj_name}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(display, f"Photos: {len(captures)}/{MAX_CAPTURES} | Rotate object slowly",
                    (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        progress = len(captures) / MAX_CAPTURES
        bar_w = int((w - 40) * progress)
        cv2.rectangle(display, (20, 62), (w - 20, 68), (80, 80, 80), cv2.FILLED)
        cv2.rectangle(display, (20, 62), (20 + bar_w, 68), (255, 180, 0), cv2.FILLED)

        cv2.putText(display, "SPACE=Done | ESC=Cancel",
                    (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Object Capture", display)
        key = cv2.waitKey(30) & 0xFF

        if key == 27:
            cap.release()
            cv2.destroyWindow("Object Capture")
            return
        if key == 32 or len(captures) >= MAX_CAPTURES:
            break

    cap.release()
    cv2.destroyWindow("Object Capture")

    if len(captures) == 0:
        return

    success = 0
    saved_names = []
    for img_path, img_name in captures:
        img = cv2.imread(img_path)
        if img is not None and enroll_object_image(img, obj_name) > 0:
            success += 1
            saved_names.append(img_name)

    with open(OBJECTS_JSON, "r") as f:
        entries = json.load(f)
    entries.append({"name": obj_name, "folder": obj_folder, "images": saved_names})
    with open(OBJECTS_JSON, "w") as f:
        json.dump(entries, f, indent=4)

    total = len(object_db.get(obj_name, []))
    print(f"Object captured: {obj_name} — {success} photos, {total} embeddings")
    app_ui.after(0, refresh_objects_list)
    messagebox.showinfo("Success", f"{obj_name} captured!\n{success} photos, {total} embeddings")


# --- Delete Object ---
def delete_object():
    name = obj_delete_entry.get().strip()
    if not name:
        messagebox.showerror("Error", "Enter an object name")
        return

    with open(OBJECTS_JSON, "r") as f:
        entries = json.load(f)

    new_entries = []
    removed = False
    for entry in entries:
        if entry["name"].lower() == name.lower():
            if "folder" in entry and os.path.exists(entry["folder"]):
                shutil.rmtree(entry["folder"], ignore_errors=True)
            elif "image" in entry and os.path.exists(entry["image"]):
                os.remove(entry["image"])
            removed = True
        else:
            new_entries.append(entry)

    if not removed:
        messagebox.showerror("Error", f"'{name}' not found")
        return

    with open(OBJECTS_JSON, "w") as f:
        json.dump(new_entries, f, indent=4)

    if name in object_db:
        del object_db[name]

    messagebox.showinfo("Deleted", f"'{name}' removed!")
    refresh_objects_list()
    obj_delete_entry.delete(0, "end")


# --- Objects List ---
def refresh_objects_list():
    objects_box.configure(state="normal")
    objects_box.delete("0.0", "end")

    if not os.path.exists(OBJECTS_JSON):
        objects_box.insert("end", "  No objects saved yet.\n")
        objects_box.configure(state="disabled")
        return

    with open(OBJECTS_JSON, "r") as f:
        entries = json.load(f)

    seen = {}
    for e in entries:
        n = e["name"]
        emb_count = len(object_db.get(n, []))
        seen[n] = emb_count

    if not seen:
        objects_box.insert("end", "  No objects saved yet.\n")
    else:
        for name, emb_count in seen.items():
            objects_box.insert("end", f"  • {name}  [{emb_count} embeddings]\n")

    objects_box.configure(state="disabled")


# ======== Object GUI Widgets ========

# Add Object (Single Photo)
obj_add_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
obj_add_frame.pack(padx=20, pady=5, fill="x")

ctk.CTkLabel(obj_add_frame, text="Add Object (Single Photo)", font=("Arial", 16, "bold")).pack(pady=(10, 5))

obj_name_entry = ctk.CTkEntry(obj_add_frame, width=300, height=40, placeholder_text="Object Name (e.g. Airpods)")
obj_name_entry.pack(pady=5)

ctk.CTkButton(obj_add_frame, text="📁 Upload Object Photo", width=200, height=35,
              command=upload_obj_image).pack(pady=5)

obj_image_label = ctk.CTkLabel(obj_add_frame, text="No image selected", text_color="gray")
obj_image_label.pack(pady=2)

ctk.CTkButton(obj_add_frame, text="💾 Save Object", width=200, height=35,
              fg_color="#2ecc71", hover_color="#27ae60",
              command=save_obj_single).pack(pady=(5, 10))

# Add Object (Folder)
obj_folder_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
obj_folder_frame.pack(padx=20, pady=5, fill="x")

ctk.CTkLabel(obj_folder_frame, text="Add Object (Multiple Photos)", font=("Arial", 16, "bold")).pack(pady=(10, 5))

obj_folder_name_entry = ctk.CTkEntry(obj_folder_frame, width=300, height=40, placeholder_text="Object Name")
obj_folder_name_entry.pack(pady=5)

ctk.CTkButton(obj_folder_frame, text="📂 Select Folder", width=200, height=35,
              fg_color="#8e44ad", hover_color="#7d3c98",
              command=upload_obj_folder).pack(pady=5)

obj_folder_label = ctk.CTkLabel(obj_folder_frame, text="No folder selected", text_color="gray")
obj_folder_label.pack(pady=2)

ctk.CTkButton(obj_folder_frame, text="💾 Save All Photos", width=200, height=35,
              fg_color="#2ecc71", hover_color="#27ae60",
              command=save_obj_folder).pack(pady=(5, 10))

# Add Object (Live Camera)
obj_live_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
obj_live_frame.pack(padx=20, pady=5, fill="x")

ctk.CTkLabel(obj_live_frame, text="Capture Object from Camera 📷", font=("Arial", 16, "bold")).pack(pady=(10, 5))
ctk.CTkLabel(obj_live_frame, text="Hold object in front of camera and rotate it slowly.",
             font=("Arial", 11), text_color="lightgray").pack(pady=(0, 5))

obj_live_name_entry = ctk.CTkEntry(obj_live_frame, width=300, height=40, placeholder_text="Object Name")
obj_live_name_entry.pack(pady=5)

ctk.CTkButton(obj_live_frame, text="📷 Start Object Capture", width=220, height=40,
              font=("Arial", 13, "bold"), fg_color="#e67e22", hover_color="#d35400",
              command=live_capture_object).pack(pady=(5, 10))

# Delete Object
obj_del_frame = ctk.CTkFrame(main_scroll, corner_radius=10)
obj_del_frame.pack(padx=20, pady=5, fill="x")

obj_delete_entry = ctk.CTkEntry(obj_del_frame, width=300, height=35, placeholder_text="Object Name to Delete")
obj_delete_entry.pack(side="left", padx=(15, 5), pady=10)

ctk.CTkButton(obj_del_frame, text="🗑️ Delete Object", width=120, height=35,
              fg_color="#e74c3c", hover_color="#c0392b",
              command=delete_object).pack(side="left", padx=(5, 15), pady=10)

# Objects List
ctk.CTkLabel(main_scroll, text="Saved Objects", font=("Arial", 16, "bold")).pack(pady=(15, 5))

objects_box = ctk.CTkTextbox(main_scroll, width=450, height=120, corner_radius=8)
objects_box.pack(pady=(5, 20))

# -------------------------
# Load on startup
# -------------------------
load_all_people()
refresh_people_list()
load_all_objects()
refresh_objects_list()

total_face = sum(len(v) for v in person_db.values())
total_obj = sum(len(v) for v in object_db.values())
print(f"Ready: {len(person_db)} people ({total_face} emb), {len(object_db)} objects ({total_obj} emb)\n")

# -------------------------
# Run
# -------------------------
app_ui.mainloop()
