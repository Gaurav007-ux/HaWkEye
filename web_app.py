import os
import cv2
import json
import time
import threading
import shutil
import insightface
import numpy as np
from collections import defaultdict
import torch
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
from flask import Flask, request, jsonify, render_template, Response
from werkzeug.utils import secure_filename
from profile_engine import ProfileEngine
from appearance_engine import AppearanceEngine, TORCHREID_AVAILABLE
from biomech_engine import BiomechEngine
from height_estimator import HeightEstimator
from vector_db import ProfileVectorDB, FAISS_AVAILABLE

# DeepSORT tracker
try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False
    print("[WARN] deep-sort-realtime not found, using built-in tracker")

# DeepFace (lazy loaded in background)
DEEPFACE_AVAILABLE = False
try:
    import deepface.DeepFace as DeepFace
    DEEPFACE_AVAILABLE = True
except Exception:
    print("[WARN] deepface not available")

# ===============================================
#   CONFIG & INITIALIZATION
# ===============================================
app = Flask(__name__)
app.template_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates')
app.static_folder   = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')

# --- Standard thresholds ---
SIMILARITY_THRESHOLD      = 0.32
HIGH_CONFIDENCE_THRESHOLD = 0.45
OBJECT_MATCH_THRESHOLD    = 0.80
DET_SIZE                  = (640, 640)
IMAGE_EXTENSIONS          = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HISTORY_LENGTH            = 12

# --- Drone mode thresholds (more permissive to catch motion-blurred detections) ---
DRONE_SIMILARITY_THRESHOLD  = 0.26
DRONE_OBJECT_CONF           = 0.25
DRONE_HISTORY_LENGTH        = 6    # shorter history → snappier updates
DRONE_MISSED_FRAMES_LIMIT   = 20   # keep tracks alive longer during fast motion

# --- Camera defaults ---
WEBCAM_INDEX  = 0
FRAME_WIDTH   = 1280
FRAME_HEIGHT  = 720

# --- Storage paths ---
DATA_FOLDER   = "saved_people"
JSON_FILE     = "people.json"
OBJECTS_FOLDER = "saved_objects"
OBJECTS_JSON  = "objects_db.json"

os.makedirs(DATA_FOLDER,    exist_ok=True)
os.makedirs(OBJECTS_FOLDER, exist_ok=True)
if not os.path.exists(JSON_FILE):
    with open(JSON_FILE, "w") as f: json.dump([], f)
if not os.path.exists(OBJECTS_JSON):
    with open(OBJECTS_JSON, "w") as f: json.dump([], f)

# ---- Global state ----
person_db           = defaultdict(list)
object_db           = defaultdict(list)
camera_active       = False
camera_mode         = "both"
drone_mode          = False          # <-- Drone mode toggle
rtsp_url            = ""             # <-- RTSP stream URL
motion_level        = 0.0           # <-- estimated inter-frame motion (0-100)
live_training_status = {"status": "idle", "message": "", "success": False, "saved": 0}
active_search_profile = None        # <-- Currently searching for this profile id
last_target_found_time = 0.0        # <-- Track when target was last seen (for polling)
camera_calibration  = None           # <-- Camera calibration params for height estimation
last_target_found_name = ""

# ===============================================
#   LOAD MODELS
# ===============================================
print("[HaWkEye] Loading InsightFace (GPU)...")
face_app = insightface.app.FaceAnalysis(providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=DET_SIZE)

# Initialize Profile Engine
print("[HaWkEye] Initializing Profile Engine...")
profile_engine = ProfileEngine(face_app)

print("[HaWkEye] Loading YOLOv8n (standard)...")
yolo_model_n = YOLO("yolov8n.pt")    # fast, standard mode

print("[HaWkEye] Loading YOLOv8s (drone / high-motion)...")
yolo_model_s = YOLO("yolov8s.pt")    # more accurate, drone mode

print("[HaWkEye] Loading ResNet18 object embedder...")
_device = "cuda" if torch.cuda.is_available() else "cpu"
_resnet  = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
_resnet.fc = torch.nn.Identity()
_resnet.eval().to(_device)
_obj_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# OpenCV DNN face detector (motion-robust, faster than InsightFace for drone)
OPENCV_DNN_PROTO  = os.path.join(os.path.dirname(__file__), "opencv_dnn", "deploy.prototxt")
OPENCV_DNN_MODEL  = os.path.join(os.path.dirname(__file__), "opencv_dnn", "res10_300x300_ssd_iter_140000.caffemodel")
opencv_net = None

def _load_opencv_dnn():
    """Download OpenCV DNN face detection model if missing."""
    global opencv_net
    os.makedirs(os.path.join(os.path.dirname(__file__), "opencv_dnn"), exist_ok=True)
    if not os.path.exists(OPENCV_DNN_PROTO) or not os.path.exists(OPENCV_DNN_MODEL):
        print("Downloading OpenCV DNN face model...")
        import urllib.request
        base = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/"
        try:
            urllib.request.urlretrieve(base + "deploy.prototxt", OPENCV_DNN_PROTO)
            urllib.request.urlretrieve(
                "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
                OPENCV_DNN_MODEL
            )
            print("OpenCV DNN model downloaded.")
        except Exception as e:
            print(f"[WARN] Could not download OpenCV DNN model: {e}")
            return
    try:
        opencv_net = cv2.dnn.readNetFromCaffe(OPENCV_DNN_PROTO, OPENCV_DNN_MODEL)
        if torch.cuda.is_available():
            opencv_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            opencv_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        print("OpenCV DNN face detector loaded (CUDA).")
    except Exception as e:
        print(f"[WARN] OpenCV DNN load failed: {e}")

threading.Thread(target=_load_opencv_dnn, daemon=True).start()

# DeepSORT tracker (for drone mode — identity persistence across frames)
deepsort_tracker = None
if DEEPSORT_AVAILABLE:
    try:
        deepsort_tracker = DeepSort(
            max_age=DRONE_MISSED_FRAMES_LIMIT,
            n_init=2,
            nms_max_overlap=0.7,
            max_cosine_distance=0.4,
            nn_budget=100,
            embedder="mobilenet",
            half=True,
            bgr=True,
        )
        print("DeepSORT tracker loaded.")
    except Exception as e:
        print(f"[WARN] DeepSORT init failed: {e}")
        deepsort_tracker = None

print(f"[HaWkEye] All models ready! Device: {_device}\n")

# ===============================================
#   FRAME PRE-PROCESSING (DRONE)
# ===============================================

# Sharpening kernel — reduces perceived motion blur before inference
_SHARPEN_KERNEL = np.array([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]
], dtype=np.float32)

def deblur_frame(frame: np.ndarray) -> np.ndarray:
    """Apply mild sharpening to reduce motion blur artefacts."""
    return cv2.filter2D(frame, -1, _SHARPEN_KERNEL)

def estimate_motion(prev_gray, curr_gray) -> float:
    """Return inter-frame motion score (0-100). Higher = more movement."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 0.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    return float(np.mean(diff))

def opencv_dnn_detect_faces(frame: np.ndarray, conf_thresh: float = 0.5):
    """
    Detect face bounding boxes using OpenCV DNN SSD model.
    Returns list of (x1, y1, x2, y2) int boxes.
    Runs much faster than InsightFace on blurry/angled aerial shots
    because it is a simpler SSD and tolerates lower resolution inputs.
    """
    if opencv_net is None:
        return []
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                  (300, 300), (104.0, 177.0, 123.0))
    opencv_net.setInput(blob)
    detections = opencv_net.forward()
    boxes = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < conf_thresh:
            continue
        x1 = int(detections[0, 0, i, 3] * w)
        y1 = int(detections[0, 0, i, 4] * h)
        x2 = int(detections[0, 0, i, 5] * w)
        y2 = int(detections[0, 0, i, 6] * h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes

# ===============================================
#   CORE AI FUNCTIONS
# ===============================================

def enroll_face_image(image_cv2, person_name):
    faces = face_app.get(image_cv2)
    if not faces: return 0
    enrolled = 0
    emb = faces[0].normed_embedding
    person_db[person_name].append(emb)
    enrolled += 1
    flipped = cv2.flip(image_cv2, 1)
    f_faces = face_app.get(flipped)
    if f_faces:
        person_db[person_name].append(f_faces[0].normed_embedding)
        enrolled += 1
    return enrolled

def load_all_people():
    person_db.clear()
    with open(JSON_FILE, "r") as f: entries = json.load(f)
    for entry in entries:
        name = entry["name"]
        if "folder" in entry:
            for img_name in entry.get("images", []):
                img = cv2.imread(os.path.join(entry["folder"], img_name))
                if img is not None: enroll_face_image(img, name)
        elif "image" in entry:
            img = cv2.imread(entry["image"])
            if img is not None: enroll_face_image(img, name)

def recognize_faces(faces, use_drone_thresh=False):
    """Match InsightFace detections against person_db."""
    results = []
    thresh = DRONE_SIMILARITY_THRESHOLD if use_drone_thresh else SIMILARITY_THRESHOLD
    if len(person_db) == 0:
        for face in faces:
            results.append(("No Database", 0.0, face.bbox.astype(int)))
        return results

    all_embs  = []
    all_names = []
    for name, embs in person_db.items():
        all_embs.extend(embs)
        all_names.extend([name] * len(embs))
    emb_matrix = np.array(all_embs)

    for face in faces:
        bbox      = face.bbox.astype(int)
        embedding = face.normed_embedding
        norm      = np.linalg.norm(embedding)
        if norm == 0: continue
        sims = np.dot(emb_matrix, embedding / norm)
        person_best = {}
        for i, sim in enumerate(sims):
            n = all_names[i]
            if n not in person_best or sim > person_best[n]:
                person_best[n] = sim
        if person_best:
            best  = max(person_best, key=person_best.get)
            score = person_best[best]
            results.append((best if score >= thresh else "Unknown", float(score), bbox))
        else:
            results.append(("Unknown", 0.0, bbox))
    return results

def recognize_face_crop_deepface(crop_bgr, person_name_hint=None):
    """
    Run DeepFace on a single face crop as a secondary confirmation.
    Returns (name, score) or None if unavailable / no match.
    Used only in drone mode to cross-check uncertain InsightFace results.
    """
    if not DEEPFACE_AVAILABLE or len(person_db) == 0:
        return None
    try:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        # Save temp image for DeepFace
        tmp = "._tmp_crop.jpg"
        pil.save(tmp)
        result = DeepFace.find(img_path=tmp, db_path=DATA_FOLDER,
                               enforce_detection=False, silent=True,
                               model_name="Facenet512", detector_backend="skip")
        if os.path.exists(tmp): os.remove(tmp)
        if result and len(result) > 0 and len(result[0]) > 0:
            row  = result[0].iloc[0]
            identity = str(row.get("identity", ""))
            dist     = float(row.get("distance", 1.0))
            score    = max(0.0, 1.0 - dist)
            # Extract name from path
            name = os.path.splitext(os.path.basename(identity))[0].split("_")[0]
            if score >= 0.50:
                return name, score
    except Exception:
        pass
    return None

def get_object_embedding(pil_image):
    try:
        inp = _obj_transform(pil_image).unsqueeze(0).to(_device)
        with torch.no_grad():
            feat = _resnet(inp).cpu().numpy()[0]
        n = np.linalg.norm(feat)
        return feat / n if n > 0 else feat
    except Exception:
        return None

def enroll_object_image(image_cv2, object_name):
    enrolled = 0
    rgb = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)
    emb = get_object_embedding(Image.fromarray(rgb))
    if emb is not None:
        object_db[object_name].append(emb)
        enrolled += 1
    flipped = cv2.flip(image_cv2, 1)
    emb_f = get_object_embedding(Image.fromarray(cv2.cvtColor(flipped, cv2.COLOR_BGR2RGB)))
    if emb_f is not None:
        object_db[object_name].append(emb_f)
        enrolled += 1
    return enrolled

def load_all_objects():
    object_db.clear()
    with open(OBJECTS_JSON, "r") as f: entries = json.load(f)
    for entry in entries:
        name = entry["name"]
        if "folder" in entry:
            for img_name in entry.get("images", []):
                img = cv2.imread(os.path.join(entry["folder"], img_name))
                if img is not None: enroll_object_image(img, name)
        elif "image" in entry:
            img = cv2.imread(entry["image"])
            if img is not None: enroll_object_image(img, name)

def match_object(crop_cv2):
    if len(object_db) == 0: return None, 0.0
    pil_img = Image.fromarray(cv2.cvtColor(crop_cv2, cv2.COLOR_BGR2RGB))
    emb = get_object_embedding(pil_img)
    if emb is None: return None, 0.0
    all_embs  = [e for embs in object_db.values() for e in embs]
    all_names = [n for n, embs in object_db.items() for _ in embs]
    sims = np.dot(np.array(all_embs), emb)
    obj_best = {}
    for i, sim in enumerate(sims):
        n = all_names[i]
        if n not in obj_best or sim > obj_best[n]:
            obj_best[n] = sim
    if obj_best:
        best = max(obj_best, key=obj_best.get)
        if obj_best[best] >= OBJECT_MATCH_THRESHOLD:
            return best, float(obj_best[best])
    return None, 0.0

# ===============================================
#   TRACKERS
# ===============================================

def bb_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    aA = (boxA[2]-boxA[0]+1)*(boxA[3]-boxA[1]+1)
    aB = (boxB[2]-boxB[0]+1)*(boxB[3]-boxB[1]+1)
    return inter / float(aA + aB - inter)

class FaceTracker:
    """Lightweight IoU-based tracker with confidence decay for multi-person accuracy."""
    def __init__(self, history_length=12):
        self.history_length = history_length
        self.tracks = []

    def update(self, current_detections):
        new_tracks = []
        used_tracks = set()
        for name, score, bbox in current_detections:
            matched_track = None
            best_iou = 0
            matched_idx = -1
            for idx, track in enumerate(self.tracks):
                if idx in used_tracks:
                    continue
                iou = bb_iou(bbox, track['bbox'])
                if iou > best_iou and iou > 0.3:
                    best_iou = iou
                    matched_track = track
                    matched_idx = idx
                    
            if matched_track and matched_idx >= 0:
                used_tracks.add(matched_idx)
                
                if name not in ["Unknown", "No Database"] and score > 0.50:
                    # Strong positive detection: PURGE old Unknown entries
                    # This prevents history contamination after hiding face
                    matched_track['history'] = [
                        n for n in matched_track['history']
                        if n not in ["Unknown", "No Database"]
                    ][-self.history_length:]
                    matched_track['history'].append(name)
                    if score > 0.60:
                        matched_track['history'].append(name)
                    # Use live score directly (don't decay a strong match)
                    matched_track['score'] = score
                    matched_track['live_score'] = score  # track raw live score
                elif name in ["Unknown", "No Database"]:
                    matched_track['history'].append("Unknown")
                    matched_track['score'] = score * 0.3 + matched_track.get('score', 0) * 0.7
                    matched_track['live_score'] = score
                else:
                    matched_track['history'].append(name)
                    matched_track['score'] = score * 0.6 + matched_track.get('score', 0) * 0.4
                    matched_track['live_score'] = score
                    
                # Trim history
                if len(matched_track['history']) > self.history_length:
                    matched_track['history'] = matched_track['history'][-self.history_length:]

                matched_track['bbox'] = bbox
                new_tracks.append(matched_track)
            else:
                new_tracks.append({'history': [name], 'bbox': bbox, 'score': score, 'live_score': score})
                
        self.tracks = new_tracks
        from collections import Counter
        smoothed = []
        for t in self.tracks:
            c = Counter(t['history'])
            most_common, count = c.most_common(1)[0]
            total = len(t['history'])
            live_score = t.get('live_score', t['score'])
            
            # If the live detection is strong (>0.45) and has a real name,
            # ALWAYS trust it regardless of history
            if most_common not in ["Unknown", "No Database"] and live_score >= 0.45:
                smoothed.append((most_common, max(t['score'], live_score), t['bbox']))
            elif most_common not in ["Unknown", "No Database"]:
                unknown_count = sum(1 for n in t['history'] if n in ["Unknown", "No Database"])
                # Only revert to Unknown if > 75% of history is Unknown (was 60% — too aggressive)
                if unknown_count > total * 0.75:
                    most_common = "Unknown"
                    t['score'] = 0.0
                smoothed.append((most_common, t['score'], t['bbox']))
            else:
                smoothed.append((most_common, t['score'], t['bbox']))
        return smoothed

# Name cache for DeepSORT track IDs (drone mode)
_deepsort_id_names = {}   # track_id -> (name, score)

# ===============================================
#   DRAWING
# ===============================================

def draw_results(frame, face_results, object_results, fps, is_drone=False):
    h_frame, w_frame = frame.shape[:2]
    
    for name, score, bbox in face_results:
        x1, y1, x2, y2 = bbox
        
        # Check for VERIFYING state labels
        if name.startswith("[VERIFYING]"):
            # Pulsing cyan border for verification in progress
            pulse = abs(np.sin(time.time() * 3.0))
            color = (int(6 * pulse), int(182 * pulse), int(212 * pulse))
            thick = 2
            label = name
            text_color = (255, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            # Draw progress bar below bbox
            bar_w = x2 - x1
            bar_h = 6
            bar_y = y2 + 4
            cv2.rectangle(frame, (x1, bar_y), (x2, bar_y + bar_h), (50, 50, 50), cv2.FILLED)
            fill_w = int(bar_w * score)  # score = progress 0-1
            cv2.rectangle(frame, (x1, bar_y), (x1 + fill_w, bar_y + bar_h), (6, 182, 212), cv2.FILLED)
            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 6, y1), (40, 40, 40), cv2.FILLED)
            cv2.putText(frame, label, (x1 + 3, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (6, 182, 212), 2)
        elif active_search_profile and name == active_search_profile.get("name", ""):
            # CONFIRMED TARGET — bright green with solid border
            color = (0, 255, 0)
            text_color = (0, 0, 0)
            label = f"[TARGET] {name} {score:.0%}"
            thick = 3
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            # Corner brackets for emphasis
            bl = 20
            cv2.line(frame, (x1, y1), (x1+bl, y1), (0,255,0), 4)
            cv2.line(frame, (x1, y1), (x1, y1+bl), (0,255,0), 4)
            cv2.line(frame, (x2, y1), (x2-bl, y1), (0,255,0), 4)
            cv2.line(frame, (x2, y1), (x2, y1+bl), (0,255,0), 4)
            cv2.line(frame, (x1, y2), (x1+bl, y2), (0,255,0), 4)
            cv2.line(frame, (x1, y2), (x1, y2-bl), (0,255,0), 4)
            cv2.line(frame, (x2, y2), (x2-bl, y2), (0,255,0), 4)
            cv2.line(frame, (x2, y2), (x2, y2-bl), (0,255,0), 4)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 6, y1), color, cv2.FILLED)
            cv2.putText(frame, label, (x1 + 3, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
        else:
            if name in ["Unknown", "No Database"]:
                color = (0, 0, 255)
            elif score >= HIGH_CONFIDENCE_THRESHOLD:
                color = (0, 255, 0)
            else:
                color = (0, 200, 255)
            thick = 2 if score < HIGH_CONFIDENCE_THRESHOLD else 3
            label = f"{name} {score:.2f}"
            text_color = (0, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 6, y1), color, cv2.FILLED)
            cv2.putText(frame, label, (x1 + 3, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

    for name, score, bbox, source in object_results:
        x1, y1, x2, y2 = bbox
        color = (255, 180, 0) if source == "custom" else (255, 255, 0)
        label = f"[OBJ] {name} {score:.2f}" if source == "custom" else f"{name} {score:.0%}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, cv2.FILLED)
        cv2.putText(frame, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    # HUD
    cv2.putText(frame, f"HaWkEye | FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    if is_drone:
        cv2.putText(frame, f"DRONE MODE | Motion: {motion_level:.1f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)
        cv2.rectangle(frame, (2, 2), (w_frame-2, h_frame-2), (0, 100, 255), 3)
    
    # Verifier status overlay (when search is active)
    if active_search_profile:
        v_status = profile_engine.verifier.get_status()
        v_state = v_status["state"]
        v_msg = v_status["message"]
        live_scores = v_status.get("live_scores", {})
        
        if v_state == "scanning":
            stat_color = (0, 165, 255)  # orange
            stat_label = "SCANNING"
        elif v_state == "verifying":
            stat_color = (212, 182, 6)  # cyan-ish
            stat_label = "VERIFYING"
        elif v_state == "confirmed":
            stat_color = (0, 255, 0)
            stat_label = "LOCKED"
        elif v_state == "lost":
            stat_color = (0, 0, 255)
            stat_label = "TARGET LOST"
        else:
            stat_color = (128, 128, 128)
            stat_label = v_state.upper()
        
        # Status bar at bottom
        bar_h = 40
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h_frame - bar_h), (w_frame, h_frame), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, f"[{stat_label}] {v_msg}",
                    (10, h_frame - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, stat_color, 2)
        
        # Progress bar during verification
        if v_state == "verifying":
            prog_w = int(w_frame * v_status["progress"])
            cv2.rectangle(frame, (0, h_frame - bar_h - 4), (prog_w, h_frame - bar_h), (6, 182, 212), cv2.FILLED)
        
        # Per-modality score panel (right side)
        if v_state in ("verifying", "confirmed") and live_scores:
            panel_x = w_frame - 210
            panel_y = 80
            panel_w = 200
            panel_h = 170
            
            # Semi-transparent panel background
            panel_overlay = frame.copy()
            cv2.rectangle(panel_overlay, (panel_x - 5, panel_y - 5),
                         (panel_x + panel_w + 5, panel_y + panel_h + 5),
                         (0, 0, 0), cv2.FILLED)
            cv2.addWeighted(panel_overlay, 0.6, frame, 0.4, 0, frame)
            cv2.rectangle(frame, (panel_x - 5, panel_y - 5),
                         (panel_x + panel_w + 5, panel_y + panel_h + 5),
                         stat_color, 1)
            
            cv2.putText(frame, "BIOMETRIC SCORES", (panel_x, panel_y + 12),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
            
            modality_bars = [
                ("Gait",       live_scores.get("gait", 0),       (46, 204, 113)),
                ("Biomech",    live_scores.get("biomech", 0),     (52, 152, 219)),
                ("Appear",     live_scores.get("appearance", 0),  (155, 89, 182)),
                ("Height",     live_scores.get("height", 0),      (241, 196, 15)),
                ("Ensemble",   live_scores.get("ensemble", 0),    (0, 255, 255)),
            ]
            face_val = live_scores.get("face")
            if face_val is not None:
                modality_bars.insert(4, ("Face", face_val, (231, 76, 60)))
            
            y_off = panel_y + 28
            for label, score, color in modality_bars:
                cv2.putText(frame, f"{label}", (panel_x, y_off + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
                # Bar background
                bar_x = panel_x + 65
                bar_w = panel_w - 100
                cv2.rectangle(frame, (bar_x, y_off), (bar_x + bar_w, y_off + 12),
                             (40, 40, 40), cv2.FILLED)
                # Bar fill
                fill_w = int(bar_w * min(score, 1.0))
                cv2.rectangle(frame, (bar_x, y_off), (bar_x + fill_w, y_off + 12),
                             color, cv2.FILLED)
                # Score text
                cv2.putText(frame, f"{score:.0%}", (bar_x + bar_w + 4, y_off + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                y_off += 22
    
    return frame

# ===============================================
#   VIDEO STREAMING
# ===============================================

class FastCapture:
    """Threaded video capture — supports webcam index OR RTSP URL."""
    def __init__(self, src=0, width=1280, height=720):
        self.src = src
        # Accept RTSP string OR integer camera index
        if isinstance(src, str) and src.startswith("rtsp"):
            self.is_rtsp = True
            self.cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            # RTSP-specific options for low latency
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.is_rtsp = False
            idx = int(src) if isinstance(src, str) else src
            self.cap = cv2.VideoCapture(idx)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

        self.ret     = False
        self.frame   = None
        self.lock    = threading.Lock()
        self.running = True
        self.ret, self.frame = self.cap.read()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret   = ret
                self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is not None:
                # Mirror only for local webcam (not drone/RTSP)
                if not self.is_rtsp and (isinstance(self.src, int) or
                        (isinstance(self.src, str) and self.src.isdigit() and int(self.src) == 0)):
                    return self.ret, cv2.flip(self.frame.copy(), 1)
                return self.ret, self.frame.copy()
            return False, None

    def release(self):
        self.running = False
        self.thread.join(timeout=2)
        self.cap.release()


def generate_video_stream():
    """Main video loop — switches between normal and drone-mode pipelines."""
    global camera_active, camera_mode, drone_mode, motion_level

    tracker      = FaceTracker(history_length=HISTORY_LENGTH)
    cam_src      = rtsp_url if (drone_mode and rtsp_url) else WEBCAM_INDEX
    cap          = FastCapture(cam_src, FRAME_WIDTH, FRAME_HEIGHT)

    # Select YOLO model
    yolo_model = yolo_model_s if drone_mode else yolo_model_n

    frame_count    = 0
    raw_face_results = []
    raw_obj_results  = []
    fps            = 0.0
    prev_time      = time.time()
    prev_gray      = None
    last_yield_time = time.time()   # Track when we last sent a frame to prevent timeout
    consecutive_failures = 0        # Track consecutive read failures for auto-recovery
    MAX_CONSECUTIVE_FAILURES = 150  # ~5 seconds at 30fps before giving up

    # DeepSORT reset for fresh session
    if drone_mode and deepsort_tracker is not None:
        _deepsort_id_names.clear()

    while camera_active:
        ret, frame = cap.read()
        if not ret or frame is None:
            consecutive_failures += 1
            # If too many consecutive failures, try to reopen the camera
            if consecutive_failures > MAX_CONSECUTIVE_FAILURES:
                try:
                    cap.release()
                except Exception:
                    pass
                time.sleep(1)
                cam_src = rtsp_url if (drone_mode and rtsp_url) else WEBCAM_INDEX
                cap = FastCapture(cam_src, FRAME_WIDTH, FRAME_HEIGHT)
                consecutive_failures = 0
            else:
                # Yield a keep-alive frame to prevent browser timeout
                if time.time() - last_yield_time > 0.5:
                    blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(blank, "Reconnecting...", (FRAME_WIDTH//2 - 180, FRAME_HEIGHT//2),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 2)
                    ret_b, buffer = cv2.imencode('.jpg', blank, [cv2.IMWRITE_JPEG_QUALITY, 50])
                    if ret_b:
                        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                        last_yield_time = time.time()
            time.sleep(0.01)
            continue
        
        consecutive_failures = 0  # Reset on successful read

        frame_count += 1

        # ---- Motion estimation ----
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion_level = estimate_motion(prev_gray, gray)
        prev_gray    = gray

        # ---- Adaptive inference interval ----
        # Normal: every 3rd frame. Drone: every frame if motion > 8, else every 2nd
        if drone_mode:
            interval = 1 if motion_level > 8.0 else 2
        else:
            interval = 3

        if frame_count % interval == 0:
            # Pre-process frame in drone mode to reduce blur
            infer_frame = deblur_frame(frame) if drone_mode else frame

            # ======================
            # FACE DETECTION PATH
            # ======================
            if camera_mode in ["faces", "both"]:
                if active_search_profile:
                    # === TEMPORAL VERIFICATION SEARCH ===
                    # Detect all persons, collect their bboxes, then let
                    # profile_engine.process_frame() accumulate evidence
                    # across frames before confirming target identity.
                    results_ps = profile_engine.yolo_det(infer_frame, conf=0.4, verbose=False)
                    person_bboxes = []
                    for rs in results_ps:
                        for idx, cls in enumerate(rs.boxes.cls):
                            if int(cls) == 0:  # Person
                                box = rs.boxes.xyxy[idx].cpu().numpy().astype(int)
                                person_bboxes.append(box)
                    
                    # Process through temporal verifier
                    raw_face_results = profile_engine.process_frame(infer_frame, person_bboxes)
                    
                    # Check if verifier has confirmed target
                    verifier_state = profile_engine.verifier.state
                    if verifier_state == "confirmed":
                        global last_target_found_time, last_target_found_name
                        last_target_found_time = time.time()
                        last_target_found_name = active_search_profile["name"]
                    
                    # Don't run through the normal tracker — verifier handles its own tracking
                    
                else:
                    # Normal Mode Face Pipeline
                    if drone_mode:
                        # --- Primary: InsightFace (accurate) ---
                        faces = face_app.get(infer_frame)
                        raw_face_results = recognize_faces(faces, use_drone_thresh=True)

                        # --- Secondary: OpenCV DNN (catches faces InsightFace misses at angle) ---
                        if opencv_net is not None:
                            extra_boxes = opencv_dnn_detect_faces(infer_frame, conf_thresh=0.45)
                            # Add DNN detections that don't overlap existing results
                            for (ex1, ey1, ex2, ey2) in extra_boxes:
                                overlap = any(
                                    bb_iou([ex1, ey1, ex2, ey2], list(r[2])) > 0.4
                                    for r in raw_face_results
                                )
                                if not overlap:
                                    crop = frame[ey1:ey2, ex1:ex2]
                                    # Try InsightFace embedding on this crop
                                    crop_faces = face_app.get(cv2.resize(crop, (112, 112))) if crop.size > 0 else []
                                    if crop_faces:
                                        sub = recognize_faces(crop_faces, use_drone_thresh=True)
                                        if sub:
                                            name, score, _ = sub[0]
                                            raw_face_results.append((name, score, np.array([ex1, ey1, ex2, ey2])))
                                    else:
                                        raw_face_results.append(("Unknown", 0.0, np.array([ex1, ey1, ex2, ey2])))

                        # --- DeepSORT tracking ---
                        if deepsort_tracker is not None and raw_face_results:
                            ds_dets = []
                            for (name, score, bbox) in raw_face_results:
                                x1, y1, x2, y2 = bbox
                                ds_dets.append(([x1, y1, x2 - x1, y2 - y1], score, name))
                            tracks = deepsort_tracker.update_tracks(ds_dets, frame=frame)
                            smoothed = []
                            for track in tracks:
                                if not track.is_confirmed(): continue
                                tid   = track.track_id
                                ltrb  = track.to_ltrb()
                                bbox  = np.array(ltrb, dtype=int)
                                # Use cached name (sticky labelling across frames)
                                if tid in _deepsort_id_names:
                                    s_name, s_score = _deepsort_id_names[tid]
                                else:
                                    s_name, s_score = track.det_class or "Unknown", track.det_conf or 0.0
                                # Update cache if current detection is more confident
                                det_name = track.det_class or "Unknown"
                                det_conf = track.det_conf or 0.0
                                if det_name != "Unknown" and det_conf > s_score:
                                    _deepsort_id_names[tid] = (det_name, det_conf)
                                    s_name, s_score = det_name, det_conf
                                else:
                                    _deepsort_id_names.setdefault(tid, (s_name, s_score))
                                smoothed.append((s_name, s_score, bbox))
                            raw_face_results = smoothed
                        else:
                            # Fall back to built-in tracker
                            raw_face_results = tracker.update(raw_face_results)
                    else:
                        # Normal mode
                        faces = face_app.get(infer_frame)
                        raw_face_results = recognize_faces(faces, use_drone_thresh=False)
            else:
                raw_face_results = []

            # ======================
            # OBJECT DETECTION PATH
            # ======================
            if camera_mode in ["objects", "both"]:
                raw_obj_results  = []
                conf_thresh      = DRONE_OBJECT_CONF if drone_mode else 0.40
                yolo_results     = yolo_model(infer_frame, conf=conf_thresh, verbose=False,
                                              imgsz=640)
                for r in yolo_results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        cls_name = yolo_model.names[int(box.cls[0])]
                        if cls_name == "person": continue
                        crop = frame[y1:y2, x1:x2]
                        custom_name = None
                        if crop.size > 0 and len(object_db) > 0:
                            custom_name, custom_score = match_object(crop)
                        if custom_name:
                            raw_obj_results.append((custom_name, custom_score, [x1, y1, x2, y2], "custom"))
                        else:
                            raw_obj_results.append((cls_name, float(box.conf[0]), [x1, y1, x2, y2], "yolo"))
            else:
                raw_obj_results = []

        # Normal mode tracker smoothing (drone uses DeepSORT internally)
        # Skip tracker when using temporal verifier (active search) — it handles its own tracking
        if not drone_mode and not active_search_profile:
            raw_face_results = tracker.update(raw_face_results)

        # FPS
        now       = time.time()
        fps       = 1.0 / (now - prev_time) if now - prev_time > 0 else fps
        prev_time = now

        frame = draw_results(frame, raw_face_results, raw_obj_results, fps, is_drone=drone_mode)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret:
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            last_yield_time = time.time()

    cap.release()

# ===============================================
#   FLASK ROUTES
# ===============================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    global camera_active, camera_mode, WEBCAM_INDEX, drone_mode, rtsp_url
    if camera_active: return jsonify({"success": True})
    data         = request.json or {}
    camera_mode  = data.get("mode", "both")
    drone_mode   = bool(data.get("drone_mode", False))
    rtsp_url     = data.get("rtsp_url", "").strip()
    if not drone_mode or not rtsp_url:
        WEBCAM_INDEX = int(data.get("source", 0))
    camera_active = True
    return jsonify({"success": True, "drone_mode": drone_mode})

@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    global camera_active
    camera_active = False
    return jsonify({"success": True})

@app.route('/video_feed')
def video_feed():
    if not camera_active: return "Camera inactive", 400
    resp = Response(generate_video_stream(), mimetype='multipart/x-mixed-replace; boundary=frame')
    # Prevent proxy/browser buffering from killing the stream
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    resp.headers['Connection'] = 'keep-alive'
    return resp

@app.route('/api/camera/heartbeat', methods=['GET'])
def camera_heartbeat():
    """Frontend polls this to check if camera is still active and reconnect if needed."""
    return jsonify({"active": camera_active, "drone_mode": drone_mode, "timestamp": time.time()})

@app.route('/api/drone/toggle', methods=['POST'])
def drone_toggle():
    global drone_mode
    drone_mode = not drone_mode
    return jsonify({"success": True, "drone_mode": drone_mode})

@app.route('/api/drone/status', methods=['GET'])
def drone_status():
    return jsonify({
        "drone_mode":    drone_mode,
        "motion_level":  round(motion_level, 2),
        "rtsp_url":      rtsp_url,
        "deepsort":      deepsort_tracker is not None,
        "deepface":      DEEPFACE_AVAILABLE,
        "opencv_dnn":    opencv_net is not None,
        "osnet":         profile_engine.appearance_engine.model_name != "none",
        "osnet_name":    profile_engine.appearance_engine.model_name,
        "gait_engine":   True,
        "biomech":       True,
        "faiss":         FAISS_AVAILABLE,
        "torchreid":     TORCHREID_AVAILABLE,
        "calibrated":    camera_calibration is not None,
    })

@app.route('/api/people', methods=['GET'])
def get_people():
    return jsonify([{"name": n, "count": len(embs)} for n, embs in person_db.items()])

@app.route('/api/objects', methods=['GET'])
def get_objects():
    return jsonify([{"name": n, "count": len(embs)} for n, embs in object_db.items()])

@app.route('/api/upload/<type>', methods=['POST'])
def upload_files(type):
    name  = request.form.get("name", "").strip()
    files = request.files.getlist("files")
    if not name or not files: return jsonify({"success": False, "error": "Missing name or files"})

    target_folder = DATA_FOLDER if type == "person" else OBJECTS_FOLDER
    target_json   = JSON_FILE   if type == "person" else OBJECTS_JSON
    is_folder     = len(files) > 1
    saved_paths   = []
    success_count = 0

    if is_folder:
        folder_path = os.path.join(target_folder, name)
        os.makedirs(folder_path, exist_ok=True)

    for file in files:
        if file and os.path.splitext(file.filename)[1].lower() in IMAGE_EXTENSIONS:
            filename = secure_filename(file.filename)
            if is_folder:
                dest = os.path.join(target_folder, name, filename)
                file.save(dest)
                img = cv2.imread(dest)
                if img is not None:
                    c = enroll_face_image(img, name) if type == "person" else enroll_object_image(img, name)
                    if c > 0: success_count += 1
                saved_paths.append(filename)
            else:
                ext  = os.path.splitext(filename)[1]
                dest = os.path.join(target_folder, name + ext)
                file.save(dest)
                img  = cv2.imread(dest)
                if img is not None:
                    c = enroll_face_image(img, name) if type == "person" else enroll_object_image(img, name)
                    if c > 0: success_count += 1
                saved_paths = dest

    if success_count > 0:
        with open(target_json, "r") as f: entries = json.load(f)
        if is_folder: entries.append({"name": name, "folder": folder_path, "images": saved_paths})
        else:         entries.append({"name": name, "image": saved_paths})
        with open(target_json, "w") as f: json.dump(entries, f, indent=4)
        return jsonify({"success": True, "embeddings": success_count})
    return jsonify({"success": False, "error": "Failed to process images"})

@app.route('/api/delete/<type>/<name>', methods=['DELETE'])
def delete_entity(type, name):
    target_json = JSON_FILE if type == "person" else OBJECTS_JSON
    target_db   = person_db if type == "person" else object_db
    with open(target_json, "r") as f: entries = json.load(f)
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
    if removed:
        with open(target_json, "w") as f: json.dump(new_entries, f, indent=4)
        if name in target_db: del target_db[name]
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "Not found"})

# --- Live Training (Smart Multi-Person: auto-lock, right-click select, face tracking) ---
train_cap = None
train_cap_lock = threading.Lock()
train_session = {
    "active": False, "name": "", "type": "person", "source": 0,
    "captures": [], "folder": "", "max": 6,
    "flash_until": 0.0,
    "countdown": -1,
    "countdown_until": 0.0,
    "phase": "waiting",       # waiting | selecting | locked | countdown | flash | done
    "locked_embedding": None, # face embedding of the locked target (numpy array)
    "locked_bbox": None,      # last known bbox of locked target
    "all_faces": [],          # list of dicts with bbox,embedding for all detected faces
    "person_count": 0,        # number of persons currently detected
    "awaiting_selection": False,
    "last_capture_time": 0.0,
}

TRAIN_COLORS = [
    (0, 255, 0), (255, 165, 0), (255, 0, 255), (0, 255, 255),
    (255, 255, 0), (128, 0, 255), (0, 128, 255), (255, 128, 0),
]

def bb_iou(boxA, boxB):
    """Compute IoU between two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0

def _open_train_camera(source):
    global train_cap
    with train_cap_lock:
        if train_cap is not None:
            try: train_cap.release()
            except: pass
        train_cap = FastCapture(int(source), FRAME_WIDTH, FRAME_HEIGHT)

def _close_train_camera():
    global train_cap
    with train_cap_lock:
        if train_cap is not None:
            try: train_cap.release()
            except: pass
            train_cap = None

def _detect_all_faces(frame):
    """Detect ALL faces in frame. Returns list of {bbox, embedding}."""
    results = []
    try:
        faces = face_app.get(frame)
        for face in faces:
            bbox = tuple(face.bbox.astype(int))
            emb = face.normed_embedding
            results.append({"bbox": bbox, "embedding": emb})
    except Exception:
        pass
    return results

def _detect_all_objects(frame):
    """Detect all non-person objects. Returns list of {bbox, class_name}."""
    results = []
    try:
        yolo_res = yolo_model_n(frame, conf=0.40, verbose=False, imgsz=640)
        for r in yolo_res:
            for box in r.boxes:
                cls_name = yolo_model_n.names[int(box.cls[0])]
                if cls_name != "person":
                    bbox = tuple(box.xyxy[0].cpu().numpy().astype(int))
                    results.append({"bbox": bbox, "class_name": cls_name})
    except Exception:
        pass
    return results

def _find_locked_person(all_faces, locked_emb):
    """Find the locked person among detected faces using embedding similarity.
    Returns (matched_face, similarity) or (None, 0)."""
    if locked_emb is None or len(all_faces) == 0:
        return None, 0.0
    best_match = None
    best_sim = 0.0
    norm = np.linalg.norm(locked_emb)
    if norm == 0:
        return None, 0.0
    for face in all_faces:
        sim = float(np.dot(face["embedding"], locked_emb / norm))
        if sim > best_sim:
            best_sim = sim
            best_match = face
    if best_sim >= 0.35:
        return best_match, best_sim
    return None, 0.0

def _auto_capture_loop():
    """Background thread: smart multi-person auto-capture loop.
    Best case:  1 person -> auto-lock, capture every 1.5s
    Medium case: 2+ persons -> wait for right-click selection
    Worst case: locked person tracked via embedding even when others enter
    """
    global live_training_status
    time.sleep(1.0)
    is_person = train_session["type"] == "person"
    search_label = "face" if is_person else "object"
    live_training_status["message"] = f"Searching for {search_label}..."

    while train_session["active"] and len(train_session["captures"]) < train_session["max"]:

        # === PHASE: WAITING ===
        if train_session["phase"] == "waiting":
            train_session["locked_embedding"] = None
            train_session["locked_bbox"] = None
            train_session["all_faces"] = []
            train_session["person_count"] = 0
            train_session["awaiting_selection"] = False
            captured = len(train_session["captures"])
            live_training_status["message"] = f"Photo {captured+1}/{train_session['max']} — Looking for {search_label}..."

            while train_session["active"] and train_session["phase"] == "waiting":
                with train_cap_lock:
                    if train_cap is None: time.sleep(0.1); continue
                    ret, frame = train_cap.read()
                if not ret or frame is None: time.sleep(0.05); continue

                if is_person:
                    faces = _detect_all_faces(frame)
                    train_session["all_faces"] = faces
                    train_session["person_count"] = len(faces)
                    if len(faces) == 1:
                        train_session["locked_embedding"] = faces[0]["embedding"].copy()
                        train_session["locked_bbox"] = faces[0]["bbox"]
                        train_session["phase"] = "locked"
                        train_session["last_capture_time"] = 0.0
                        live_training_status["message"] = "Face locked! Auto-capturing..."
                    elif len(faces) >= 2:
                        train_session["phase"] = "selecting"
                        train_session["awaiting_selection"] = True
                        live_training_status["message"] = f"{len(faces)} faces — Right-click on the target"
                else:
                    objects = _detect_all_objects(frame)
                    if len(objects) >= 1:
                        train_session["locked_bbox"] = objects[0]["bbox"]
                        train_session["phase"] = "locked"
                        train_session["last_capture_time"] = 0.0
                time.sleep(0.2)

        # === PHASE: SELECTING (multi-person, waiting for right-click) ===
        elif train_session["phase"] == "selecting":
            while train_session["active"] and train_session["phase"] == "selecting":
                with train_cap_lock:
                    if train_cap is None: time.sleep(0.1); continue
                    ret, frame = train_cap.read()
                if not ret or frame is None: time.sleep(0.05); continue

                if is_person:
                    faces = _detect_all_faces(frame)
                    train_session["all_faces"] = faces
                    train_session["person_count"] = len(faces)
                    if len(faces) == 0:
                        train_session["phase"] = "waiting"
                        train_session["awaiting_selection"] = False
                        live_training_status["message"] = "Faces lost — scanning..."
                    elif len(faces) == 1:
                        train_session["locked_embedding"] = faces[0]["embedding"].copy()
                        train_session["locked_bbox"] = faces[0]["bbox"]
                        train_session["phase"] = "locked"
                        train_session["awaiting_selection"] = False
                        train_session["last_capture_time"] = 0.0
                        live_training_status["message"] = "Only one face — auto-locked!"
                    else:
                        live_training_status["message"] = f"{len(faces)} faces — Right-click on the target"
                time.sleep(0.2)

        # === PHASE: LOCKED (auto-capture every 1.5s) ===
        elif train_session["phase"] == "locked":
            first_capture = len(train_session["captures"]) == 0
            # Do 3-2-1 countdown only for the very first capture
            if first_capture and train_session["active"]:
                train_session["phase"] = "countdown"
                captured_n = len(train_session["captures"])
                live_training_status["message"] = f"Photo {captured_n+1}/{train_session['max']} — Hold still!"
                for i in range(3, 0, -1):
                    if not train_session["active"]: break
                    train_session["countdown"] = i
                    train_session["countdown_until"] = time.time() + 1.0
                    time.sleep(1.0)
                train_session["countdown"] = -1
                if not train_session["active"]: break
                train_session["phase"] = "locked"

            while train_session["active"] and train_session["phase"] == "locked" and len(train_session["captures"]) < train_session["max"]:
                with train_cap_lock:
                    if train_cap is None: time.sleep(0.1); continue
                    ret, frame = train_cap.read()
                if not ret or frame is None: time.sleep(0.05); continue

                now = time.time()

                if is_person:
                    faces = _detect_all_faces(frame)
                    train_session["all_faces"] = faces
                    train_session["person_count"] = len(faces)
                    matched, sim = _find_locked_person(faces, train_session["locked_embedding"])
                    if matched is not None:
                        train_session["locked_bbox"] = matched["bbox"]
                        # Running average for robustness
                        train_session["locked_embedding"] = 0.8 * train_session["locked_embedding"] + 0.2 * matched["embedding"]
                        norm = np.linalg.norm(train_session["locked_embedding"])
                        if norm > 0:
                            train_session["locked_embedding"] = train_session["locked_embedding"] / norm
                    else:
                        live_training_status["message"] = "Target lost — waiting for return..."
                        time.sleep(0.3)
                        continue

                # Auto-capture every 1.5s
                if now - train_session["last_capture_time"] >= 1.5:
                    train_session["flash_until"] = time.time() + 0.35
                    name = train_session["name"]
                    idx = len(train_session["captures"]) + 1
                    img_name = f"{name}_{idx}.jpg"
                    p = os.path.join(train_session["folder"], img_name)
                    
                    # CROP THE FRAME to the target's bounding box so we don't save other faces!
                    if train_session.get("locked_bbox") is not None:
                        bx1, by1, bx2, by2 = train_session["locked_bbox"]
                        fh, fw = frame.shape[:2]
                        # Add a 30% padding around the face for better enrollment
                        pad_w = int((bx2 - bx1) * 0.3)
                        pad_h = int((by2 - by1) * 0.3)
                        x1 = max(0, bx1 - pad_w)
                        y1 = max(0, by1 - pad_h)
                        x2 = min(fw, bx2 + pad_w)
                        y2 = min(fh, by2 + pad_h)
                        
                        save_frame = frame[y1:y2, x1:x2]
                        if save_frame.size > 0:
                            cv2.imwrite(p, save_frame)
                        else:
                            cv2.imwrite(p, frame)  # fallback
                    else:
                        cv2.imwrite(p, frame)  # fallback if no bbox
                        
                    train_session["captures"].append((p, img_name))
                    train_session["last_capture_time"] = time.time()
                    live_training_status["message"] = f"Captured {idx}/{train_session['max']}! Adjust your pose..."
                    live_training_status["saved"] = idx
                    if idx >= train_session["max"]:
                        break
                    time.sleep(0.5)

                time.sleep(0.08)
        else:
            time.sleep(0.1)

    # --- Done ---
    if len(train_session["captures"]) > 0:
        train_session["phase"] = "done"
        _process_train_captures()
    else:
        _close_train_camera()
        train_session["active"] = False
        live_training_status = {"status": "idle", "message": "No captures taken.", "success": False, "saved": 0}


def _generate_train_feed():
    """MJPEG stream with multi-person bounding boxes, locked target, countdown & flash."""
    while train_session["active"]:
        with train_cap_lock:
            if train_cap is None:
                time.sleep(0.03)
                continue
            ret, frame = train_cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        display = frame.copy()
        h, w = display.shape[:2]
        now = time.time()
        captured = len(train_session["captures"])
        mx = train_session["max"]
        phase = train_session["phase"]

        # --- Photo count badge ---
        badge = f"{captured}/{mx} Photos"
        cv2.rectangle(display, (w - 220, 12), (w - 14, 56), (0, 0, 0), cv2.FILLED)
        cv2.rectangle(display, (w - 220, 12), (w - 14, 56), (6, 182, 212), 2)
        cv2.putText(display, badge, (w - 210, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (6, 182, 212), 2)

        # --- Viewfinder brackets ---
        blen = 40; thick = 3; vf_color = (6, 182, 212)
        cv2.line(display, (20, 20), (20+blen, 20), vf_color, thick)
        cv2.line(display, (20, 20), (20, 20+blen), vf_color, thick)
        cv2.line(display, (w-20, 20), (w-20-blen, 20), vf_color, thick)
        cv2.line(display, (w-20, 20), (w-20, 20+blen), vf_color, thick)
        cv2.line(display, (20, h-20), (20+blen, h-20), vf_color, thick)
        cv2.line(display, (20, h-20), (20, h-20-blen), vf_color, thick)
        cv2.line(display, (w-20, h-20), (w-20-blen, h-20), vf_color, thick)
        cv2.line(display, (w-20, h-20), (w-20, h-20-blen), vf_color, thick)

        # --- Draw all detected faces ---
        if phase in ("selecting", "locked", "countdown"):
            all_faces = train_session.get("all_faces", [])
            locked_bbox = train_session.get("locked_bbox")
            for i, face_info in enumerate(all_faces):
                bx1, by1, bx2, by2 = face_info["bbox"]
                is_locked = False
                if locked_bbox is not None:
                    is_locked = bb_iou([bx1,by1,bx2,by2], list(locked_bbox)) > 0.3
                if is_locked:
                    cv2.rectangle(display, (bx1,by1), (bx2,by2), (0,255,0), 3)
                    cv2.rectangle(display, (bx1,by1-28), (bx1+120,by1), (0,255,0), cv2.FILLED)
                    cv2.putText(display, "LOCKED", (bx1+4,by1-7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 2)
                elif phase == "selecting":
                    color = TRAIN_COLORS[i % len(TRAIN_COLORS)]
                    cv2.rectangle(display, (bx1,by1), (bx2,by2), color, 2)
                    cv2.rectangle(display, (bx1,by1-28), (bx1+45,by1), color, cv2.FILLED)
                    cv2.putText(display, f"#{i+1}", (bx1+4,by1-7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 2)
                else:
                    cv2.rectangle(display, (bx1,by1), (bx2,by2), (100,100,100), 1)

        # --- Scanning text ---
        if phase == "waiting" and train_session["person_count"] == 0:
            scan_text = "Scanning for face..." if train_session["type"] == "person" else "Scanning for object..."
            alpha_pulse = abs(np.sin(now * 2.5))
            tc = (int(6*alpha_pulse), int(182*alpha_pulse), int(212*alpha_pulse))
            (stw, _), _ = cv2.getTextSize(scan_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            cv2.putText(display, scan_text, ((w-stw)//2, h//2), cv2.FONT_HERSHEY_SIMPLEX, 0.85, tc, 2)

        # --- Selection banner ---
        if phase == "selecting":
            bnr = display.copy()
            cv2.rectangle(bnr, (0, 0), (w, 45), (0, 0, 0), cv2.FILLED)
            cv2.addWeighted(bnr, 0.7, display, 0.3, 0, display)
            cv2.putText(display, "RIGHT-CLICK on the target person", (w//2-230, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)

        # --- Countdown overlay ---
        cd = train_session["countdown"]
        if cd > 0 and now < train_session["countdown_until"]:
            ocd = display.copy()
            cv2.rectangle(ocd, (0, 0), (w, h), (0, 0, 0), cv2.FILLED)
            cv2.addWeighted(ocd, 0.4, display, 0.6, 0, display)
            t = str(cd)
            (twc, thc), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 6.0, 8)
            cx, cy = (w-twc)//2, (h+thc)//2
            cv2.putText(display, t, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 6.0, (6,182,212), 8, cv2.LINE_AA)
            cv2.putText(display, "Hold Still!", (w//2-90, cy+60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)

        # --- Flash overlay ---
        if now < train_session["flash_until"]:
            af = min(1.0, (train_session["flash_until"] - now) / 0.35)
            white = np.full_like(display, 255)
            cv2.addWeighted(white, af*0.85, display, 1-af*0.85, 0, display)

        # --- Bottom bar ---
        ob = display.copy()
        cv2.rectangle(ob, (0, h-50), (w, h), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(ob, 0.6, display, 0.4, 0, display)
        if captured >= mx: inst = "All photos captured! Processing..."
        elif phase == "waiting": inst = "Position yourself in front of the camera"
        elif phase == "selecting": inst = f"{train_session['person_count']} people — Right-click to select"
        elif phase == "locked": inst = f"Target locked — auto-capturing ({captured}/{mx})"
        elif phase == "countdown": inst = "Countdown! Hold still..."
        else: inst = f"Capturing photo {captured+1} of {mx}"
        cv2.putText(display, inst, (20, h-16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        ret_e, buf = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ret_e:
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        time.sleep(0.033)


def _process_train_captures():
    """Enroll all captured images and update JSON."""
    global live_training_status
    name = train_session["name"]
    type_ = train_session["type"]
    live_training_status["message"] = "Processing images..."

    success_count = 0
    saved_names = []
    for fp, fn in train_session["captures"]:
        img = cv2.imread(fp)
        if img is not None:
            c = enroll_face_image(img, name) if type_ == "person" else enroll_object_image(img, name)
            if c > 0:
                success_count += 1
                saved_names.append(fn)

    if success_count > 0:
        target_json = JSON_FILE if type_ == "person" else OBJECTS_JSON
        with open(target_json, "r") as f: entries = json.load(f)
        entries.append({"name": name, "folder": train_session["folder"], "images": saved_names})
        with open(target_json, "w") as f: json.dump(entries, f, indent=4)
        live_training_status = {"status": "idle", "message": "Done", "success": True, "saved": success_count}
    else:
        live_training_status = {"status": "idle", "message": "No valid features found.", "success": False, "saved": 0}

    _close_train_camera()
    train_session["active"] = False
    train_session["captures"] = []

@app.route('/api/train/live/start', methods=['POST'])
def live_train_start():
    global live_training_status
    req    = request.json
    name   = req.get("name")
    type_  = req.get("type", "person")
    source = int(req.get("source", 0))
    if not name: return jsonify({"success": False, "error": "No name provided"})
    if train_session["active"]: return jsonify({"success": False, "error": "Training already in progress"})

    target_folder = os.path.join(DATA_FOLDER if type_ == "person" else OBJECTS_FOLDER, name)
    os.makedirs(target_folder, exist_ok=True)

    train_session["active"] = True
    train_session["name"] = name
    train_session["type"] = type_
    train_session["source"] = source
    train_session["captures"] = []
    train_session["folder"] = target_folder
    train_session["max"] = 6
    train_session["flash_until"] = 0.0
    train_session["countdown"] = -1
    train_session["countdown_until"] = 0.0
    train_session["phase"] = "waiting"
    train_session["locked_embedding"] = None
    train_session["locked_bbox"] = None
    train_session["all_faces"] = []
    train_session["person_count"] = 0
    train_session["awaiting_selection"] = False
    train_session["last_capture_time"] = 0.0

    live_training_status = {"status": "running", "message": "Opening camera...", "success": False, "saved": 0}
    _open_train_camera(source)
    threading.Thread(target=_auto_capture_loop, daemon=True).start()
    return jsonify({"success": True})

@app.route('/train_feed')
def train_feed():
    """MJPEG stream for the live training camera preview."""
    if not train_session["active"]: return "Training not active", 400
    resp = Response(_generate_train_feed(), mimetype='multipart/x-mixed-replace; boundary=frame')
    resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['Expires'] = '0'
    resp.headers['Connection'] = 'keep-alive'
    return resp

@app.route('/api/train/live/select', methods=['POST'])
def live_train_select():
    """Right-click target selection: receives {x_pct, y_pct} (0-1 range) and locks that face."""
    if not train_session["active"] or train_session["phase"] != "selecting":
        return jsonify({"success": False, "error": "Not in selection mode"})
    data = request.json
    x_pct = data.get("x_pct", 0.5)
    y_pct = data.get("y_pct", 0.5)
    
    # Use actual frame dimensions from camera
    frame_w, frame_h = FRAME_WIDTH, FRAME_HEIGHT
    with train_cap_lock:
        if train_cap is not None:
            try:
                actual_w = int(train_cap.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_h = int(train_cap.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if actual_w > 0 and actual_h > 0:
                    frame_w, frame_h = actual_w, actual_h
            except:
                pass
                
    click_x = int(x_pct * frame_w)
    click_y = int(y_pct * frame_h)
    
    all_faces = train_session.get("all_faces", [])
    if len(all_faces) == 0:
        return jsonify({"success": False, "error": "No faces detected. Try again."})
        
    # 1. First try: check if click is inside any bbox (with generous padding)
    PAD = 40  # extra pixels of hit area around each bbox
    for face_info in all_faces:
        bx1, by1, bx2, by2 = face_info["bbox"]
        if (bx1 - PAD) <= click_x <= (bx2 + PAD) and (by1 - PAD) <= click_y <= (by2 + PAD):
            train_session["locked_embedding"] = face_info["embedding"].copy()
            train_session["locked_bbox"] = face_info["bbox"]
            train_session["phase"] = "locked"
            train_session["awaiting_selection"] = False
            train_session["last_capture_time"] = 0.0
            return jsonify({"success": True, "message": "Target selected and locked!"})
            
    # 2. Fallback: select nearest face
    best_dist = float('inf')
    best_face = None
    for face_info in all_faces:
        bx1, by1, bx2, by2 = face_info["bbox"]
        cx = (bx1 + bx2) / 2
        cy = (by1 + by2) / 2
        dist = ((click_x - cx) ** 2 + (click_y - cy) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_face = face_info
            
    if best_face is not None and best_dist < frame_w * 0.4:
        train_session["locked_embedding"] = best_face["embedding"].copy()
        train_session["locked_bbox"] = best_face["bbox"]
        train_session["phase"] = "locked"
        train_session["awaiting_selection"] = False
        train_session["last_capture_time"] = 0.0
        return jsonify({"success": True, "message": "Nearest face selected and locked!"})
        
    return jsonify({"success": False, "error": "No face near that position. Try again."})

@app.route('/api/train/live/stop', methods=['POST'])
def live_train_stop():
    """Stop training session — process whatever was captured."""
    if not train_session["active"]:
        return jsonify({"success": False, "error": "No active session"})
    train_session["active"] = False
    time.sleep(0.5)
    if len(train_session["captures"]) > 0:
        threading.Thread(target=_process_train_captures, daemon=True).start()
    else:
        global live_training_status
        _close_train_camera()
        live_training_status = {"status": "idle", "message": "Cancelled", "success": False, "saved": 0}
    return jsonify({"success": True})

@app.route('/api/train/live/status', methods=['GET'])
def live_train_status():
    return jsonify({
        **live_training_status,
        "captured": len(train_session["captures"]),
        "max": train_session["max"],
        "active": train_session["active"],
        "phase": train_session.get("phase", "waiting"),
        "person_count": train_session.get("person_count", 0),
        "awaiting_selection": train_session.get("awaiting_selection", False)
    })

# ===============================================
#   PROFILES ROUTES
# ===============================================

@app.route('/api/profile/upload', methods=['POST'])
def profile_upload():
    name = request.form.get("name", "").strip()
    file = request.files.get("video")
    if not name or not file: return jsonify({"success": False, "error": "Missing name or video"})
    
    filename = secure_filename(file.filename)
    tgt = os.path.join(profile_engine.PROFILES_DIR, filename)
    file.save(tgt)
    
    job_id = profile_engine.start_video_processing(tgt, name)
    return jsonify({"success": True, "job_id": job_id})

@app.route('/api/profile/status/<job_id>', methods=['GET'])
def profile_status(job_id):
    status = profile_engine.get_job_status(job_id)
    return jsonify(status)
    
@app.route('/api/profiles', methods=['GET'])
def get_profiles():
    try:
        with open(profile_engine.PROFILES_JSON, "r") as f:
            db = json.load(f)
        return jsonify(db)
    except:
        return jsonify([])
        
@app.route('/api/delete/profile/<profile_id>', methods=['DELETE'])
def delete_profile(profile_id):
    try:
        with open(profile_engine.PROFILES_JSON, "r") as f:
            db = json.load(f)
        new_db = []
        for p in db:
            if p["id"] == profile_id:
                if p.get("embeddings_file") and os.path.exists(p["embeddings_file"]):
                    os.remove(p["embeddings_file"])
            else:
                new_db.append(p)
        with open(profile_engine.PROFILES_JSON, "w") as f:
            json.dump(new_db, f, indent=4)
            
        global active_search_profile
        if active_search_profile and active_search_profile["id"] == profile_id:
            active_search_profile = None
            
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/profile/search', methods=['POST'])
def profile_search():
    global active_search_profile
    data = request.json or {}
    action = data.get("action")
    
    if action == "start":
        profile_id = data.get("profile_id")
        with open(profile_engine.PROFILES_JSON, "r") as f:
            db = json.load(f)
        for p in db:
            if p["id"] == profile_id:
                active_search_profile = p
                # Initialize the temporal verifier for this target
                profile_engine.start_search(p)
                return jsonify({"success": True, "target": p["name"]})
        return jsonify({"success": False, "error": "Profile not found"})
        
    elif action == "stop":
        active_search_profile = None
        profile_engine.stop_search()
        return jsonify({"success": True})
        
    return jsonify({"success": False, "error": "Invalid action"})

@app.route('/api/camera/calibration', methods=['POST'])
def set_calibration():
    """Set camera calibration parameters for height estimation."""
    global camera_calibration
    data = request.json or {}
    focal = data.get("focal_length_px", 0)
    cam_h = data.get("camera_height_m", 0)
    tilt = data.get("camera_tilt_deg", 0)
    
    if focal > 0 and cam_h > 0:
        camera_calibration = {
            "focal_length_px": float(focal),
            "camera_height_m": float(cam_h),
            "camera_tilt_deg": float(tilt),
        }
        profile_engine.update_camera_calibration(camera_calibration)
        return jsonify({"success": True, "calibrated": True})
    else:
        camera_calibration = None
        profile_engine.update_camera_calibration(None)
        return jsonify({"success": True, "calibrated": False})

@app.route('/api/camera/calibration', methods=['GET'])
def get_calibration():
    return jsonify({"calibration": camera_calibration, "calibrated": camera_calibration is not None})

@app.route('/api/match/log', methods=['GET'])
def get_match_log():
    """Returns recent match events."""
    return jsonify(profile_engine.match_log[-20:])

@app.route('/api/target/found', methods=['GET'])
def target_found():
    global last_target_found_time, last_target_found_name
    if time.time() - last_target_found_time < 2.0:
        return jsonify({"found": True, "name": last_target_found_name})
    return jsonify({"found": False})

@app.route('/api/target/verify_status', methods=['GET'])
def target_verify_status():
    """Returns the current verification state for the active target search."""
    if not active_search_profile:
        return jsonify({"active": False})
    status = profile_engine.verifier.get_status()
    status["active"] = True
    status["target_name"] = active_search_profile.get("name", "")
    return jsonify(status)

@app.route('/api/system/models', methods=['GET'])
def system_models():
    """Returns status of all loaded models."""
    return jsonify({
        "insightface": True,
        "yolo_det": True,
        "yolo_pose": True,
        "osnet": profile_engine.appearance_engine.model_name,
        "gait_deepgaitv2": True,
        "gait_gl": profile_engine.gait_engine.gait_gl is not None,
        "gait_former": profile_engine.gait_engine.gait_former is not None,
        "biomech": True,
        "height_calibrated": camera_calibration is not None,
        "faiss": FAISS_AVAILABLE,
        "deepsort": deepsort_tracker is not None,
        "opencv_dnn": opencv_net is not None,
        "deepface": DEEPFACE_AVAILABLE,
        "torchreid": TORCHREID_AVAILABLE,
        "profiles_count": profile_engine.vector_db.get_profile_count(),
    })

if __name__ == "__main__":
    load_all_people()
    load_all_objects()
    print("[HaWkEye] Startup complete. Running server at http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
