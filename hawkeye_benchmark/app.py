"""
HaWkEye Benchmark — Accuracy & Precision Testing Dashboard
============================================================
Uses the FULL HaWkEye pipeline for crowd + blur + noise stress testing.
"""

import os, sys, cv2, json, time, uuid, base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename

# Add parent dir to path so we can import HaWkEye modules
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PARENT_DIR)
os.chdir(PARENT_DIR)

import insightface
import torch
from torchvision import models, transforms
from PIL import Image
from ultralytics import YOLO
from appearance_engine import AppearanceEngine

# ══════════════════════════════════════════════════════════
#   FLASK APP
# ══════════════════════════════════════════════════════════
app = Flask(__name__,
    template_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates'),
    static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static'))

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════
#   LOAD ALL HAWKEYE MODELS
# ══════════════════════════════════════════════════════════
print("[Benchmark] Loading InsightFace...")
face_app = insightface.app.FaceAnalysis(providers=['CUDAExecutionProvider','CPUExecutionProvider'])
face_app.prepare(ctx_id=0, det_size=(640,640))

print("[Benchmark] Loading YOLOv8n...")
yolo_model = YOLO("yolov8n.pt")

print("[Benchmark] Loading AppearanceEngine (OSNet)...")
appear_engine = AppearanceEngine()

print("[Benchmark] Loading ResNet18 embedder...")
_device = "cuda" if torch.cuda.is_available() else "cpu"
_resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
_resnet.fc = torch.nn.Identity()
_resnet.eval().to(_device)
_obj_tf = transforms.Compose([
    transforms.Resize((224,224)), transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# OpenCV DNN face detector
PROTO = os.path.join(PARENT_DIR, "opencv_dnn", "deploy.prototxt")
MODEL = os.path.join(PARENT_DIR, "opencv_dnn", "res10_300x300_ssd_iter_140000.caffemodel")
opencv_net = None
if os.path.exists(PROTO) and os.path.exists(MODEL):
    opencv_net = cv2.dnn.readNetFromCaffe(PROTO, MODEL)
    print("[Benchmark] OpenCV DNN face detector loaded.")

print(f"[Benchmark] All models ready! Device: {_device}")

# ══════════════════════════════════════════════════════════
#   STATE
# ══════════════════════════════════════════════════════════
state = {
    "target_name": None,
    "target_face_embs": [],
    "target_appear_embs": [],
    "target_img_path": None,
    "last_crowd_img": None,
    "last_detections": [],
    "last_result_path": None,
}

# ══════════════════════════════════════════════════════════
#   HELPERS
# ══════════════════════════════════════════════════════════
def cv2_to_b64(img, quality=90):
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf).decode()

def opencv_dnn_faces(frame, conf=0.5):
    if opencv_net is None: return []
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame,(300,300)),1.0,(300,300),(104,177,123))
    opencv_net.setInput(blob)
    dets = opencv_net.forward()
    boxes = []
    for i in range(dets.shape[2]):
        c = float(dets[0,0,i,2])
        if c < conf: continue
        x1 = max(0, int(dets[0,0,i,3]*w))
        y1 = max(0, int(dets[0,0,i,4]*h))
        x2 = min(w, int(dets[0,0,i,5]*w))
        y2 = min(h, int(dets[0,0,i,6]*h))
        if x2>x1 and y2>y1: boxes.append((x1,y1,x2,y2))
    return boxes

def bb_iou(a, b):
    xA=max(a[0],b[0]); yA=max(a[1],b[1])
    xB=min(a[2],b[2]); yB=min(a[3],b[3])
    inter=max(0,xB-xA)*max(0,yB-yA)
    aA=(a[2]-a[0])*(a[3]-a[1]); aB=(b[2]-b[0])*(b[3]-b[1])
    return inter/float(aA+aB-inter) if (aA+aB-inter)>0 else 0

def get_obj_emb(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    inp = _obj_tf(Image.fromarray(rgb)).unsqueeze(0).to(_device)
    with torch.no_grad(): f = _resnet(inp).cpu().numpy()[0]
    n = np.linalg.norm(f)
    return f/n if n>0 else f

def apply_degradation(img, blur_k=0, noise_std=0, scale_pct=100):
    """Apply blur, noise, and resolution degradation."""
    out = img.copy()
    # Scale down then back up
    if scale_pct < 100:
        h, w = out.shape[:2]
        new_w = max(16, int(w * scale_pct / 100))
        new_h = max(16, int(h * scale_pct / 100))
        out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_AREA)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    # Gaussian blur
    if blur_k > 0:
        k = blur_k * 2 + 1
        out = cv2.GaussianBlur(out, (k, k), 0)
    # Gaussian noise
    if noise_std > 0:
        noise = np.random.normal(0, noise_std, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out

# ══════════════════════════════════════════════════════════
#   FULL PIPELINE SEARCH
# ══════════════════════════════════════════════════════════
def run_pipeline_search(crowd_img, threshold=0.32):
    """Run the full HaWkEye multi-model pipeline on a crowd image."""
    if not state["target_face_embs"]:
        return [], crowd_img

    target_embs = np.array(state["target_face_embs"])
    target_appear = state["target_appear_embs"]

    # 1) YOLO person detection
    yolo_res = yolo_model(crowd_img, conf=0.3, verbose=False, imgsz=640)
    person_boxes = []
    for r in yolo_res:
        for idx, cls in enumerate(r.boxes.cls):
            if int(cls) == 0:
                box = r.boxes.xyxy[idx].cpu().numpy().astype(int)
                person_boxes.append(box)

    # 2) For each person: face + appearance matching
    detections = []
    h_img, w_img = crowd_img.shape[:2]

    for pbox in person_boxes:
        px1, py1, px2, py2 = pbox
        px1, py1 = max(0,px1), max(0,py1)
        px2, py2 = min(w_img,px2), min(h_img,py2)
        person_crop = crowd_img[py1:py2, px1:px2]
        if person_crop.size == 0: continue

        # Face score
        face_score = 0.0
        face_detected = False
        faces = face_app.get(person_crop)
        if faces:
            face_detected = True
            emb = faces[0].normed_embedding
            n = np.linalg.norm(emb)
            if n > 0:
                sims = np.dot(target_embs, emb / n)
                face_score = float(np.max(sims))

        # Also try OpenCV DNN on this crop
        if not face_detected and opencv_net is not None:
            dnn_boxes = opencv_dnn_faces(person_crop, conf=0.4)
            for (dx1,dy1,dx2,dy2) in dnn_boxes:
                face_crop = person_crop[dy1:dy2, dx1:dx2]
                if face_crop.size == 0: continue
                try:
                    resized = cv2.resize(face_crop, (112,112))
                    sub_faces = face_app.get(resized)
                    if sub_faces:
                        face_detected = True
                        emb = sub_faces[0].normed_embedding
                        n = np.linalg.norm(emb)
                        if n > 0:
                            sims = np.dot(target_embs, emb / n)
                            face_score = max(face_score, float(np.max(sims)))
                except: pass

        # Appearance score
        appear_score = 0.0
        app_emb = appear_engine.extract_embedding(person_crop)
        if app_emb is not None and target_appear:
            for ta in target_appear:
                s = AppearanceEngine.compute_similarity(app_emb, ta)
                appear_score = max(appear_score, s)

        # Fused score
        if face_detected and face_score > 0:
            fused = face_score * 0.65 + appear_score * 0.35
        else:
            fused = appear_score * 0.5

        is_match = fused >= threshold
        label = state["target_name"] if is_match else "Unknown"

        detections.append({
            "label": label,
            "is_match": is_match,
            "face_score": round(float(face_score)*100, 1),
            "appear_score": round(float(appear_score)*100, 1),
            "fused_score": round(float(fused)*100, 1),
            "face_detected": face_detected,
            "bbox": [int(px1),int(py1),int(px2),int(py2)],
        })

    # Sort by fused_score desc
    detections.sort(key=lambda d: d["fused_score"], reverse=True)
    return detections, crowd_img

def draw_results_on_image(img, detections, highlight_idx=None):
    """Draw bounding boxes on matched detections only."""
    output = img.copy()
    h_img, w_img = output.shape[:2]

    for i, det in enumerate(detections):
        if not det["is_match"]: continue
        if highlight_idx is not None and i != highlight_idx: continue

        x1,y1,x2,y2 = det["bbox"]
        fused = det["fused_score"]
        face_s = det["face_score"]
        app_s = det["appear_score"]

        # Green glow
        overlay = output.copy()
        cv2.rectangle(overlay, (x1-2,y1-2),(x2+2,y2+2),(0,255,0), -1)
        cv2.addWeighted(overlay, 0.08, output, 0.92, 0, output)

        # Main box
        cv2.rectangle(output, (x1,y1),(x2,y2),(0,255,0),3)

        # Corner brackets
        bl = min(25, (x2-x1)//4, (y2-y1)//4)
        for cx,cy,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(output,(cx,cy),(cx+bl*dx,cy),(0,255,0),4)
            cv2.line(output,(cx,cy),(cx,cy+bl*dy),(0,255,0),4)

        # Label
        label = f"{det['label']} | Fused: {fused:.1f}%"
        sub = f"Face: {face_s:.1f}% | Appear: {app_s:.1f}%"
        (tw,th),_ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(output, (x1,y1-th-22),(x1+tw+10,y1),(0,200,0),cv2.FILLED)
        cv2.putText(output, label, (x1+5,y1-12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 2)

        (tw2,th2),_ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(output, (x1,y2),(x1+tw2+10,y2+th2+10),(30,30,30),cv2.FILLED)
        cv2.putText(output, sub, (x1+5,y2+th2+5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)

    # HUD
    matched = sum(1 for d in detections if d["is_match"])
    total = len(detections)
    hud = f"HaWkEye Benchmark | Persons: {total} | Matched: {matched}"
    cv2.putText(output, hud, (10, h_img-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    return output

# ══════════════════════════════════════════════════════════
#   ROUTES
# ══════════════════════════════════════════════════════════
@app.route('/')
def index():
    return render_template('benchmark.html')

@app.route('/static/<path:fn>')
def static_files(fn):
    return send_from_directory(app.static_folder, fn)

@app.route('/api/enroll', methods=['POST'])
def enroll_target():
    name = request.form.get('name','').strip()
    file = request.files.get('file')
    if not name or not file:
        return jsonify({"success":False,"error":"Need name and file"})

    path = os.path.join(UPLOAD_DIR, secure_filename(file.filename))
    file.save(path)
    img = cv2.imread(path)
    if img is None:
        return jsonify({"success":False,"error":"Cannot read image"})

    # Extract face embeddings
    faces = face_app.get(img)
    if not faces:
        return jsonify({"success":False,"error":"No face found in target image"})

    embs = []
    for f in faces:
        embs.append(f.normed_embedding)
    # Also add flipped
    flipped = cv2.flip(img, 1)
    ff = face_app.get(flipped)
    for f in (ff or []):
        embs.append(f.normed_embedding)

    # Appearance embedding
    app_embs = []
    ae = appear_engine.extract_embedding(img)
    if ae is not None: app_embs.append(ae)
    ae2 = appear_engine.extract_embedding(flipped)
    if ae2 is not None: app_embs.append(ae2)

    state["target_name"] = name
    state["target_face_embs"] = embs
    state["target_appear_embs"] = app_embs
    state["target_img_path"] = path

    return jsonify({
        "success": True, "name": name,
        "face_count": len(faces),
        "embedding_count": len(embs),
        "appear_count": len(app_embs),
        "models": {
            "insightface": True,
            "yolo": True,
            "osnet": appear_engine.model_name,
            "opencv_dnn": opencv_net is not None,
            "resnet18": True,
        }
    })

@app.route('/api/search', methods=['POST'])
def search_crowd():
    file = request.files.get('file')
    threshold = float(request.form.get('threshold', 32)) / 100.0
    blur_k = int(request.form.get('blur', 0))
    noise_std = int(request.form.get('noise', 0))
    scale_pct = int(request.form.get('scale', 100))

    if not file:
        return jsonify({"success":False,"error":"No file"})
    if not state["target_face_embs"]:
        return jsonify({"success":False,"error":"Enroll target first"})

    path = os.path.join(UPLOAD_DIR, f"crowd_{uuid.uuid4().hex[:8]}.jpg")
    file.save(path)
    img = cv2.imread(path)
    if img is None:
        return jsonify({"success":False,"error":"Cannot read image"})

    # Apply degradation
    degraded = apply_degradation(img, blur_k, noise_std, scale_pct)

    t0 = time.time()
    detections, _ = run_pipeline_search(degraded, threshold)
    elapsed = round(time.time()-t0, 3)

    # Draw result
    result_img = draw_results_on_image(degraded, detections)
    result_path = os.path.join(RESULT_DIR, f"result_{uuid.uuid4().hex[:8]}.jpg")
    cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(result_path)

    # Cache for highlight
    state["last_crowd_img"] = degraded.copy()
    state["last_detections"] = detections
    state["last_result_path"] = result_path

    matched = [d for d in detections if d["is_match"]]
    total_persons = len(detections)

    metrics = {
        "yolo_persons": total_persons,
        "matched": len(matched),
        "best_fused": matched[0]["fused_score"] if matched else 0,
        "best_face": matched[0]["face_score"] if matched else 0,
        "best_appear": matched[0]["appear_score"] if matched else 0,
        "elapsed_ms": int(elapsed*1000),
        "degradation": {"blur":blur_k,"noise":noise_std,"scale":scale_pct},
    }

    return jsonify({
        "success": True,
        "result_image": cv2_to_b64(result_img),
        "metrics": metrics,
        "detections": detections,
    })

@app.route('/api/highlight', methods=['POST'])
def highlight_detection():
    data = request.json or {}
    idx = data.get("index", None)
    if state["last_crowd_img"] is None:
        return jsonify({"success":False})
    result = draw_results_on_image(state["last_crowd_img"], state["last_detections"], highlight_idx=idx)
    return jsonify({"success":True, "result_image": cv2_to_b64(result)})

@app.route('/api/stress_test', methods=['POST'])
def stress_test():
    """Run progressive degradation stress test on the uploaded crowd image."""
    file = request.files.get('file')
    threshold = float(request.form.get('threshold', 32)) / 100.0
    test_type = request.form.get('test_type', 'blur')  # blur, noise, resolution, combined

    if not file:
        return jsonify({"success":False,"error":"No file"})
    if not state["target_face_embs"]:
        return jsonify({"success":False,"error":"Enroll target first"})

    path = os.path.join(UPLOAD_DIR, f"stress_{uuid.uuid4().hex[:8]}.jpg")
    file.save(path)
    img = cv2.imread(path)
    if img is None:
        return jsonify({"success":False,"error":"Cannot read image"})

    results = []

    if test_type == 'blur':
        levels = [0, 2, 5, 8, 12, 16, 20, 25]
        for k in levels:
            deg = apply_degradation(img, blur_k=k)
            dets, _ = run_pipeline_search(deg, threshold)
            matched = [d for d in dets if d["is_match"]]
            best = matched[0]["fused_score"] if matched else 0
            result_drawn = draw_results_on_image(deg, dets)
            results.append({
                "level": k, "label": f"Blur σ={k}",
                "matched": len(matched), "total": len(dets),
                "best_score": best,
                "image": cv2_to_b64(result_drawn, 80),
            })

    elif test_type == 'noise':
        levels = [0, 10, 25, 40, 60, 80, 100]
        for n in levels:
            deg = apply_degradation(img, noise_std=n)
            dets, _ = run_pipeline_search(deg, threshold)
            matched = [d for d in dets if d["is_match"]]
            best = matched[0]["fused_score"] if matched else 0
            result_drawn = draw_results_on_image(deg, dets)
            results.append({
                "level": n, "label": f"Noise σ={n}",
                "matched": len(matched), "total": len(dets),
                "best_score": best,
                "image": cv2_to_b64(result_drawn, 80),
            })

    elif test_type == 'resolution':
        levels = [100, 75, 50, 35, 25, 15, 10]
        for s in levels:
            deg = apply_degradation(img, scale_pct=s)
            dets, _ = run_pipeline_search(deg, threshold)
            matched = [d for d in dets if d["is_match"]]
            best = matched[0]["fused_score"] if matched else 0
            result_drawn = draw_results_on_image(deg, dets)
            results.append({
                "level": s, "label": f"Res {s}%",
                "matched": len(matched), "total": len(dets),
                "best_score": best,
                "image": cv2_to_b64(result_drawn, 80),
            })

    elif test_type == 'combined':
        combos = [
            (0,0,100,"Clean"),(3,10,80,"Light"),(6,25,60,"Medium"),
            (10,40,40,"Heavy"),(15,60,25,"Severe"),(20,80,15,"Extreme"),
        ]
        for bk,ns,sc,lbl in combos:
            deg = apply_degradation(img, blur_k=bk, noise_std=ns, scale_pct=sc)
            dets, _ = run_pipeline_search(deg, threshold)
            matched = [d for d in dets if d["is_match"]]
            best = matched[0]["fused_score"] if matched else 0
            result_drawn = draw_results_on_image(deg, dets)
            results.append({
                "level": lbl, "label": lbl,
                "matched": len(matched), "total": len(dets),
                "best_score": best,
                "image": cv2_to_b64(result_drawn, 80),
                "params": {"blur":bk,"noise":ns,"scale":sc},
            })

    # Compute summary
    total_tests = len(results)
    passed = sum(1 for r in results if r["matched"] > 0)
    accuracy = round(passed / total_tests * 100, 1) if total_tests > 0 else 0
    scores = [r["best_score"] for r in results if r["best_score"] > 0]
    avg_score = round(sum(scores)/len(scores), 1) if scores else 0
    precision = round(np.std(scores), 2) if len(scores) > 1 else 0

    return jsonify({
        "success": True,
        "test_type": test_type,
        "results": results,
        "summary": {
            "total_tests": total_tests,
            "passed": passed,
            "accuracy_pct": accuracy,
            "avg_confidence": avg_score,
            "score_std_dev": precision,
            "breakdown_point": next((r["label"] for r in results if r["matched"]==0), "None"),
        }
    })

@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify({
        "insightface": True,
        "yolo_v8": True,
        "osnet": appear_engine.model_name,
        "opencv_dnn": opencv_net is not None,
        "resnet18": True,
        "device": _device,
    })

if __name__ == "__main__":
    print("[Benchmark] Starting at http://localhost:5001")
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False)
