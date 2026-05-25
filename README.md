<p align="center">
  <h1 align="center">🦅 HaWkEye</h1>
  <p align="center">
    <strong>Real-Time Multi-Modal Person Re-Identification & Surveillance System</strong>
  </p>
  <p align="center">
    Face Recognition · Gait Analysis · Appearance Matching · Object Detection · Drone Mode
  </p>
</p>

---

## 🔍 Overview

**HaWkEye** is an advanced real-time person re-identification system that fuses multiple biometric modalities — **face recognition**, **gait analysis**, **biomechanical profiling**, **appearance matching**, and **height estimation** — to identify and track individuals across camera feeds, including challenging drone/aerial footage.

Built with a Flask web interface, it supports live webcam feeds, RTSP drone streams, and image-based benchmarking.

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Multi-Modal Fusion** | Combines face, gait, appearance, biomechanics, and height for robust identification |
| **Real-Time Web UI** | Flask-based dashboard with live MJPEG streaming |
| **Drone Mode** | RTSP support, motion-adaptive inference, frame deblurring, DeepSORT tracking |
| **Profile System** | Enroll targets via video — extracts gait signatures, appearance, and face embeddings |
| **Temporal Verification** | Multi-frame evidence accumulation before confirming target identity |
| **Object Detection** | YOLOv8 object detection with custom object enrollment via ResNet18 embeddings |
| **Live Training** | Smart webcam-based enrollment with auto-capture, multi-person selection, countdown |
| **Benchmark Suite** | Stress-test accuracy under blur, noise, and resolution degradation |
| **FAISS Vector DB** | Fast similarity search for large profile databases |

## 🏗️ Architecture

```
HaWkEye
├── web_app.py              # Main Flask application (routes, streaming, detection loop)
├── profile_engine.py       # Profile management, temporal verification, multi-modal fusion
├── appearance_engine.py    # OSNet/torchreid appearance embedding extraction
├── biomech_engine.py       # Biomechanical feature extraction (joint angles, stride, etc.)
├── height_estimator.py     # Camera-calibrated height estimation
├── vector_db.py            # FAISS-based vector database for profile matching
├── object_identifier.py    # Custom object identification pipeline
├── setup_motion_models.py  # Motion model setup utilities
│
├── gait_models/            # Gait analysis engine (GEI, DeepGaitV2, GaitFormer, GaitGL)
│   ├── gait_engine.py
│   └── setup_gait.py
│
├── AdaFace/                # AdaFace face recognition model (submodule)
├── opencv_dnn/             # OpenCV DNN face detector (SSD)
│
├── templates/
│   └── index.html          # Main web dashboard
├── static/
│   ├── style.css
│   └── script.js
│
├── hawkeye_benchmark/      # Benchmark testing dashboard
│   ├── app.py
│   ├── templates/
│   └── static/
│
├── saved_people/           # Enrolled face images (git-ignored)
├── saved_profiles/         # Profile embeddings & gait data (git-ignored)
├── saved_objects/           # Enrolled object images (git-ignored)
└── *.pt / *.ckpt           # Model weights (git-ignored)
```

## 🧠 Models Used

| Model | Purpose | Source |
|-------|---------|--------|
| **InsightFace** | Face detection & embedding extraction | [insightface](https://github.com/deepinsight/insightface) |
| **AdaFace (IR-50)** | High-quality face embeddings | [AdaFace](https://github.com/mk-minchul/AdaFace) |
| **YOLOv8n / YOLOv8s** | Person & object detection | [Ultralytics](https://github.com/ultralytics/ultralytics) |
| **YOLOv8n-pose** | Pose estimation for gait/biomech | [Ultralytics](https://github.com/ultralytics/ultralytics) |
| **OSNet (torchreid)** | Appearance re-identification | [torchreid](https://github.com/KaiyangZhou/deep-person-reid) |
| **ResNet18** | Object embedding extraction | [PyTorch](https://pytorch.org/) |
| **OpenCV DNN SSD** | Fast face detection (drone mode) | [OpenCV](https://opencv.org/) |
| **DeepSORT** | Multi-object tracking | [deep-sort-realtime](https://github.com/levan92/deep_sort_realtime) |
| **FAISS** | Vector similarity search | [FAISS](https://github.com/facebookresearch/faiss) |

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA (recommended for real-time performance)
- Webcam or RTSP camera source

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/HaWkEye.git
cd HaWkEye

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Download Model Weights

Download the following model weights and place them in the project root:

| File | Size | Download |
|------|------|----------|
| `yolov8n.pt` | ~6 MB | Auto-downloaded by Ultralytics on first run |
| `yolov8s.pt` | ~22 MB | Auto-downloaded by Ultralytics on first run |
| `yolov8n-pose.pt` | ~7 MB | Auto-downloaded by Ultralytics on first run |
| `adaface_ir50_webface4m.ckpt` | ~570 MB | [AdaFace Releases](https://github.com/mk-minchul/AdaFace) |
| `opencv_dnn/` | ~10 MB | Auto-downloaded on first run |

### Run

```bash
# Start the main web application
python web_app.py

# Access the dashboard
# Open http://localhost:5000 in your browser
```

```bash
# (Optional) Start the benchmark dashboard
python hawkeye_benchmark/app.py

# Access at http://localhost:5001
```

## 📖 Usage

### 1. Enroll People
- Navigate to the web dashboard
- Use **Upload** to add face images, or use **Live Training** for webcam-based enrollment
- The system auto-captures 6 photos with smart face locking

### 2. Start Detection
- Click **Start Camera** to begin real-time face + object recognition
- Toggle **Drone Mode** for aerial/RTSP feeds

### 3. Profile Search
- Upload a reference video to create a multi-modal profile (gait + appearance + face)
- Search for the target across live feeds using temporal verification

### 4. Benchmark
- Use the benchmark dashboard to stress-test accuracy
- Test against blur, noise, and resolution degradation

## ⚙️ Configuration

Key thresholds in `web_app.py`:

```python
SIMILARITY_THRESHOLD      = 0.32   # Face recognition threshold
HIGH_CONFIDENCE_THRESHOLD = 0.45   # High-confidence display threshold
OBJECT_MATCH_THRESHOLD    = 0.80   # Custom object matching threshold
DRONE_SIMILARITY_THRESHOLD = 0.26  # More permissive for drone mode
```

## 📁 Data Storage

| Directory | Purpose | Git-Tracked |
|-----------|---------|-------------|
| `saved_people/` | Enrolled face images | ❌ |
| `saved_profiles/` | Profile embeddings & gait data | ❌ |
| `saved_objects/` | Enrolled object images | ❌ |
| `people.json` | Face enrollment database | ❌ |
| `profiles.json` | Profile database | ❌ |
| `objects_db.json` | Object enrollment database | ❌ |

> **Note:** All personal data directories are git-ignored. The system creates them automatically on first run.

## 🛡️ Privacy

This project is designed for **research and educational purposes**. No personal data, face images, or biometric information is included in this repository. All data directories are git-ignored by default.

## 📄 License

This project is for educational and research use. See individual model licenses for their respective terms.

## 🙏 Acknowledgements

- [InsightFace](https://github.com/deepinsight/insightface) — Face analysis
- [AdaFace](https://github.com/mk-minchul/AdaFace) — Face recognition
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — Object detection
- [torchreid](https://github.com/KaiyangZhou/deep-person-reid) — Person re-identification
- [FAISS](https://github.com/facebookresearch/faiss) — Vector search
- [DeepSORT](https://github.com/levan92/deep_sort_realtime) — Multi-object tracking
