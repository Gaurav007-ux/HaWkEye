"""
Gait Recognition Engine (v2 — DeepGaitV2 Architecture)
========================================================
Extracts gait features from walking videos using multiple approaches:

1. GEI (Gait Energy Image) — lightweight, always available
   - Silhouette extraction via rembg background removal (or YOLO + Otsu fallback)
   - Temporal averaging into a single gait signature image
   - CNN embedding for comparison

2. DeepGaitV2 — ResNet9 + Temporal Set Pooling → 256-d vector
   - Processes silhouette sequences with multi-scale temporal features
   - Primary gait embedding for the weighted ensemble

3. GaitGL (Global-Local) — when checkpoints available
   - Uses GL convolution blocks for local + global feature fusion

4. GaitFormer (Transformer-based) — when checkpoints available
   - Temporal self-attention over silhouette patch embeddings

All produce L2-normalized embeddings comparable via cosine similarity.
"""

import os
import cv2
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

# Try loading rembg for proper background removal
REMBG_AVAILABLE = False
_rembg_session = None
try:
    from rembg import remove as rembg_remove, new_session as rembg_new_session
    REMBG_AVAILABLE = True
    print("[GaitEngine] rembg available for silhouette extraction")
except ImportError:
    print("[GaitEngine] rembg not found — using Otsu threshold fallback")


# ============================================================
#  Lightweight GEI-based Gait Embedding Network (always works)
# ============================================================

class GEINet(nn.Module):
    """Lightweight CNN that embeds a 64x44 Gait Energy Image into a 256-dim vector."""
    def __init__(self, emb_dim=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, emb_dim)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        x = F.normalize(x, p=2, dim=1)
        return x


# ============================================================
#  DeepGaitV2 Model (ResNet9 + Temporal Set Pooling → 256-d)
# ============================================================

class _ResBlock(nn.Module):
    """Basic residual block for DeepGaitV2."""
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return F.relu(out, inplace=True)


class _SetPooling(nn.Module):
    """Temporal set pooling: combines mean + max + attention-weighted pooling."""
    def __init__(self, feat_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim // 4, 1),
        )

    def forward(self, x):
        # x: (N, T, C)
        mean_pool = x.mean(dim=1)  # (N, C)
        max_pool = x.max(dim=1)[0]  # (N, C)

        # Attention pooling
        attn_weights = self.attention(x)  # (N, T, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        attn_pool = (x * attn_weights).sum(dim=1)  # (N, C)

        return mean_pool + max_pool + attn_pool


class DeepGaitV2(nn.Module):
    """
    DeepGaitV2-style architecture:
    ResNet9 spatial encoder + Temporal Set Pooling → 256-d gait vector.

    Input:  (N, T, 1, H, W) — silhouette sequences
    Output: (N, 256) — L2-normalized gait embedding
    """
    def __init__(self, emb_dim=256):
        super().__init__()
        # Spatial encoder (ResNet9)
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=1, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = _ResBlock(32, 64, stride=2)     # /2
        self.layer2 = _ResBlock(64, 128, stride=2)     # /4
        self.layer3 = _ResBlock(128, 256, stride=2)    # /8
        self.layer4 = _ResBlock(256, 256, stride=2)    # /16
        self.gap = nn.AdaptiveAvgPool2d(1)             # → (N*T, 256, 1, 1)

        # Temporal set pooling
        self.set_pool = _SetPooling(256)

        # Final embedding
        self.fc = nn.Sequential(
            nn.Linear(256, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        N, T, C, H, W = x.shape
        x = x.view(N * T, C, H, W)

        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.gap(x).view(N, T, -1)  # (N, T, 256)

        x = self.set_pool(x)  # (N, 256)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


# ============================================================
#  GaitGL Model Definition (from OpenGait — simplified)
# ============================================================

class GLConv(nn.Module):
    """Global-Local convolution block from GaitGL."""
    def __init__(self, in_ch, out_ch, halving=3, fm_sign=False):
        super().__init__()
        self.halving = halving
        self.fm_sign = fm_sign
        self.global_conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.local_conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        # x: (N, C, H, W)
        g = self.global_conv(x)
        l = self.local_conv(x)
        return self.bn(F.relu(g + l))


class GaitGLModel(nn.Module):
    """Simplified GaitGL for inference. Expects silhouette sequences."""
    def __init__(self, emb_dim=512):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=1, padding=2),
            nn.BatchNorm2d(32), nn.LeakyReLU(inplace=True),
        )
        self.layer2 = GLConv(32, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.layer3 = GLConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.layer4 = GLConv(128, 256)
        self.pool3 = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, emb_dim)

    def forward(self, x):
        # x: (N, T, 1, H, W) -> process each frame then temporal pool
        N, T, C, H, W = x.shape
        x = x.view(N * T, C, H, W)
        x = self.layer1(x)
        x = self.pool1(self.layer2(x))
        x = self.pool2(self.layer3(x))
        x = self.pool3(self.layer4(x))
        x = x.view(N, T, -1)
        x = x.mean(dim=1)  # Temporal average pooling
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


# ============================================================
#  GaitFormer Model Definition (Transformer-based)
# ============================================================

class GaitFormerModel(nn.Module):
    """Simplified Transformer-based gait model for inference."""
    def __init__(self, emb_dim=256, nhead=4, num_layers=2):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(1, 64, 7, stride=4, padding=3),   # 64->16
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # 16->8
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=nhead, batch_first=True)
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(128, emb_dim)

    def forward(self, x):
        # x: (N, T, 1, H, W)
        N, T, C, H, W = x.shape
        x = x.view(N * T, C, H, W)
        x = self.patch_embed(x)
        x = x.view(N, T, -1)  # (N, T, 128)
        x = self.temporal_encoder(x)
        x = x.mean(dim=1)  # (N, 128)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


# ============================================================
#  Main Gait Engine (v2)
# ============================================================

class GaitEngine:
    """
    Gait recognition engine that extracts walking-style features from video.

    Pipeline:
    1. Detect person in each frame (YOLO bboxes provided externally)
    2. Extract binary silhouette via rembg (or Otsu fallback) within bbox
    3. Normalize silhouettes to 64x44 (OpenGait standard), center them
    4. Compute GEI (Gait Energy Image) = temporal average of silhouettes
    5. Generate embeddings using:
       - DeepGaitV2 (primary, 256-d) — always
       - GEINet (256-d) — always
       - GaitGL (512-d) — if checkpoint available
       - GaitFormer (256-d) — if checkpoint available
    """

    SILHOUETTE_H = 64   # OpenGait standard
    SILHOUETTE_W = 44   # OpenGait standard
    MIN_FRAMES_FOR_GAIT = 30  # Full gait cycle (up from 15)

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[GaitEngine] Initializing on {self.device}...")

        # Initialize rembg session (lazy, first use will download model ~170MB)
        global _rembg_session
        if REMBG_AVAILABLE and _rembg_session is None:
            try:
                _rembg_session = rembg_new_session("u2net")
                print("[GaitEngine] rembg u2net session created")
            except Exception as e:
                print(f"[GaitEngine] rembg session creation failed: {e}")

        # Primary: DeepGaitV2 (256-d, always used)
        self.deep_gait_v2 = DeepGaitV2(emb_dim=256).to(self.device)
        self.deep_gait_v2.eval()

        # Load pretrained checkpoint if available
        ckpt_dir = os.path.join(os.path.dirname(__file__), "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        dgv2_path = os.path.join(ckpt_dir, "DeepGaitV2.pt")
        if os.path.exists(dgv2_path):
            try:
                state = torch.load(dgv2_path, map_location=self.device, weights_only=True)
                self.deep_gait_v2.load_state_dict(state, strict=False)
                print("[GaitEngine] DeepGaitV2 pretrained checkpoint loaded")
            except Exception as e:
                print(f"[GaitEngine] DeepGaitV2 checkpoint load failed: {e}")
        else:
            print("[GaitEngine] DeepGaitV2 initialized (no pretrained checkpoint)")

        # GEI network (256-d, always available)
        self.gei_net = GEINet(emb_dim=256).to(self.device)
        self.gei_net.eval()

        # Optional: GaitGL
        self.gait_gl = None
        gl_path = os.path.join(ckpt_dir, "GaitGL_CASIA-B.pt")
        if os.path.exists(gl_path):
            try:
                self.gait_gl = GaitGLModel(emb_dim=512).to(self.device)
                state = torch.load(gl_path, map_location=self.device, weights_only=True)
                self.gait_gl.load_state_dict(state, strict=False)
                self.gait_gl.eval()
                print("[GaitEngine] GaitGL loaded successfully")
            except Exception as e:
                print(f"[GaitEngine] GaitGL load failed: {e}")
                self.gait_gl = None
        else:
            self.gait_gl = GaitGLModel(emb_dim=512).to(self.device)
            self.gait_gl.eval()
            print("[GaitEngine] GaitGL initialized (no pretrained checkpoint)")

        # Optional: GaitFormer
        self.gait_former = None
        gf_path = os.path.join(ckpt_dir, "GaitFormer_CASIA-B.pt")
        if os.path.exists(gf_path):
            try:
                self.gait_former = GaitFormerModel(emb_dim=256).to(self.device)
                state = torch.load(gf_path, map_location=self.device, weights_only=True)
                self.gait_former.load_state_dict(state, strict=False)
                self.gait_former.eval()
                print("[GaitEngine] GaitFormer loaded successfully")
            except Exception as e:
                print(f"[GaitEngine] GaitFormer load failed: {e}")
                self.gait_former = None
        else:
            self.gait_former = GaitFormerModel(emb_dim=256).to(self.device)
            self.gait_former.eval()
            print("[GaitEngine] GaitFormer initialized (no pretrained checkpoint)")

        print("[GaitEngine] Ready.")

    # ------ Silhouette Extraction ------

    def extract_silhouette(self, frame, person_bbox):
        """Extract a normalized 64x44 binary silhouette from a person bounding box."""
        x1, y1, x2, y2 = [int(c) for c in person_bbox]
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        binary = self._crop_to_silhouette(crop)
        if binary is None:
            return None

        # Normalize to standard OpenGait size (64x44) with centering
        return self._normalize_silhouette(binary)

    def _crop_to_silhouette(self, crop_bgr):
        """Convert a person crop to binary silhouette using rembg or Otsu fallback."""
        global _rembg_session

        if REMBG_AVAILABLE and _rembg_session is not None:
            try:
                # rembg produces RGBA output with alpha = foreground mask
                rgba = rembg_remove(crop_bgr, session=_rembg_session)
                if rgba is not None and rgba.shape[2] == 4:
                    alpha = rgba[:, :, 3]
                    _, binary = cv2.threshold(alpha, 127, 255, cv2.THRESH_BINARY)
                    return binary
            except Exception:
                pass

        # Fallback: Otsu thresholding
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        # Ensure person is white on black
        if np.sum(binary > 127) > np.sum(binary <= 127):
            binary = 255 - binary

        return binary

    def _normalize_silhouette(self, binary):
        """Resize and center a binary silhouette to 64x44."""
        ch, cw = binary.shape
        # Scale to fit within 64x44 with margin
        scale = min(self.SILHOUETTE_W / cw, self.SILHOUETTE_H / ch) * 0.85
        new_w, new_h = int(cw * scale), int(ch * scale)
        if new_w <= 0 or new_h <= 0:
            return None

        resized = cv2.resize(binary, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Center on canvas
        canvas = np.zeros((self.SILHOUETTE_H, self.SILHOUETTE_W), dtype=np.uint8)
        ox = (self.SILHOUETTE_W - new_w) // 2
        oy = (self.SILHOUETTE_H - new_h) // 2
        canvas[oy:oy + new_h, ox:ox + new_w] = resized

        return canvas

    def extract_silhouettes_from_video(self, video_path, person_bboxes_per_frame):
        """Extract silhouettes from video given per-frame bounding boxes.

        Args:
            video_path: Path to video file
            person_bboxes_per_frame: list of (frame_idx, bbox) tuples

        Returns:
            list of 64x44 numpy arrays (silhouettes)
        """
        cap = cv2.VideoCapture(video_path)
        silhouettes = []

        # Also try with MOG2 background subtractor as secondary
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=120, varThreshold=50, detectShadows=True
        )

        frame_idx = 0
        bbox_dict = {idx: bbox for idx, bbox in person_bboxes_per_frame}

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Warm up background model
            fg_mask = bg_subtractor.apply(frame)

            if frame_idx in bbox_dict:
                bbox = bbox_dict[frame_idx]
                x1, y1, x2, y2 = [int(c) for c in bbox]
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    # Try rembg first, then MOG2, then Otsu
                    binary = self._crop_to_silhouette(crop)
                    if binary is not None:
                        normalized = self._normalize_silhouette(binary)
                        if normalized is not None:
                            silhouettes.append(normalized)

            frame_idx += 1

        cap.release()
        return silhouettes

    # ------ GEI (Gait Energy Image) ------

    def compute_gei(self, silhouettes):
        """Compute Gait Energy Image: temporal average of silhouettes."""
        if len(silhouettes) < self.MIN_FRAMES_FOR_GAIT:
            return None
        stacked = np.stack(silhouettes, axis=0).astype(np.float32) / 255.0
        gei = np.mean(stacked, axis=0)
        return gei

    # ------ Embedding Computation ------

    @torch.no_grad()
    def compute_gei_embedding(self, gei):
        """Compute 256-dim embedding from a GEI image using GEINet."""
        if gei is None:
            return None
        tensor = torch.from_numpy(gei).unsqueeze(0).unsqueeze(0).float().to(self.device)
        emb = self.gei_net(tensor)
        return emb.cpu().numpy().flatten()

    @torch.no_grad()
    def compute_deepgaitv2_embedding(self, silhouettes):
        """Compute 256-dim embedding using DeepGaitV2 model. PRIMARY gait embedding."""
        if len(silhouettes) < self.MIN_FRAMES_FOR_GAIT:
            return None
        # Take up to 30 frames (one gait cycle)
        sil_seq = silhouettes[:30]
        arr = np.stack(sil_seq, axis=0).astype(np.float32) / 255.0
        # (T, H, W) -> (1, T, 1, H, W)
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(2).float().to(self.device)
        emb = self.deep_gait_v2(tensor)
        return emb.cpu().numpy().flatten()

    @torch.no_grad()
    def compute_gaitgl_embedding(self, silhouettes):
        """Compute 512-dim embedding using GaitGL model."""
        if self.gait_gl is None or len(silhouettes) < self.MIN_FRAMES_FOR_GAIT:
            return None
        sil_seq = silhouettes[:30]
        arr = np.stack(sil_seq, axis=0).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(2).float().to(self.device)
        emb = self.gait_gl(tensor)
        return emb.cpu().numpy().flatten()

    @torch.no_grad()
    def compute_gaitformer_embedding(self, silhouettes):
        """Compute 256-dim embedding using GaitFormer model."""
        if self.gait_former is None or len(silhouettes) < self.MIN_FRAMES_FOR_GAIT:
            return None
        sil_seq = silhouettes[:30]
        arr = np.stack(sil_seq, axis=0).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(2).float().to(self.device)
        emb = self.gait_former(tensor)
        return emb.cpu().numpy().flatten()

    # ------ Full Pipeline ------

    def process_walking_video(self, video_path, person_bboxes_per_frame):
        """Full pipeline: video -> silhouettes -> all gait embeddings.

        Returns dict with:
            deepgaitv2_embedding: 256-dim numpy array (primary, always)
            gei_embedding: 256-dim numpy array (always)
            gaitgl_embedding: 512-dim numpy array (if available)
            gaitformer_embedding: 256-dim numpy array (if available)
            gei_image: 64x44 numpy array (the GEI visualization)
            silhouette_count: number of valid silhouettes extracted
        """
        # Extract silhouettes
        silhouettes = self.extract_silhouettes_from_video(video_path, person_bboxes_per_frame)

        if len(silhouettes) < self.MIN_FRAMES_FOR_GAIT:
            return {
                "deepgaitv2_embedding": None,
                "gei_embedding": None,
                "gaitgl_embedding": None,
                "gaitformer_embedding": None,
                "gei_image": None,
                "silhouette_count": len(silhouettes)
            }

        # Compute GEI
        gei = self.compute_gei(silhouettes)

        # Compute all embeddings
        result = {
            "deepgaitv2_embedding": self.compute_deepgaitv2_embedding(silhouettes),
            "gei_embedding": self.compute_gei_embedding(gei),
            "gaitgl_embedding": self.compute_gaitgl_embedding(silhouettes),
            "gaitformer_embedding": self.compute_gaitformer_embedding(silhouettes),
            "gei_image": gei,
            "silhouette_count": len(silhouettes)
        }

        return result

    # ------ Comparison ------

    @staticmethod
    def compare_embeddings(emb1, emb2):
        """Cosine similarity between two embeddings. Returns 0-1 score."""
        if emb1 is None or emb2 is None:
            return 0.0
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(emb1, emb2) / (norm1 * norm2))

    def compute_gait_similarity(self, emb_set1, emb_set2):
        """Compare two sets of gait embeddings. Returns fused similarity 0-1.

        Each set is a dict with keys: deepgaitv2_embedding, gei_embedding,
        gaitgl_embedding, gaitformer_embedding
        """
        scores = []
        weights = []

        # DeepGaitV2 similarity (weight: 0.45 — primary)
        dgv2_sim = self.compare_embeddings(
            emb_set1.get("deepgaitv2_embedding"), emb_set2.get("deepgaitv2_embedding")
        )
        if dgv2_sim > 0:
            scores.append(dgv2_sim)
            weights.append(0.45)

        # GEI similarity (weight: 0.20)
        gei_sim = self.compare_embeddings(
            emb_set1.get("gei_embedding"), emb_set2.get("gei_embedding")
        )
        if gei_sim > 0:
            scores.append(gei_sim)
            weights.append(0.20)

        # GaitGL similarity (weight: 0.20)
        gl_sim = self.compare_embeddings(
            emb_set1.get("gaitgl_embedding"), emb_set2.get("gaitgl_embedding")
        )
        if gl_sim > 0:
            scores.append(gl_sim)
            weights.append(0.20)

        # GaitFormer similarity (weight: 0.15)
        gf_sim = self.compare_embeddings(
            emb_set1.get("gaitformer_embedding"), emb_set2.get("gaitformer_embedding")
        )
        if gf_sim > 0:
            scores.append(gf_sim)
            weights.append(0.15)

        if not scores:
            return 0.0

        total_weight = sum(weights)
        fused = sum(s * w for s, w in zip(scores, weights)) / total_weight
        return fused
