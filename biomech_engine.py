"""
Biomechanical Feature Extraction Engine
========================================
Extracts a 64-dimensional biomechanical feature vector from YOLOv8-Pose
17-keypoint COCO skeleton data.

Features extracted:
  - 12 joint angles (L/R shoulders, elbows, hips, knees)
  - Stride length (ankle-to-ankle normalized)
  - Arm swing ratio (wrist displacement / shoulder width)
  - Hip-to-shoulder ratio
  - Walking cadence (steps/sec from ankle oscillation)
  - Body symmetry measures
  - Temporal motion features (velocity, acceleration patterns)

All values normalized to [0, 1] range.
"""

import numpy as np
from collections import deque

# COCO 17-keypoint indices
NOSE = 0
L_EYE = 1; R_EYE = 2
L_EAR = 3; R_EAR = 4
L_SHOULDER = 5; R_SHOULDER = 6
L_ELBOW = 7; R_ELBOW = 8
L_WRIST = 9; R_WRIST = 10
L_HIP = 11; R_HIP = 12
L_KNEE = 13; R_KNEE = 14
L_ANKLE = 15; R_ANKLE = 16


def _angle_between(p1, p2, p3):
    """Compute angle at p2 formed by p1-p2-p3 in degrees [0, 180]."""
    v1 = np.array(p1) - np.array(p2)
    v2 = np.array(p3) - np.array(p2)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 90.0  # fallback
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def _distance(p1, p2):
    """Euclidean distance between two 2D points."""
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def _midpoint(p1, p2):
    """Midpoint of two 2D points."""
    return ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)


class BiomechEngine:
    """
    Extracts biomechanical features from COCO 17-keypoint skeleton data.

    Usage:
        engine = BiomechEngine()
        for each frame:
            vec = engine.extract_features(keypoints_xy, confidence, bbox)
        # Get averaged template:
        template = engine.get_template()
    """

    VECTOR_DIM = 64
    BUFFER_SIZE = 30  # frames for temporal features

    def __init__(self):
        self.feature_buffer = deque(maxlen=self.BUFFER_SIZE)
        self.ankle_y_history = deque(maxlen=60)  # for cadence
        self.frame_count = 0
        self._templates = []  # accumulated feature vectors for averaging

    def reset(self):
        """Reset all buffers."""
        self.feature_buffer.clear()
        self.ankle_y_history.clear()
        self.frame_count = 0
        self._templates.clear()

    def extract_features(self, keypoints_xy, confidence, bbox):
        """
        Extract 64-d biomechanical feature vector from one frame.

        Args:
            keypoints_xy: np.array shape (17, 2) — x, y pixel coords
            confidence: np.array shape (17,) — per-keypoint confidence
            bbox: [x1, y1, x2, y2] bounding box

        Returns:
            np.array of shape (64,) normalized to [0, 1], or None if insufficient data.
        """
        kp = keypoints_xy
        conf = confidence

        # Require minimum keypoint visibility
        visible_count = np.sum(conf > 0.3)
        if visible_count < 8:
            return None

        x1, y1, x2, y2 = bbox
        box_w = max(x2 - x1, 1)
        box_h = max(y2 - y1, 1)

        features = []

        # === 1. Joint Angles (12 features, normalized to [0, 1] by dividing by 180) ===
        angle_triplets = [
            # Left side
            (L_HIP, L_SHOULDER, L_ELBOW, "L_shoulder"),
            (L_SHOULDER, L_ELBOW, L_WRIST, "L_elbow"),
            (L_SHOULDER, L_HIP, L_KNEE, "L_hip"),
            (L_HIP, L_KNEE, L_ANKLE, "L_knee"),
            # Right side
            (R_HIP, R_SHOULDER, R_ELBOW, "R_shoulder"),
            (R_SHOULDER, R_ELBOW, R_WRIST, "R_elbow"),
            (R_SHOULDER, R_HIP, R_KNEE, "R_hip"),
            (R_HIP, R_KNEE, R_ANKLE, "R_knee"),
            # Cross-body
            (L_SHOULDER, NOSE, R_SHOULDER, "head_tilt"),
            (L_HIP, L_SHOULDER, R_SHOULDER, "torso_lean_L"),
            (R_HIP, R_SHOULDER, L_SHOULDER, "torso_lean_R"),
            (L_ANKLE, L_HIP, R_HIP, "pelvis_tilt"),
        ]

        for p1_idx, p2_idx, p3_idx, name in angle_triplets:
            if conf[p1_idx] > 0.3 and conf[p2_idx] > 0.3 and conf[p3_idx] > 0.3:
                angle = _angle_between(kp[p1_idx], kp[p2_idx], kp[p3_idx])
                features.append(angle / 180.0)
            else:
                features.append(0.5)  # neutral fallback

        # === 2. Stride Length (1 feature) ===
        if conf[L_ANKLE] > 0.3 and conf[R_ANKLE] > 0.3:
            ankle_dist = _distance(kp[L_ANKLE], kp[R_ANKLE])
            # Normalize by hip width for scale invariance
            if conf[L_HIP] > 0.3 and conf[R_HIP] > 0.3:
                hip_w = max(_distance(kp[L_HIP], kp[R_HIP]), 1.0)
                stride_norm = min(ankle_dist / hip_w, 3.0) / 3.0
            else:
                stride_norm = min(ankle_dist / box_w, 2.0) / 2.0
            features.append(stride_norm)
        else:
            features.append(0.3)

        # === 3. Arm Swing Ratio (2 features: L and R) ===
        if conf[L_SHOULDER] > 0.3 and conf[R_SHOULDER] > 0.3:
            shoulder_w = max(_distance(kp[L_SHOULDER], kp[R_SHOULDER]), 1.0)
        else:
            shoulder_w = box_w * 0.3

        for wrist_idx, shoulder_idx in [(L_WRIST, L_SHOULDER), (R_WRIST, R_SHOULDER)]:
            if conf[wrist_idx] > 0.3 and conf[shoulder_idx] > 0.3:
                wrist_disp = _distance(kp[wrist_idx], kp[shoulder_idx])
                arm_swing = min(wrist_disp / shoulder_w, 3.0) / 3.0
                features.append(arm_swing)
            else:
                features.append(0.3)

        # === 4. Hip-to-Shoulder Ratio (1 feature) ===
        if (conf[L_SHOULDER] > 0.3 and conf[R_SHOULDER] > 0.3 and
                conf[L_HIP] > 0.3 and conf[R_HIP] > 0.3):
            hip_width = _distance(kp[L_HIP], kp[R_HIP])
            ratio = min(hip_width / shoulder_w, 2.0) / 2.0
            features.append(ratio)
        else:
            features.append(0.45)

        # === 5. Body Proportions (6 features) ===
        # Torso length / total height
        if conf[NOSE] > 0.3 and conf[L_HIP] > 0.3 and conf[R_HIP] > 0.3:
            hip_mid = _midpoint(kp[L_HIP], kp[R_HIP])
            torso_len = _distance(kp[NOSE], hip_mid)
            features.append(min(torso_len / box_h, 1.0))
        else:
            features.append(0.4)

        # Leg length / total height
        for hip_idx, ankle_idx in [(L_HIP, L_ANKLE), (R_HIP, R_ANKLE)]:
            if conf[hip_idx] > 0.3 and conf[ankle_idx] > 0.3:
                leg_len = _distance(kp[hip_idx], kp[ankle_idx])
                features.append(min(leg_len / box_h, 1.0))
            else:
                features.append(0.45)

        # Arm length / total height
        for shoulder_idx, wrist_idx in [(L_SHOULDER, L_WRIST), (R_SHOULDER, R_WRIST)]:
            if conf[shoulder_idx] > 0.3 and conf[wrist_idx] > 0.3:
                arm_len = _distance(kp[shoulder_idx], kp[wrist_idx])
                features.append(min(arm_len / box_h, 1.0))
            else:
                features.append(0.3)

        # Head size relative to body
        if conf[NOSE] > 0.3 and conf[L_EAR] > 0.3 and conf[R_EAR] > 0.3:
            head_w = _distance(kp[L_EAR], kp[R_EAR])
            features.append(min(head_w / box_w, 1.0))
        else:
            features.append(0.15)

        # === 6. Body Symmetry (4 features) ===
        symmetry_pairs = [
            (L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW),
            (L_HIP, R_HIP, L_KNEE, R_KNEE),
            (L_ELBOW, R_ELBOW, L_WRIST, R_WRIST),
            (L_KNEE, R_KNEE, L_ANKLE, R_ANKLE),
        ]
        for l1, r1, l2, r2 in symmetry_pairs:
            if conf[l1] > 0.3 and conf[r1] > 0.3 and conf[l2] > 0.3 and conf[r2] > 0.3:
                d_left = _distance(kp[l1], kp[l2])
                d_right = _distance(kp[r1], kp[r2])
                max_d = max(d_left, d_right, 1.0)
                sym = 1.0 - abs(d_left - d_right) / max_d
                features.append(sym)
            else:
                features.append(0.8)

        # === 7. Posture Features (4 features) ===
        # Spine verticality (deviation from vertical)
        if conf[NOSE] > 0.3 and conf[L_HIP] > 0.3 and conf[R_HIP] > 0.3:
            hip_mid = _midpoint(kp[L_HIP], kp[R_HIP])
            dx = abs(kp[NOSE][0] - hip_mid[0])
            dy = max(abs(kp[NOSE][1] - hip_mid[1]), 1.0)
            lean = min(dx / dy, 1.0)
            features.append(1.0 - lean)  # 1.0 = perfectly vertical
        else:
            features.append(0.9)

        # Shoulder levelness
        if conf[L_SHOULDER] > 0.3 and conf[R_SHOULDER] > 0.3:
            sh_dy = abs(kp[L_SHOULDER][1] - kp[R_SHOULDER][1])
            sh_level = 1.0 - min(sh_dy / box_h, 0.5) * 2.0
            features.append(max(0, sh_level))
        else:
            features.append(0.9)

        # Hip levelness
        if conf[L_HIP] > 0.3 and conf[R_HIP] > 0.3:
            hip_dy = abs(kp[L_HIP][1] - kp[R_HIP][1])
            hip_level = 1.0 - min(hip_dy / box_h, 0.5) * 2.0
            features.append(max(0, hip_level))
        else:
            features.append(0.9)

        # Center of mass offset (x-direction lean)
        visible_kp = [(kp[i][0], kp[i][1]) for i in range(17) if conf[i] > 0.3]
        if len(visible_kp) >= 5:
            com_x = np.mean([p[0] for p in visible_kp])
            box_cx = (x1 + x2) / 2.0
            com_offset = min(abs(com_x - box_cx) / (box_w / 2.0), 1.0)
            features.append(1.0 - com_offset)
        else:
            features.append(0.8)

        # === 8. Walking Cadence (1 feature, from ankle history) ===
        if conf[L_ANKLE] > 0.3 and conf[R_ANKLE] > 0.3:
            avg_ankle_y = (kp[L_ANKLE][1] + kp[R_ANKLE][1]) / 2.0
            self.ankle_y_history.append(avg_ankle_y)

        cadence = 0.5  # default
        if len(self.ankle_y_history) >= 20:
            signal = np.array(self.ankle_y_history)
            signal = signal - np.mean(signal)
            # Count zero crossings as rough frequency measure
            crossings = np.sum(np.diff(np.sign(signal)) != 0)
            # Normalize: typical walking = 1.5-2.5 Hz → 30-50 crossings in 60 frames
            cadence = min(crossings / 50.0, 1.0)
        features.append(cadence)

        # === 9. Temporal Motion Features (pad to 64-d) ===
        # Velocity of key joints (if we have history)
        remaining = self.VECTOR_DIM - len(features)

        if len(self.feature_buffer) >= 2 and remaining > 0:
            prev_vec = self.feature_buffer[-1]
            # Compute velocity as absolute difference of static features
            n_features = min(remaining, len(features))
            velocity = np.abs(np.array(features[:n_features]) -
                              np.array(prev_vec[:n_features]))
            features.extend(velocity.tolist())
        
        # Pad remaining with zeros
        while len(features) < self.VECTOR_DIM:
            features.append(0.0)

        # Truncate if somehow over
        features = features[:self.VECTOR_DIM]

        vec = np.array(features, dtype=np.float32)

        # Store in buffer
        self.feature_buffer.append(vec.copy())
        self.frame_count += 1

        return vec

    def get_template(self):
        """Average all buffered feature vectors into a stable template."""
        if len(self.feature_buffer) == 0:
            return None
        stacked = np.stack(list(self.feature_buffer), axis=0)
        template = np.mean(stacked, axis=0).astype(np.float32)
        return template

    def accumulate_template(self, vec):
        """Add a feature vector to the running template accumulator."""
        if vec is not None:
            self._templates.append(vec.copy())

    def get_averaged_template(self):
        """Return the averaged template from all accumulated vectors."""
        if len(self._templates) == 0:
            return None
        stacked = np.stack(self._templates, axis=0)
        return np.mean(stacked, axis=0).astype(np.float32)

    @staticmethod
    def average_embeddings(vectors):
        """Average a list of biomech vectors into a single template."""
        if not vectors:
            return None
        stacked = np.stack(vectors, axis=0)
        return np.mean(stacked, axis=0).astype(np.float32)

    @staticmethod
    def compute_similarity(vec1, vec2):
        """Cosine similarity between two biomech vectors."""
        if vec1 is None or vec2 is None:
            return 0.0
        n1 = np.linalg.norm(vec1)
        n2 = np.linalg.norm(vec2)
        if n1 < 1e-8 or n2 < 1e-8:
            return 0.0
        return float(np.dot(vec1, vec2) / (n1 * n2))

    @staticmethod
    def avg_keypoint_confidence(confidence):
        """Average confidence across all 17 keypoints."""
        return float(np.mean(confidence))
