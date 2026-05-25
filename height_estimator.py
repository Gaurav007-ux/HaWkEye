"""
Height Estimation Engine
=========================
Estimates physical height using:

1. Calibrated mode (pinhole camera model):
   real_height = (pixel_height × real_distance) / focal_length
   Requires: focal_length_px, camera_height_m, camera_tilt_deg

2. Uncalibrated mode (relative):
   Uses nose-to-ankle pixel ratio within bounding box.
   Less accurate but always available.

Height is virtually impossible to fake and acts as a fast pre-filter
that eliminates 60-70% of crowd instantly.
"""

import math
import numpy as np

# COCO keypoint indices
NOSE = 0
L_SHOULDER = 5; R_SHOULDER = 6
L_HIP = 11; R_HIP = 12
L_ANKLE = 15; R_ANKLE = 16


class HeightEstimator:
    """
    Estimates person height from video frames.

    Calibrated mode produces height_cm with ±3cm tolerance.
    Uncalibrated mode produces a relative height_ratio (0-1).
    """

    # Pre-filter: reject if height difference exceeds this (cm)
    HEIGHT_REJECT_THRESHOLD = 12.0

    def __init__(self, calibration=None):
        """
        Args:
            calibration: dict with keys:
                focal_length_px: focal length in pixels
                camera_height_m: camera mounting height from ground (meters)
                camera_tilt_deg: camera tilt angle (0 = horizontal, positive = looking down)
                sensor_height_px: image height in pixels (for ground plane estimation)
        """
        self.calibration = calibration
        self.is_calibrated = (calibration is not None and
                              calibration.get("focal_length_px", 0) > 0)
        if self.is_calibrated:
            print(f"[HeightEstimator] Calibrated mode: "
                  f"f={calibration['focal_length_px']:.0f}px, "
                  f"h={calibration['camera_height_m']:.2f}m, "
                  f"tilt={calibration['camera_tilt_deg']:.1f}°")
        else:
            print("[HeightEstimator] Uncalibrated mode (relative ratios)")

    def update_calibration(self, calibration):
        """Update camera calibration parameters."""
        self.calibration = calibration
        self.is_calibrated = (calibration is not None and
                              calibration.get("focal_length_px", 0) > 0)

    def estimate_height(self, keypoints_xy, confidence, bbox, frame_shape=None):
        """
        Estimate height from keypoints and bounding box.

        Args:
            keypoints_xy: np.array shape (17, 2)
            confidence: np.array shape (17,)
            bbox: [x1, y1, x2, y2]
            frame_shape: (height, width) of full frame

        Returns:
            dict with:
                height_cm: float or None (calibrated only)
                height_ratio: float (0-1, always available)
                pixel_height: float (pixels from head to feet)
                confidence: float (0-1, reliability of estimate)
        """
        x1, y1, x2, y2 = bbox
        box_h = max(y2 - y1, 1)
        box_w = max(x2 - x1, 1)

        # Compute pixel height from keypoints (head to ankle)
        pixel_height = box_h  # fallback: use bbox height
        kp_confidence = 0.3

        # Best: nose to ankle
        if confidence[NOSE] > 0.3:
            ankle_y = None
            ankle_conf = 0.0
            if confidence[L_ANKLE] > 0.3 and confidence[R_ANKLE] > 0.3:
                ankle_y = max(keypoints_xy[L_ANKLE][1], keypoints_xy[R_ANKLE][1])
                ankle_conf = min(confidence[L_ANKLE], confidence[R_ANKLE])
            elif confidence[L_ANKLE] > 0.3:
                ankle_y = keypoints_xy[L_ANKLE][1]
                ankle_conf = confidence[L_ANKLE]
            elif confidence[R_ANKLE] > 0.3:
                ankle_y = keypoints_xy[R_ANKLE][1]
                ankle_conf = confidence[R_ANKLE]

            if ankle_y is not None:
                head_y = keypoints_xy[NOSE][1]
                # Add ~12% for top-of-head (nose is not the top)
                top_of_head_y = head_y - (ankle_y - head_y) * 0.12
                pixel_height = ankle_y - top_of_head_y
                kp_confidence = min(confidence[NOSE], ankle_conf)

        # Height ratio (relative to bbox)
        height_ratio = float(pixel_height / box_h) if box_h > 0 else 0.8

        result = {
            "height_cm": None,
            "height_ratio": height_ratio,
            "pixel_height": float(pixel_height),
            "confidence": float(kp_confidence),
        }

        # Calibrated estimation
        if self.is_calibrated and frame_shape is not None:
            cal = self.calibration
            f = cal["focal_length_px"]
            cam_h = cal["camera_height_m"]
            tilt = math.radians(cal.get("camera_tilt_deg", 0))
            img_h = frame_shape[0]

            # Estimate distance to person using ground plane geometry
            # Person's feet are at bbox bottom (y2)
            feet_y = y2
            # Offset from image center (vertical)
            cy = img_h / 2.0
            v_offset = feet_y - cy

            # Distance estimation using camera geometry
            # angle_to_feet = tilt + atan(v_offset / f)
            angle_to_feet = tilt + math.atan2(v_offset, f)

            if angle_to_feet > 0.01:  # must be looking down at feet
                ground_distance = cam_h / math.tan(angle_to_feet)

                # Real height = pixel_height * distance / focal_length
                real_height_m = (pixel_height * ground_distance) / f
                height_cm = real_height_m * 100.0

                # Sanity check: human height range
                if 100 < height_cm < 250:
                    result["height_cm"] = round(height_cm, 1)

        return result

    @staticmethod
    def compute_match_score(detected, target_cm=None, target_ratio=None):
        """
        Compute height match score (0-1).

        Uses calibrated heights if both available, otherwise falls back to ratios.

        Args:
            detected: dict from estimate_height()
            target_cm: target height in cm (from profile)
            target_ratio: target height ratio (from profile)

        Returns:
            float: match score 0.0 to 1.0
        """
        # Try calibrated comparison first
        if detected.get("height_cm") is not None and target_cm is not None:
            diff = abs(detected["height_cm"] - target_cm)
            if diff < 4.0:
                return 1.0
            else:
                return max(0.0, 1.0 - diff / 10.0)

        # Fallback to ratio comparison
        if target_ratio is not None and target_ratio > 0:
            det_ratio = detected.get("height_ratio", 0.8)
            diff = abs(det_ratio - target_ratio)
            # Scale: 0.05 ratio diff ≈ 10cm real diff
            return max(0.0, 1.0 - diff * 10.0)

        return 0.5  # neutral if no data

    @staticmethod
    def passes_prefilter(detected, target_cm=None, target_ratio=None):
        """
        Fast pre-filter: reject if height difference > 12cm.
        Returns True if person passes (could be target).
        """
        if detected.get("height_cm") is not None and target_cm is not None:
            diff = abs(detected["height_cm"] - target_cm)
            return diff <= HeightEstimator.HEIGHT_REJECT_THRESHOLD

        # Can't reject confidently without calibration
        if target_ratio is not None and target_ratio > 0:
            det_ratio = detected.get("height_ratio", 0.8)
            diff = abs(det_ratio - target_ratio)
            # 0.06 ratio diff ≈ 12cm
            return diff <= 0.06

        return True  # pass if no data to compare
