"""RoadGuard AI — Webots R2025a Supervisor & Vision Warning Controller.

Demonstrates the complete sensing -> spatial localization -> warning pipeline:
  1. Deterministic scripted vehicle motion (lead car + following motorcycle).
  2. Real camera-image pothole detection using OpenCV (no ground-truth shortcut).
  3. Calibrated pinhole ground-plane projection to estimate width, lateral offset,
     and longitudinal distance ahead of the lead car's front bumper.
  4. Odometry-referenced hazard tracking so the rear warning remains active while
     the car passes over the pothole and until the following motorcycle clears it.
  5. Spatial mapping across 11 independently controlled rear LED segments:
       - Index 0  = leftmost  (+0.75 m, +Y in ENU/FLU frame)
       - Index 10 = rightmost (-0.75 m, -Y in ENU/FLU frame)
       - State 0  = OFF, 1 = Amber (standard hazard), 2 = Red (wide hazard)

Environment variables (all optional):
  ROADGUARD_DIAGNOSTIC=1   Log ground-truth vs CV audit metrics (NEVER feeds LEDs).
  ROADGUARD_SAVE_FRAMES=1  Save annotated camera PNG frames to diagnostics/.
  ROADGUARD_LOOP=1         Loop the deterministic scenario continuously at the end.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Scenario & vehicle geometry constants (must match worlds/roadguard.wbt)
# ---------------------------------------------------------------------------
CAR_X0 = 14.0                  # Initial car center X [m]
MOTO_X0 = 4.0                  # Initial motorcycle center X [m]
FOLLOW_DISTANCE_M = CAR_X0 - MOTO_X0  # 10.0 m center-to-center (6.85 m bumper-to-wheel)
VEHICLE_SPEED_MPS = 5.0        # 5.0 m/s = 18 km/h deterministic cruising speed
END_CAR_X = 74.0               # Stop/loop once car reaches X = 74.0 m (12.0 s run)

CAR_FRONT_X = 2.10             # Car front bumper local X [m]
CAR_REAR_X = -2.10             # Car rear bumper local X [m]
TYRE_INNER_Y = 0.67            # Clear underbody corridor is [-0.67, +0.67] m
WHEEL_R_CAR = 0.33             # Car wheel radius [m]
WHEEL_R_MOTO = 0.30            # Motorcycle wheel radius [m]

# Front camera mounting & optics (ENU/FLU: +X fwd, +Y left, +Z up)
CAM_NAME = "front_camera"
CAM_X = 0.72                   # Car-local X [m] (windshield header)
CAM_Z = 1.50                   # Height above road plane z = 0 [m]
CAM_PITCH_RAD = 0.24           # Nose-down pitch around +Y [rad] (~13.75 deg)
CAM_WIDTH = 640
CAM_HEIGHT = 360
CAM_HFOV_RAD = 1.10            # Horizontal field of view [rad] (~63.0 deg)

DISPLAY_NAME = "cv_display"

# Rear LED warning strip (11 independent segments, left-to-right = led_0..led_10)
NUM_LEDS = 11
LED_PITCH_M = 0.150
LED_STATE_OFF = 0
LED_STATE_AMBER = 1
LED_STATE_RED = 2
WIDE_DIAMETER_THRESHOLD_M = 0.84  # >= 0.84 m equiv diameter triggers Red instead of Amber
WIDE_HAZARD_THRESHOLD_M = 0.68    # Legacy alias kept for display/backwards compatibility
LED_SAFETY_PAD_M = 0.00           # Exact lateral interval mapping across 0.15 m segments

# YOLO26n ONNX inference defaults (override detector via ROADGUARD_DETECTOR=opencv|yolo26n)
DEFAULT_DETECTOR_MODE = "yolo26n"
YOLO_MODEL_PATH = Path(__file__).resolve().parent / "models" / "pothole_yolo26n.onnx"
YOLO_INPUT_SIZE = 640
YOLO_CONF_DETECTED = 0.45         # Confirmed pothole detection threshold
YOLO_CONF_LOW = 0.28              # Display-only low-confidence threshold
YOLO_IOU_THRESH = 0.45            # NMS IoU threshold

# Detection ROI in car-local road coordinates (calibrated, pothole-agnostic)
ROI_Y_HALF_M = 1.60            # Stay safely inside white/yellow lane boundaries
ROI_D_AHEAD_MIN_M = 1.25       # Exclude hood edge near bottom of frame
ROI_D_AHEAD_MAX_M = 11.50      # Max reliable look-ahead distance ahead of bumper

# Hazard tracking parameters
CONFIRM_HITS = 2               # Consecutive/accumulated hits before activating warning
MAX_WARN_DISTANCE_M = 11.50    # Activate warning when hazard is within 11.5 m ahead
HAZARD_CLEAR_MARGIN_M = 1.60   # Keep lit until 1.6 m behind motorcycle center
MATCH_LONG_TOL_M = 1.35        # Longitudinal association gate [m]
MATCH_LAT_TOL_M = 0.55         # Lateral association gate [m]
CONF_DETECTED = 0.55           # Minimum confidence for status == "DETECTED"
CONF_LOW = 0.35                # Minimum confidence for status == "LOW_CONF"

# Motorcycle rider reactive avoidance (driven ONLY by live rear LED states, no ground truth)
RIDER_REACTION_DELAY_S = 0.55     # Perception-reaction delay after LED illuminates [s]
RIDER_AVOID_OFFSET_M = 0.98       # Target lateral lane offset away from glowing LEDs [m]
RIDER_MAX_LAT_SPEED_MPS = 1.15    # Smooth lane-shift lateral speed [m/s]
RIDER_MAX_LAT_ACCEL_MPS2 = 2.40   # Smooth steering acceleration cap [m/s^2]
RIDER_MAX_LEAN_RAD = 0.24         # Max bike roll lean into turn (~13.8 deg)
RIDER_MAX_STEER_RAD = 0.34        # Max visible handlebar/fork steering angle (~19.5 deg)

# Ground-truth node DEFs used *exclusively* in optional diagnostic audit logs
DIAGNOSTIC_POTHOLE_DEFS = ("POTHOLE_1", "POTHOLE_2")
DIAGNOSTIC_POTHOLE_SIZES = {
    "POTHOLE_1": (0.88, 0.65),  # (approx cavity length_x, width_y)
    "POTHOLE_2": (1.06, 0.76),
}


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Detection:
    """Single camera-frame pothole detection result."""

    status: str                  # "DETECTED", "LOW_CONF", or "NONE"
    confidence: float            # [0.0, 1.0] model or image-feature confidence
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in pixels
    centroid_px: Tuple[float, float]
    d_ahead_m: float             # Estimated longitudinal distance ahead of car bumper [m]
    y_center_m: float            # Lateral offset (+ left, - right) [m]
    width_m: float               # Estimated physical lateral width [m]
    length_m: float              # Estimated physical longitudinal length [m]
    diameter_m: float            # Equivalent circular diameter sqrt(width * length) [m]
    area_px: float
    contrast_ratio: float
    solidity: float
    underbody_corridor: bool     # True if center lies between car's left/right tyres


@dataclass
class TrackedHazard:
    """Odometry-referenced hazard tracked from front camera detection past the rider."""

    hazard_id: int
    s_est: float                 # Estimated longitudinal world X [m] from odometry
    y_est: float                 # Filtered lateral offset [m] (+ left, - right)
    width_est: float             # Filtered lateral width [m]
    length_est: float            # Filtered longitudinal length [m]
    diameter_est: float          # Filtered equivalent diameter [m]
    confidence: float
    hits: int
    last_seen_t: float
    first_seen_t: float
    last_d_ahead_m: float


# ---------------------------------------------------------------------------
# Pinhole ground-plane camera calibration
# ---------------------------------------------------------------------------
class CameraCalibration:
    """Analytical flat-ground pinhole projection for a forward-pitched Webots camera.

    Webots R2025a uses FLU axes for Camera devices (+X optical axis, +Y left, +Z up)
    and image origin at top-left (+u right, +v down). A positive rotation by `pitch_rad`
    about +Y tilts the camera optical axis downward toward the z = 0 road plane.
    """

    def __init__(
        self,
        width: int = CAM_WIDTH,
        height: int = CAM_HEIGHT,
        hfov_rad: float = CAM_HFOV_RAD,
        cam_x: float = CAM_X,
        cam_z: float = CAM_Z,
        pitch_rad: float = CAM_PITCH_RAD,
        car_front_x: float = CAR_FRONT_X,
    ) -> None:
        self.width = width
        self.height = height
        self.hfov_rad = hfov_rad
        self.cam_x = cam_x
        self.cam_z = cam_z
        self.pitch_rad = pitch_rad
        self.car_front_x = car_front_x

        self.cx = width * 0.5
        self.cy = height * 0.5
        self.fx = (width * 0.5) / math.tan(hfov_rad * 0.5)
        self.fy = self.fx  # Webots planar camera pixels are square
        self._cos_p = math.cos(pitch_rad)
        self._sin_p = math.sin(pitch_rad)

    def pixel_to_ground(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """Project image pixel (u, v) onto the flat road plane z = 0.

        Returns car-local (x_rel, y_rel) in meters, or None if the ray is above the horizon.
        """
        # Ray direction in camera FLU coordinates
        rx = 1.0
        ry = -(u - self.cx) / self.fx
        rz = -(v - self.cy) / self.fy

        # Rotate camera -> car-local frame (+pitch_rad about +Y)
        wx = self._cos_p * rx + self._sin_p * rz
        wy = ry
        wz = -self._sin_p * rx + self._cos_p * rz

        if wz >= -1e-4:
            return None

        t = -self.cam_z / wz
        if t <= 0.0:
            return None

        x_rel = self.cam_x + t * wx
        y_rel = t * wy
        return (x_rel, y_rel)

    def ground_to_pixel(self, x_rel: float, y_rel: float) -> Optional[Tuple[float, float]]:
        """Project car-local road point (x_rel, y_rel, 0) into image pixel (u, v)."""
        dx = x_rel - self.cam_x
        dy = y_rel
        dz = -self.cam_z

        # Rotate car-local -> camera frame (-pitch_rad about +Y)
        xc = self._cos_p * dx - self._sin_p * dz
        yc = dy
        zc = self._sin_p * dx + self._cos_p * dz

        if xc <= 0.1:
            return None

        u = self.cx - self.fx * (yc / xc)
        v = self.cy - self.fy * (zc / xc)
        return (u, v)

    def lane_roi_polygon(
        self,
        d_ahead_min: float = ROI_D_AHEAD_MIN_M,
        d_ahead_max: float = ROI_D_AHEAD_MAX_M,
        y_half: float = ROI_Y_HALF_M,
    ) -> List[Tuple[int, int]]:
        """Return clipped image polygon (4 corners) covering the calibrated ego lane."""
        x_near = self.car_front_x + d_ahead_min
        x_far = self.car_front_x + d_ahead_max
        corners_world = [
            (x_near, +y_half),
            (x_near, -y_half),
            (x_far, -y_half),
            (x_far, +y_half),
        ]
        pts: List[Tuple[int, int]] = []
        for x_w, y_w in corners_world:
            proj = self.ground_to_pixel(x_w, y_w)
            if proj is None:
                continue
            u = int(round(max(0.0, min(self.width - 1.0, proj[0]))))
            v = int(round(max(0.0, min(self.height - 1.0, proj[1]))))
            pts.append((u, v))
        return pts

    def estimate_hazard_metrics(
        self, bbox: Tuple[int, int, int, int]
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Convert pixel bbox (x, y, w, h) into (d_ahead_m, y_center_m, width_m, length_m, diameter_m)."""
        bx, by, bw, bh = bbox
        # Sample slightly below bbox midline to compensate for flat-patch foreshortening
        v_eval = by + 0.55 * bh
        u_left = float(bx)
        u_right = float(bx + bw)
        u_center = bx + 0.5 * bw

        p_left = self.pixel_to_ground(u_left, v_eval)
        p_right = self.pixel_to_ground(u_right, v_eval)
        p_center = self.pixel_to_ground(u_center, v_eval)
        if p_left is None or p_right is None or p_center is None:
            return None

        d_ahead_m = p_center[0] - self.car_front_x
        y_center_m = 0.5 * (p_left[1] + p_right[1])
        width_m = abs(p_left[1] - p_right[1])

        # Longitudinal length from bottom edge (near) to top edge (far), clamped for horizon stability
        p_near = self.pixel_to_ground(u_center, float(by + bh))
        p_far = self.pixel_to_ground(u_center, float(by))
        if p_near is not None and p_far is not None:
            raw_len = abs(p_far[0] - p_near[0])
            length_m = min(raw_len, max(width_m * 2.2, 1.8))
        else:
            length_m = width_m

        diameter_m = math.sqrt(max(width_m * length_m, 1e-6))
        return (d_ahead_m, y_center_m, width_m, length_m, diameter_m)


# ---------------------------------------------------------------------------
# OpenCV road pothole detector (real image processing only)
# ---------------------------------------------------------------------------
class OpenCVPotholeDetector:
    """Detect dark, desaturated road surface cavities inside the ego-lane ROI.

    Pipeline:
      1. Convert Webots BGRA buffer -> BGR -> grayscale + HSV, light Gaussian blur.
      2. Compute robust median luminance & MAD of sunlit asphalt inside the ROI.
      3. Adaptive dark-anomaly + low-saturation thresholding.
      4. Morphological open/close cleanup to remove aliasing specks and fill cavities.
      5. External contour filtering (area, solidity, aspect ratio, local ring contrast).
      6. Ground-plane projection via CameraCalibration to obtain width, lateral offset,
         and forward distance ahead of the car bumper.

    Limitation:
      Classical appearance-based segmentation can struggle with strong localized shadows,
      wet dark asphalt patches, tar snakes, or poor lighting. For production deployment,
      a learned semantic/object detector with stereo/depth validation is recommended.
    """

    def __init__(self, calibration: CameraCalibration) -> None:
        if cv2 is None or np is None:
            raise RuntimeError(
                "OpenCV (cv2) and NumPy are required for camera-based pothole detection. "
                "Install them with: pip install -r controllers/roadguard_controller/requirements.txt"
            )
        self.cal = calibration
        self.roi_points = calibration.lane_roi_polygon()
        if len(self.roi_points) < 3:
            raise RuntimeError("Calibrated ego-lane ROI polygon is degenerate.")

        self.roi_mask = np.zeros((calibration.height, calibration.width), dtype=np.uint8)
        poly = np.array(self.roi_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(self.roi_mask, [poly], 255)
        self.roi_area = float(cv2.countNonZero(self.roi_mask))
        self.roi_y_max = int(max(pt[1] for pt in self.roi_points))

        self._kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))
        self._kernel_ring_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))
        self._kernel_ring_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def detect(
        self, raw_bgra: bytes
    ) -> Tuple[List[Detection], "np.ndarray", "np.ndarray", Dict[str, float]]:
        """Run pothole detection on a raw Webots Camera BGRA image buffer.

        Returns (detections_sorted_by_confidence, bgr_frame, binary_mask, frame_stats).
        """
        frame_bgra = np.frombuffer(raw_bgra, dtype=np.uint8).reshape(
            (self.cal.height, self.cal.width, 4)
        )
        bgr = frame_bgra[:, :, :3].copy()

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]

        roi_pixels = blurred[self.roi_mask > 0]
        road_median = float(np.median(roi_pixels))
        mad = float(np.median(np.abs(roi_pixels.astype(np.float32) - road_median))) * 1.4826
        dark_thresh = min(road_median * 0.58, road_median - max(22.0, 3.5 * mad))

        dark_mask = (blurred < dark_thresh) & (sat < 110) & (self.roi_mask > 0)
        mask = (dark_mask.astype(np.uint8)) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel_close)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 50.0 or area > 0.25 * self.roi_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 6 or bh < 3:
                continue

            # Guard against dark ego-vehicle hood slivers entering bottom of ROI
            if (by + bh) >= (self.roi_y_max - 1) and bw > int(self.cal.width * 0.45):
                continue

            aspect = bw / float(bh)
            if aspect < 0.6 or aspect > 14.0:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / hull_area if hull_area > 0.0 else 0.0
            if solidity < 0.45:
                continue

            # Measure local contrast between contour interior and surrounding asphalt ring
            comp_mask = np.zeros_like(mask)
            cv2.drawContours(comp_mask, [cnt], -1, 255, thickness=-1)
            ring_outer = cv2.dilate(comp_mask, self._kernel_ring_outer)
            ring_inner = cv2.dilate(comp_mask, self._kernel_ring_inner)
            ring = cv2.bitwise_and(cv2.subtract(ring_outer, ring_inner), self.roi_mask)

            ring_vals = gray[ring > 0]
            inner_vals = gray[comp_mask > 0]
            if ring_vals.size < 16 or inner_vals.size == 0:
                continue

            local_bg = float(np.median(ring_vals))
            inner_mean = float(np.mean(inner_vals))
            diff = local_bg - inner_mean
            contrast_ratio = diff / max(local_bg, 1.0)
            if diff < 26.0 or contrast_ratio < 0.35:
                continue

            metrics = self.cal.estimate_hazard_metrics((bx, by, bw, bh))
            if metrics is None:
                continue
            d_ahead_m, y_center_m, width_m, length_m, diameter_m = metrics

            if not (ROI_D_AHEAD_MIN_M - 0.3 <= d_ahead_m <= ROI_D_AHEAD_MAX_M + 0.5):
                continue
            if width_m < 0.14 or width_m > 1.55:
                continue
            if abs(y_center_m) > ROI_Y_HALF_M:
                continue

            # Transparent image-evidence confidence score in [0, 1]
            contrast_score = min(1.0, contrast_ratio / 0.72)
            solidity_score = min(1.0, solidity / 0.85)
            size_score = min(1.0, area / 420.0)
            width_score = 1.0 if 0.22 <= width_m <= 1.15 else 0.55
            confidence = (
                0.42 * contrast_score
                + 0.23 * solidity_score
                + 0.20 * size_score
                + 0.15 * width_score
            )
            confidence = max(0.0, min(1.0, confidence))

            if confidence >= CONF_DETECTED:
                status = "DETECTED"
            elif confidence >= CONF_LOW:
                status = "LOW_CONF"
            else:
                continue

            m = cv2.moments(cnt)
            if m["m00"] > 0:
                cx_px = m["m10"] / m["m00"]
                cy_px = m["m01"] / m["m00"]
            else:
                cx_px = bx + 0.5 * bw
                cy_px = by + 0.5 * bh

            detections.append(
                Detection(
                    status=status,
                    confidence=confidence,
                    bbox=(bx, by, bw, bh),
                    centroid_px=(cx_px, cy_px),
                    d_ahead_m=d_ahead_m,
                    y_center_m=y_center_m,
                    width_m=width_m,
                    length_m=length_m,
                    diameter_m=diameter_m,
                    area_px=area,
                    contrast_ratio=contrast_ratio,
                    solidity=solidity,
                    underbody_corridor=(abs(y_center_m) < (TYRE_INNER_Y + 0.15)),
                )
            )

        detections.sort(key=lambda d: (d.confidence, d.area_px), reverse=True)
        stats = {
            "road_median": road_median,
            "road_mad": mad,
            "dark_thresh": dark_thresh,
            "contours": float(len(contours)),
        }
        return detections, bgr, mask, stats


# ---------------------------------------------------------------------------
# YOLO26n ONNX pothole detector (trained on synthetic Indian road imagery)
# ---------------------------------------------------------------------------
class YOLO26ONNXPotholeDetector:
    """Detect potholes using the trained YOLO26n ONNX model on CPU via onnxruntime.

    Estimates physical position (d_ahead_m, y_center_m) and diameter (width_m, length_m,
    diameter_m) by projecting predicted 2D bounding boxes through CameraCalibration.
    """

    def __init__(
        self,
        calibration: CameraCalibration,
        model_path: Path = YOLO_MODEL_PATH,
        input_size: int = YOLO_INPUT_SIZE,
        conf_detected: float = YOLO_CONF_DETECTED,
        conf_low: float = YOLO_CONF_LOW,
        iou_thresh: float = YOLO_IOU_THRESH,
    ) -> None:
        if cv2 is None or np is None:
            raise RuntimeError(
                "OpenCV (cv2) and NumPy are required. "
                "Install with: pip install -r controllers/roadguard_controller/requirements.txt"
            )
        if ort is None:
            raise RuntimeError(
                "onnxruntime is required for YOLO26n inference. "
                "Install with: pip install -r controllers/roadguard_controller/requirements.txt"
            )
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"YOLO26n ONNX model not found at {model_path}. "
                "Run training/train_yolo26n.py or set ROADGUARD_DETECTOR=opencv."
            )

        self.cal = calibration
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.conf_detected = conf_detected
        self.conf_low = conf_low
        self.iou_thresh = iou_thresh

        self.session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def _letterbox(self, bgr: "np.ndarray") -> Tuple["np.ndarray", float, float, float]:
        """Resize keeping aspect ratio and pad to square `input_size` with gray 114."""
        h, w = bgr.shape[:2]
        scale = min(self.input_size / float(w), self.input_size / float(h))
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_x = (self.input_size - new_w) * 0.5
        pad_y = (self.input_size - new_h) * 0.5
        top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
        left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        if padded.shape[0] != self.input_size or padded.shape[1] != self.input_size:
            padded = cv2.resize(padded, (self.input_size, self.input_size))
        return padded, scale, float(left), float(top)

    def _parse_outputs(
        self, raw_out: "np.ndarray", scale: float, pad_x: float, pad_y: float
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        """Parse YOLO26 ONNX outputs: either (1, 5, 8400) or end-to-end (1, N, 6)."""
        out = np.squeeze(raw_out, axis=0)
        candidates: List[Tuple[Tuple[int, int, int, int], float]] = []

        if out.ndim == 2 and out.shape[1] == 6:
            # End-to-end NMS-free format: [x1, y1, x2, y2, score, class_id]
            for x1, y1, x2, y2, score, _cls in out:
                sc = float(score)
                if sc < self.conf_low:
                    continue
                bx1 = int(round(max(0.0, min(self.cal.width - 1.0, (x1 - pad_x) / scale))))
                by1 = int(round(max(0.0, min(self.cal.height - 1.0, (y1 - pad_y) / scale))))
                bx2 = int(round(max(0.0, min(self.cal.width - 1.0, (x2 - pad_x) / scale))))
                by2 = int(round(max(0.0, min(self.cal.height - 1.0, (y2 - pad_y) / scale))))
                if (bx2 - bx1) >= 6 and (by2 - by1) >= 3:
                    candidates.append(((bx1, by1, bx2 - bx1, by2 - by1), sc))
            return candidates

        # Standard single-class head: (5, 8400) -> (8400, 5) of [cx, cy, w, h, score]
        if out.ndim == 2 and out.shape[0] < out.shape[1]:
            out = out.T
        if out.ndim != 2 or out.shape[1] < 5:
            return candidates

        scores = out[:, 4]
        keep = scores >= self.conf_low
        if not np.any(keep):
            return candidates

        boxes_xywh: List[List[int]] = []
        confs: List[float] = []
        for row in out[keep]:
            cx, cy, bw, bh, sc = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
            x1 = (cx - bw * 0.5 - pad_x) / scale
            y1 = (cy - bh * 0.5 - pad_y) / scale
            x2 = (cx + bw * 0.5 - pad_x) / scale
            y2 = (cy + bh * 0.5 - pad_y) / scale
            bx1 = int(round(max(0.0, min(self.cal.width - 1.0, x1))))
            by1 = int(round(max(0.0, min(self.cal.height - 1.0, y1))))
            bx2 = int(round(max(0.0, min(self.cal.width - 1.0, x2))))
            by2 = int(round(max(0.0, min(self.cal.height - 1.0, y2))))
            if (bx2 - bx1) >= 6 and (by2 - by1) >= 3:
                boxes_xywh.append([bx1, by1, bx2 - bx1, by2 - by1])
                confs.append(sc)

        if not boxes_xywh:
            return candidates

        idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, self.conf_low, self.iou_thresh)
        if len(idxs) > 0:
            for idx in np.array(idxs).reshape(-1):
                b = boxes_xywh[int(idx)]
                candidates.append(((b[0], b[1], b[2], b[3]), confs[int(idx)]))
        return candidates

    def detect(
        self, raw_bgra: bytes
    ) -> Tuple[List[Detection], "np.ndarray", "np.ndarray", Dict[str, float]]:
        """Run YOLO26n ONNX detection on a raw Webots Camera BGRA image buffer."""
        frame_bgra = np.frombuffer(raw_bgra, dtype=np.uint8).reshape(
            (self.cal.height, self.cal.width, 4)
        )
        bgr = frame_bgra[:, :, :3].copy()

        padded, scale, pad_x, pad_y = self._letterbox(bgr)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        raw_dets = self._parse_outputs(outputs[0], scale, pad_x, pad_y)

        detections: List[Detection] = []
        for (bx, by, bw, bh), score in raw_dets:
            metrics = self.cal.estimate_hazard_metrics((bx, by, bw, bh))
            if metrics is None:
                continue
            d_ahead_m, y_center_m, width_m, length_m, diameter_m = metrics

            if not (ROI_D_AHEAD_MIN_M - 0.3 <= d_ahead_m <= ROI_D_AHEAD_MAX_M + 1.5):
                continue
            if width_m < 0.14 or width_m > 1.65:
                continue
            if abs(y_center_m) > ROI_Y_HALF_M:
                continue

            status = "DETECTED" if score >= self.conf_detected else "LOW_CONF"
            detections.append(
                Detection(
                    status=status,
                    confidence=score,
                    bbox=(bx, by, bw, bh),
                    centroid_px=(bx + 0.5 * bw, by + 0.5 * bh),
                    d_ahead_m=d_ahead_m,
                    y_center_m=y_center_m,
                    width_m=width_m,
                    length_m=length_m,
                    diameter_m=diameter_m,
                    area_px=float(bw * bh),
                    contrast_ratio=0.0,
                    solidity=1.0,
                    underbody_corridor=(abs(y_center_m) < (TYRE_INNER_Y + 0.15)),
                )
            )

        detections.sort(key=lambda d: (d.confidence, d.area_px), reverse=True)
        empty_mask = np.zeros((self.cal.height, self.cal.width), dtype=np.uint8)
        stats = {
            "road_median": float(np.median(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))),
            "road_mad": 0.0,
            "dark_thresh": 0.0,
            "contours": float(len(detections)),
        }
        return detections, bgr, empty_mask, stats


# ---------------------------------------------------------------------------
# Odometry-referenced hazard tracker (holds warning from car -> motorcycle)
# ---------------------------------------------------------------------------
class HazardTracker:
    """Fuses camera detections over time using car odometry (no ground truth).

    Once the front camera estimates a pothole at `d_ahead_m` ahead of the bumper,
    its estimated road coordinate `s_est = car_x + CAR_FRONT_X + d_ahead_m` is stored.
    This keeps the rear LED strip illuminated while the car drives over the pothole
    (when the front camera can no longer see it) and turns it OFF once the hazard
    has passed safely behind the following motorcycle.
    """

    def __init__(
        self,
        car_front_x: float = CAR_FRONT_X,
        follow_distance_m: float = FOLLOW_DISTANCE_M,
        max_warn_distance_m: float = MAX_WARN_DISTANCE_M,
        clear_margin_m: float = HAZARD_CLEAR_MARGIN_M,
        confirm_hits: int = CONFIRM_HITS,
    ) -> None:
        self.car_front_x = car_front_x
        self.follow_distance_m = follow_distance_m
        self.max_warn_distance_m = max_warn_distance_m
        self.clear_margin_m = clear_margin_m
        self.confirm_hits = confirm_hits
        self._next_id = 1
        self.hazards: List[TrackedHazard] = []

    def reset(self) -> None:
        self._next_id = 1
        self.hazards.clear()

    def update(
        self, car_x: float, sim_time_s: float, detections: Sequence[Detection]
    ) -> List[TrackedHazard]:
        """Update tracked hazards with current-frame detections and return active ones."""
        for det in detections:
            if det.status != "DETECTED":
                continue

            s_obs = car_x + self.car_front_x + det.d_ahead_m
            match: Optional[TrackedHazard] = None
            best_dist = float("inf")

            for h in self.hazards:
                ds = abs(s_obs - h.s_est)
                dy = abs(det.y_center_m - h.y_est)
                if ds <= MATCH_LONG_TOL_M and dy <= MATCH_LAT_TOL_M:
                    dist = math.hypot(ds, dy)
                    if dist < best_dist:
                        best_dist = dist
                        match = h

            if match is None:
                self.hazards.append(
                    TrackedHazard(
                        hazard_id=self._next_id,
                        s_est=s_obs,
                        y_est=det.y_center_m,
                        width_est=det.width_m,
                        length_est=det.length_m,
                        diameter_est=det.diameter_m,
                        confidence=det.confidence,
                        hits=1,
                        last_seen_t=sim_time_s,
                        first_seen_t=sim_time_s,
                        last_d_ahead_m=det.d_ahead_m,
                    )
                )
                self._next_id += 1
            else:
                # Closer observations have much higher pixel resolution -> higher weight
                alpha = max(0.18, min(0.55, 0.18 + 0.045 * (10.0 - det.d_ahead_m)))
                match.s_est = (1.0 - alpha) * match.s_est + alpha * s_obs
                match.y_est = (1.0 - alpha) * match.y_est + alpha * det.y_center_m
                match.width_est = (1.0 - alpha) * match.width_est + alpha * det.width_m
                match.length_est = (1.0 - alpha) * match.length_est + alpha * det.length_m
                match.diameter_est = (1.0 - alpha) * match.diameter_est + alpha * det.diameter_m
                match.confidence = max(match.confidence * 0.96, det.confidence)
                match.hits += 1
                match.last_seen_t = sim_time_s
                match.last_d_ahead_m = det.d_ahead_m

        # Prune hazards cleared behind the following motorcycle (or stale unconfirmed noise)
        min_active_s = car_x - self.follow_distance_m - self.clear_margin_m
        max_active_s = car_x + self.car_front_x + self.max_warn_distance_m

        kept: List[TrackedHazard] = []
        active: List[TrackedHazard] = []
        for h in self.hazards:
            if h.s_est < min_active_s:
                continue
            if h.hits < self.confirm_hits and (sim_time_s - h.last_seen_t) > 0.5:
                continue
            kept.append(h)
            if h.hits >= self.confirm_hits and h.s_est <= max_active_s:
                active.append(h)

        self.hazards = kept
        return active


# ---------------------------------------------------------------------------
# Spatial LED warning strip mapper (11 segments, index 0 = left/+Y .. 10 = right/-Y)
# ---------------------------------------------------------------------------
class LEDWarningMapper:
    """Map active road hazards onto discrete rear LED bar segment states."""

    def __init__(
        self,
        num_leds: int = NUM_LEDS,
        pitch_m: float = LED_PITCH_M,
        wide_diameter_threshold_m: float = WIDE_DIAMETER_THRESHOLD_M,
        safety_pad_m: float = LED_SAFETY_PAD_M,
    ) -> None:
        self.num_leds = num_leds
        self.pitch_m = pitch_m
        self.wide_diameter_threshold_m = wide_diameter_threshold_m
        self.safety_pad_m = safety_pad_m
        half = (num_leds - 1) * 0.5
        self.segment_centers_y = [(half - i) * pitch_m for i in range(num_leds)]

    def map_hazards(self, active_hazards: Sequence[TrackedHazard]) -> List[int]:
        """Return list of length `num_leds` containing LED states (0=OFF, 1=AMBER, 2=RED)."""
        states = [LED_STATE_OFF] * self.num_leds
        half_seg = self.pitch_m * 0.5

        for h in active_hazards:
            level = (
                LED_STATE_RED
                if h.diameter_est >= self.wide_diameter_threshold_m
                else LED_STATE_AMBER
            )
            half_w = 0.5 * h.width_est + self.safety_pad_m
            y_min = h.y_est - half_w
            y_max = h.y_est + half_w

            lit_indices: List[int] = []
            for i, yc in enumerate(self.segment_centers_y):
                seg_min = yc - half_seg
                seg_max = yc + half_seg
                if seg_max >= y_min and seg_min <= y_max:
                    lit_indices.append(i)

            # Guarantee minimum 2-segment visibility for narrow confirmed hazards
            if len(lit_indices) < 2:
                nearest = sorted(
                    range(self.num_leds),
                    key=lambda idx: abs(self.segment_centers_y[idx] - h.y_est),
                )[:2]
                lit_indices = nearest

            for idx in lit_indices:
                states[idx] = max(states[idx], level)

        return states


# ---------------------------------------------------------------------------
# LED-reactive motorcycle rider avoidance (reads live rear LED bar state only)
# ---------------------------------------------------------------------------
class MotorcycleRiderAvoidance:
    """Smooth kinematic lane-offset avoidance driven strictly by the rear LED strip.

    The rider observes which side of the lead car's LED bar is glowing, waits a
    realistic reaction delay, then turns the front fork/handlebars, leans the bike
    into the curve, and glides past the hazard inside the ego lane before returning
    to center once the warning clears.
    """

    def __init__(
        self,
        segment_centers_y: Sequence[float],
        enabled: bool = True,
        reaction_delay_s: float = RIDER_REACTION_DELAY_S,
        avoid_offset_m: float = RIDER_AVOID_OFFSET_M,
        max_lat_speed: float = RIDER_MAX_LAT_SPEED_MPS,
        max_lat_accel: float = RIDER_MAX_LAT_ACCEL_MPS2,
        forward_speed: float = VEHICLE_SPEED_MPS,
    ) -> None:
        self.segment_centers_y = list(segment_centers_y)
        self.enabled = enabled
        self.reaction_delay_s = reaction_delay_s
        self.avoid_offset_m = avoid_offset_m
        self.max_lat_speed = max_lat_speed
        self.max_lat_accel = max_lat_accel
        self.forward_speed = forward_speed
        self.reset()

    def reset(self) -> None:
        self.y = 0.0
        self.vy = 0.0
        self.yaw = 0.0
        self.roll = 0.0
        self.steer = 0.0
        self.target_y = 0.0
        self._led_on_time = 0.0
        self._latched_dir = 0  # -1 = right (-Y), +1 = left (+Y), 0 = center
        self.last_status = "CENTER"

    def _led_centroid_y(self, led_states: Sequence[int]) -> Optional[float]:
        total_w = 0.0
        weighted_y = 0.0
        for yc, state in zip(self.segment_centers_y, led_states):
            if state > 0:
                w = float(state)
                weighted_y += yc * w
                total_w += w
        if total_w <= 0.0:
            return None
        return weighted_y / total_w

    def step(
        self, led_states: Sequence[int], dt_s: float
    ) -> Tuple[float, float, float, float, Optional[str]]:
        """Update lateral pose, yaw, lean roll, and fork steering angle.

        Returns (y_m, yaw_rad, roll_rad, steer_rad, optional_event_log_msg).
        """
        if not self.enabled:
            self.last_status = "FIXED"
            return (0.0, 0.0, 0.0, 0.0, None)

        event_msg: Optional[str] = None
        led_y = self._led_centroid_y(led_states)

        if led_y is not None:
            self._led_on_time += dt_s
            if self._latched_dir == 0 and self._led_on_time >= self.reaction_delay_s:
                # Move to the clearer side opposite the glowing LED centroid
                self._latched_dir = -1 if led_y >= 0.0 else 1
                self.target_y = self._latched_dir * self.avoid_offset_m
                side = "LEFT" if self._latched_dir > 0 else "RIGHT"
                self.last_status = f"AVOID {side}"
                event_msg = (
                    f"RIDER sees LED warning (y_led={led_y:+.2f}m) -> "
                    f"steering {side} to y={self.target_y:+.2f}m"
                )
        else:
            self._led_on_time = 0.0
            if self._latched_dir != 0:
                self._latched_dir = 0
                self.target_y = 0.0
                self.last_status = "RETURN"
                event_msg = "RIDER sees LED cleared -> returning smoothly to lane center"

        # Smooth critically-damped steering toward target_y
        err_y = self.target_y - self.y
        vy_cmd = self.max_lat_speed * math.tanh(err_y / 0.36)
        max_dv = self.max_lat_accel * dt_s
        dv = max(-max_dv, min(max_dv, vy_cmd - self.vy))
        self.vy += dv
        self.y += self.vy * dt_s
        self.y = max(-1.12, min(1.12, self.y))

        if self._latched_dir == 0 and abs(err_y) < 0.04 and abs(self.vy) < 0.04:
            self.last_status = "CENTER"

        self.yaw = math.atan2(self.vy, self.forward_speed)
        # ENU/FLU: +roll around +X leans RIGHT (-Y), -roll leans LEFT (+Y)
        self.roll = max(-RIDER_MAX_LEAN_RAD, min(RIDER_MAX_LEAN_RAD, -self.yaw * 1.25))
        # Visible handlebar/front-fork turn angle around +Z (+steer turns LEFT, -steer turns RIGHT)
        self.steer = max(
            -RIDER_MAX_STEER_RAD,
            min(RIDER_MAX_STEER_RAD, (vy_cmd - self.vy) * 0.32 + self.yaw * 0.65),
        )
        return (self.y, self.yaw, self.roll, self.steer, event_msg)


# ---------------------------------------------------------------------------
# HUD Display renderer (Webots Display overlay + optional PNG snapshot export)
# ---------------------------------------------------------------------------
def render_cv_display(
    display,
    raw_bgra: bytes,
    calibration: CameraCalibration,
    detections: Sequence[Detection],
    active_hazards: Sequence[TrackedHazard],
    led_states: Sequence[int],
    car_x: float,
    sim_time_s: float,
    diagnostic_mode: bool,
    detector_label: str = "YOLO26N",
    rider_status: str = "CENTER",
) -> None:
    """Draw the live front-camera feed with detections (position + diameter) and LED mirror bar."""
    from controller import Display

    img_ref = display.imageNew(raw_bgra, Display.BGRA, calibration.width, calibration.height)
    display.imagePaste(img_ref, 0, 0, False)
    display.imageDelete(img_ref)

    # Calibrated ego-lane ROI trapezoid
    roi_pts = calibration.lane_roi_polygon()
    if len(roi_pts) >= 3:
        display.setAlpha(0.75)
        display.setColor(0x38BDF8)
        display.drawPolygon(
            [p[0] for p in roi_pts],
            [p[1] for p in roi_pts],
        )

    display.setAlpha(1.0)
    display.setFont("Arial", 11, True)

    # Bounding boxes for current-frame detections
    for det in detections:
        bx, by, bw, bh = det.bbox
        color = 0xF59E0B if det.status == "DETECTED" else 0xFACC15
        if det.diameter_m >= WIDE_DIAMETER_THRESHOLD_M:
            color = 0xEF4444
        display.setColor(color)
        display.drawRectangle(bx, by, bw, bh)
        label = (
            f"{det.status} {det.confidence:.2f} | "
            f"d={det.d_ahead_m:.1f}m y={det.y_center_m:+.2f}m dia={det.diameter_m:.2f}m"
        )
        text_y = max(32, by - 16)
        text_x = max(8, min(calibration.width - 285, bx - 40))
        display.drawText(label, text_x, text_y)

    # Top telemetry bar
    display.setAlpha(0.78)
    display.setColor(0x0F172A)
    display.fillRectangle(0, 0, calibration.width, 28)
    display.setAlpha(1.0)
    display.setColor(0xF8FAFC)
    mode_tag = f"{detector_label}+DIAG" if diagnostic_mode else detector_label
    hdr = (
        f"RoadGuard AI [{mode_tag}]  t={sim_time_s:4.1f}s  "
        f"hazards={len(active_hazards)}  rider={rider_status}"
    )
    display.drawText(hdr, 10, 7)

    # Bottom rear LED strip mirror (shows exact 11-segment output)
    bar_w, bar_h = 330, 32
    bar_x = (calibration.width - bar_w) // 2
    bar_y = calibration.height - bar_h - 10
    display.setAlpha(0.85)
    display.setColor(0x0B0F19)
    display.fillRectangle(bar_x - 8, bar_y - 16, bar_w + 16, bar_h + 22)
    display.setAlpha(1.0)
    display.setColor(0xCBD5E1)
    display.setFont("Arial", 9, True)
    display.drawText("REAR LED WARNING BAR (L -> R)", bar_x + 56, bar_y - 13)

    seg_step = bar_w / float(len(led_states))
    for i, state in enumerate(led_states):
        sx = int(round(bar_x + i * seg_step + 2))
        sw = int(round(seg_step - 4))
        if state == LED_STATE_RED:
            col = 0xFF2612
        elif state == LED_STATE_AMBER:
            col = 0xFF8000
        else:
            col = 0x262930
        display.setColor(col)
        display.fillRectangle(sx, bar_y + 4, sw, bar_h - 8)


def save_annotated_frame(
    out_dir: Path,
    step_idx: int,
    bgr: "np.ndarray",
    calibration: CameraCalibration,
    detections: Sequence[Detection],
    led_states: Sequence[int],
    sim_time_s: float,
) -> None:
    """Save an annotated camera snapshot when ROADGUARD_SAVE_FRAMES=1."""
    if cv2 is None or np is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    vis = bgr.copy()
    roi_pts = calibration.lane_roi_polygon()
    if len(roi_pts) >= 3:
        poly = np.array(roi_pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [poly], True, (248, 189, 56), 1)
    for det in detections:
        bx, by, bw, bh = det.bbox
        col = (18, 38, 255) if det.diameter_m >= WIDE_DIAMETER_THRESHOLD_M else (0, 140, 255)
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), col, 2)
        cv2.putText(
            vis,
            f"d={det.d_ahead_m:.1f} y={det.y_center_m:+.2f} dia={det.diameter_m:.2f} c={det.confidence:.2f}",
            (max(4, bx - 30), max(18, by - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            col,
            1,
            cv2.LINE_AA,
        )
    # Mirror LED strip along bottom
    for i, st in enumerate(led_states):
        x0 = 155 + i * 30
        col = (18, 38, 255) if st == LED_STATE_RED else ((0, 140, 255) if st == LED_STATE_AMBER else (48, 41, 38))
        cv2.rectangle(vis, (x0, 326), (x0 + 26, 348), col, -1)
    cv2.putText(
        vis,
        f"RoadGuard AI t={sim_time_s:.2f}s",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_dir / f"frame_{step_idx:04d}.png"), vis)


# ---------------------------------------------------------------------------
# Main Webots Supervisor loop
# ---------------------------------------------------------------------------
def _set_wheel_spin(wheel_fields: Sequence[Tuple[object, float]], distance_m: float) -> None:
    """Rotate wheel Pose nodes about +Y so wheels roll forward along +X."""
    for rot_field, radius in wheel_fields:
        if rot_field is not None:
            angle = distance_m / radius
            rot_field.setSFRotation([0.0, 1.0, 0.0, angle])


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def main() -> None:
    from controller import Supervisor

    diagnostic_mode = _env_flag("ROADGUARD_DIAGNOSTIC")
    save_frames = _env_flag("ROADGUARD_SAVE_FRAMES")
    auto_loop = _env_flag("ROADGUARD_LOOP")
    avoid_env = os.environ.get("ROADGUARD_MOTO_AVOID", "1").strip().lower()
    moto_avoid_enabled = avoid_env not in ("0", "false", "no", "off")

    supervisor = Supervisor()
    timestep_ms = int(supervisor.getBasicTimeStep())
    dt_s = timestep_ms / 1000.0

    # Vehicle nodes & fields for deterministic scripted motion
    car_node = supervisor.getSelf()
    car_trans_field = car_node.getField("translation") if car_node else None
    moto_node = supervisor.getFromDef("FOLLOW_MOTORCYCLE")
    moto_trans_field = moto_node.getField("translation") if moto_node else None
    moto_rot_field = moto_node.getField("rotation") if moto_node else None
    moto_lean_node = supervisor.getFromDef("MOTO_LEAN_GROUP")
    moto_lean_rot_field = moto_lean_node.getField("rotation") if moto_lean_node else None
    moto_steer_node = supervisor.getFromDef("MOTO_STEER_FORK")
    moto_steer_rot_field = moto_steer_node.getField("rotation") if moto_steer_node else None
    cam_anchor_node = supervisor.getFromDef("CAMERA_ANCHOR")
    cam_anchor_trans_field = cam_anchor_node.getField("translation") if cam_anchor_node else None

    if car_trans_field is None:
        raise RuntimeError("Could not access ROADGUARD_CAR translation field (check supervisor TRUE).")
    if moto_trans_field is None:
        print("[WARN] FOLLOW_MOTORCYCLE DEF not found; only the lead car will move.")

    wheel_fields: List[Tuple[object, float]] = []
    for def_name, radius in [
        ("CAR_WHEEL_FL", WHEEL_R_CAR),
        ("CAR_WHEEL_FR", WHEEL_R_CAR),
        ("CAR_WHEEL_RL", WHEEL_R_CAR),
        ("CAR_WHEEL_RR", WHEEL_R_CAR),
        ("MOTO_WHEEL_F", WHEEL_R_MOTO),
        ("MOTO_WHEEL_R", WHEEL_R_MOTO),
    ]:
        node = supervisor.getFromDef(def_name)
        wheel_fields.append((node.getField("rotation") if node else None, radius))

    # Front camera
    camera = supervisor.getDevice(CAM_NAME)
    if camera is None:
        raise RuntimeError(f"Camera device '{CAM_NAME}' not found on ROADGUARD_CAR.")
    camera.enable(timestep_ms)
    cam_w = camera.getWidth()
    cam_h = camera.getHeight()
    cam_fov = camera.getFov()

    calibration = CameraCalibration(
        width=cam_w,
        height=cam_h,
        hfov_rad=cam_fov,
        cam_x=CAM_X,
        cam_z=CAM_Z,
        pitch_rad=CAM_PITCH_RAD,
        car_front_x=CAR_FRONT_X,
    )
    detector_mode = os.environ.get("ROADGUARD_DETECTOR", DEFAULT_DETECTOR_MODE).strip().lower()
    if detector_mode == "opencv":
        detector = OpenCVPotholeDetector(calibration)
        detector_label = "OPENCV"
    else:
        detector = YOLO26ONNXPotholeDetector(calibration)
        detector_label = "YOLO26N"
    tracker = HazardTracker()
    led_mapper = LEDWarningMapper()
    rider_avoid = MotorcycleRiderAvoidance(
        led_mapper.segment_centers_y, enabled=moto_avoid_enabled
    )

    # Optional HUD Display overlay
    display = supervisor.getDevice(DISPLAY_NAME)

    # Rear LED devices (led_0 left .. led_10 right)
    leds = []
    for i in range(NUM_LEDS):
        dev = supervisor.getDevice(f"led_{i}")
        if dev is None:
            raise RuntimeError(f"LED device 'led_{i}' not found on ROADGUARD_CAR.")
        dev.set(LED_STATE_OFF)
        leds.append(dev)

    # Optional diagnostic ground-truth audit handles (NEVER passed to detector/tracker/LEDs)
    diag_gt_positions: Dict[str, Tuple[float, float, float, float]] = {}
    if diagnostic_mode:
        for def_name in DIAGNOSTIC_POTHOLE_DEFS:
            node = supervisor.getFromDef(def_name)
            if node is not None:
                t_val = node.getField("translation").getSFVec3f()
                lx, wy = DIAGNOSTIC_POTHOLE_SIZES[def_name]
                diag_gt_positions[def_name] = (t_val[0], t_val[1], lx, wy)

    print(
        f"[RoadGuard AI] Started | detector={detector_label} | step={timestep_ms}ms | "
        f"cam={cam_w}x{cam_h} fov={math.degrees(cam_fov):.1f}deg | leds={NUM_LEDS} | "
        f"speed={VEHICLE_SPEED_MPS:.1f}m/s ({VEHICLE_SPEED_MPS * 3.6:.1f}km/h) | "
        f"follow={FOLLOW_DISTANCE_M:.1f}m | diagnostic={diagnostic_mode} | loop={auto_loop}"
    )

    frame_out_dir = Path(__file__).resolve().parent / "diagnostics"
    step_idx = 0
    current_car_x = CAR_X0
    prev_led_states = [LED_STATE_OFF] * NUM_LEDS
    run_finished_logged = False
    total_cv_detections = 0
    peak_lit_leds = 0

    while supervisor.step(timestep_ms) != -1:
        sim_time_s = step_idx * dt_s

        # 1. Process the camera image rendered at `current_car_x` (avoids 1-frame pose lag)
        raw_bgra = camera.getImage()
        if raw_bgra is not None and not run_finished_logged:
            expected_bytes = cam_w * cam_h * 4
            if len(raw_bgra) == expected_bytes:
                detections, bgr, _mask, stats = detector.detect(raw_bgra)
                detected_only = [d for d in detections if d.status == "DETECTED"]
                total_cv_detections += len(detected_only)

                # 2. Odometry-referenced spatial tracking & rear LED mapping
                active_hazards = tracker.update(current_car_x, sim_time_s, detections)
                led_states = led_mapper.map_hazards(active_hazards)

                for i, state in enumerate(led_states):
                    if state != prev_led_states[i]:
                        leds[i].set(state)
                lit_count = sum(1 for s in led_states if s != LED_STATE_OFF)
                peak_lit_leds = max(peak_lit_leds, lit_count)

                # Log LED state transitions concisely
                if led_states != prev_led_states:
                    lit_indices = [i for i, s in enumerate(led_states) if s != LED_STATE_OFF]
                    color_names = {LED_STATE_AMBER: "AMBER", LED_STATE_RED: "RED"}
                    mode = color_names.get(max(led_states), "OFF")
                    print(
                        f"[t={sim_time_s:5.2f}s | car_x={current_car_x:5.2f}m] LED -> {mode:5s} "
                        f"segments={lit_indices} ({len(lit_indices)}/{NUM_LEDS}) "
                        f"active_hazards={[(h.hazard_id, f'y={h.y_est:+.2f}m', f'dia={h.diameter_est:.2f}m', f'w={h.width_est:.2f}m') for h in active_hazards]}"
                    )
                    prev_led_states = list(led_states)

                # Update reactive motorcycle rider steering strictly from live LED states
                moto_y, moto_yaw, moto_roll, moto_steer, rider_evt = rider_avoid.step(
                    led_states, dt_s
                )
                if rider_evt is not None:
                    print(
                        f"[t={sim_time_s:5.2f}s | moto_x={current_car_x - FOLLOW_DISTANCE_M:5.2f}m] "
                        f"{rider_evt}"
                    )

                # Optional ground-truth calibration audit (strictly read-only diagnostic log)
                if diagnostic_mode and detected_only and (step_idx % 10 == 0):
                    d0 = detected_only[0]
                    s_est = current_car_x + CAR_FRONT_X + d0.d_ahead_m
                    nearest_gt = min(
                        diag_gt_positions.items(),
                        key=lambda kv: abs(kv[1][0] - s_est),
                        default=None,
                    )
                    gt_note = ""
                    if nearest_gt is not None:
                        gname, (gx, gy, _glx, gwy) = nearest_gt
                        gt_note = (
                            f" | GT({gname}): dx_err={s_est - gx:+.2f}m "
                            f"dy_err={d0.y_center_m - gy:+.2f}m dw_err={d0.width_m - gwy:+.2f}m"
                        )
                    print(
                        f"[DIAGNOSTIC AUDIT - NOT USED BY LED LOGIC] t={sim_time_s:5.2f}s "
                        f"{detector_label}(d={d0.d_ahead_m:.2f}m, y={d0.y_center_m:+.2f}m, "
                        f"dia={d0.diameter_m:.2f}m, w={d0.width_m:.2f}m, conf={d0.confidence:.2f})"
                        f"{gt_note}"
                    )

                # 3. Update HUD Display overlay
                if display is not None:
                    render_cv_display(
                        display,
                        raw_bgra,
                        calibration,
                        detections,
                        active_hazards,
                        led_states,
                        current_car_x,
                        sim_time_s,
                        diagnostic_mode,
                        detector_label=detector_label,
                        rider_status=rider_avoid.last_status,
                    )

                if save_frames and (step_idx % 10 == 0):
                    save_annotated_frame(
                        frame_out_dir,
                        step_idx,
                        bgr,
                        calibration,
                        detections,
                        led_states,
                        sim_time_s,
                    )

        # 4. Advance deterministic scripted vehicle & wheel poses for next render step
        next_step = step_idx + 1
        next_travel_m = VEHICLE_SPEED_MPS * (next_step * dt_s)
        next_car_x = CAR_X0 + next_travel_m

        if next_car_x > END_CAR_X:
            if auto_loop:
                step_idx = 0
                current_car_x = CAR_X0
                tracker.reset()
                rider_avoid.reset()
                prev_led_states = [LED_STATE_OFF] * NUM_LEDS
                for dev in leds:
                    dev.set(LED_STATE_OFF)
                car_trans_field.setSFVec3f([CAR_X0, 0.0, 0.0])
                if moto_trans_field is not None:
                    moto_trans_field.setSFVec3f([CAR_X0 - FOLLOW_DISTANCE_M, 0.0, 0.0])
                if moto_rot_field is not None:
                    moto_rot_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
                if moto_lean_rot_field is not None:
                    moto_lean_rot_field.setSFRotation([1.0, 0.0, 0.0, 0.0])
                if moto_steer_rot_field is not None:
                    moto_steer_rot_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
                if cam_anchor_trans_field is not None:
                    cam_anchor_trans_field.setSFVec3f([CAR_X0 - FOLLOW_DISTANCE_M, 0.0, 0.0])
                _set_wheel_spin(wheel_fields, 0.0)
                print("[RoadGuard AI] --- Looping scenario ---")
                continue

            if not run_finished_logged:
                for dev in leds:
                    dev.set(LED_STATE_OFF)
                prev_led_states = [LED_STATE_OFF] * NUM_LEDS
                car_trans_field.setSFVec3f([END_CAR_X, 0.0, 0.0])
                if moto_trans_field is not None:
                    moto_trans_field.setSFVec3f([END_CAR_X - FOLLOW_DISTANCE_M, rider_avoid.y, 0.0])
                if moto_rot_field is not None:
                    moto_rot_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
                if moto_lean_rot_field is not None:
                    moto_lean_rot_field.setSFRotation([1.0, 0.0, 0.0, 0.0])
                if moto_steer_rot_field is not None:
                    moto_steer_rot_field.setSFRotation([0.0, 0.0, 1.0, 0.0])
                if cam_anchor_trans_field is not None:
                    cam_anchor_trans_field.setSFVec3f([END_CAR_X - FOLLOW_DISTANCE_M, 0.0, 0.0])
                _set_wheel_spin(wheel_fields, END_CAR_X - CAR_X0)
                current_car_x = END_CAR_X
                print(
                    f"[RoadGuard AI] Scenario complete at t={sim_time_s:.2f}s | "
                    f"total_cv_detections={total_cv_detections} | peak_lit_leds={peak_lit_leds} | "
                    "Use Webots Reset to replay deterministically."
                )
                run_finished_logged = True
            continue

        car_trans_field.setSFVec3f([next_car_x, 0.0, 0.0])
        if cam_anchor_trans_field is not None:
            cam_anchor_trans_field.setSFVec3f([next_car_x - FOLLOW_DISTANCE_M, 0.0, 0.0])
        if moto_trans_field is not None:
            moto_trans_field.setSFVec3f([next_car_x - FOLLOW_DISTANCE_M, rider_avoid.y, 0.0])
        if moto_rot_field is not None:
            moto_rot_field.setSFRotation([0.0, 0.0, 1.0, rider_avoid.yaw])
        if moto_lean_rot_field is not None:
            moto_lean_rot_field.setSFRotation([1.0, 0.0, 0.0, rider_avoid.roll])
        if moto_steer_rot_field is not None:
            moto_steer_rot_field.setSFRotation([0.0, 0.0, 1.0, rider_avoid.steer])
        _set_wheel_spin(wheel_fields, next_travel_m)
        current_car_x = next_car_x
        step_idx = next_step


if __name__ == "__main__":
    main()
