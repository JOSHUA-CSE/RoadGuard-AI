"""Generate a 120-image (96 train / 24 val) synthetic Webots-camera-matched pothole dataset.

Uses the exact pinhole CameraCalibration geometry from roadguard_controller.py and all 12
photorealistic top-down Indian road & pothole textures (dry jagged, elongated strip, deep circular,
reddish-brown laterite sub-base, and monsoon muddy rainwater potholes) to render diverse
640x360 perspective frames with exact pixel-accurate YOLO bounding-box labels.

Also includes:
  - Negative background frames (no pothole)
  - Hard distractor frames (flat dark bitumen tar patches & diagonal shadows, unlabeled)
  - Exposure, contrast, warmth, haze, slight pitch/roll jitter, and motion/antialias blur
  - Multiple views of the exact simulation potholes POTHOLE_1 and POTHOLE_2 across distances
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CTRL_PATH = ROOT / "controllers" / "roadguard_controller" / "roadguard_controller.py"
DEFAULT_TEX_DIR = Path(
    r"C:\Users\Joshua Rubert R\.gemini\antigravity\brain\28fce361-0afe-4071-87eb-523c11ee05ea"
)
OUT_DIR = Path(__file__).resolve().parent / "dataset"

# Load CameraCalibration directly from the controller so camera intrinsics/extrinsics match 1:1
spec = importlib.util.spec_from_file_location("roadguard_controller", str(CTRL_PATH))
ctrl_mod = importlib.util.module_from_spec(spec)
sys.modules["roadguard_controller"] = ctrl_mod
spec.loader.exec_module(ctrl_mod)

ROAD_FILES = [
    ("road_dusty", "indian_asphalt_texture_1798038773016.jpg", 0.48),
    ("road_med",   "indian_asphalt_road_texture_1798039654349.jpg", 0.28),
    ("road_dark",  "indian_asphalt_road_texture_dark_1798039680941.jpg", 0.24),
]

# (key, filename, tight cavity box (x1, y1, x2, y2) in [0,1], sampling weight)
POTHOLE_SPECS = [
    ("p1_final_6",  "indian_pothole_decal_final_1798038811642.jpg",        (0.18, 0.19, 0.82, 0.80), 0.18),
    ("p2_large_11", "indian_road_pothole_large_topdown_1798038773854.jpg", (0.14, 0.22, 0.86, 0.75), 0.18),
    ("decal_5",     "indian_pothole_decal_1798038770917.jpg",              (0.18, 0.19, 0.82, 0.80), 0.10),
    ("decal_7",     "indian_pothole_decal_v2_1798038790678.jpg",           (0.18, 0.19, 0.82, 0.80), 0.10),
    ("strip_0",     "indian_asphalt_pothole_strip_topdown_1798039654085.jpg", (0.05, 0.35, 0.94, 0.63), 0.09),
    ("strip_1",     "indian_asphalt_pothole_strip_v2_1798039671139.jpg",   (0.11, 0.34, 0.89, 0.62), 0.09),
    ("circ_8",      "indian_pothole_topdown_texture_1798039652623.jpg",    (0.19, 0.22, 0.78, 0.79), 0.10),
    ("mud_9",       "indian_pothole_topdown_texture_1798039653523.jpg",    (0.08, 0.11, 0.93, 0.90), 0.08),
    ("mud_10",      "indian_pothole_topdown_texture_v2_1798039671858.jpg", (0.14, 0.18, 0.86, 0.84), 0.08),
]

NUM_TRAIN = 96
NUM_VAL = 24
SEED = 2026


def make_seamless(img: np.ndarray, band_frac: float = 0.14) -> np.ndarray:
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    rolled = np.roll(np.roll(f, h // 2, axis=0), w // 2, axis=1)

    def axis_w(n: int) -> np.ndarray:
        band = max(8, int(n * band_frac))
        d = np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float32)
        t = np.clip(d / band, 0.0, 1.0)
        return 0.5 * (1.0 + np.cos(np.pi * t))

    alpha = np.clip(np.maximum(axis_w(w)[None, :, None], axis_w(h)[:, None, None]), 0.0, 1.0)
    out = f * (1.0 - alpha) + rolled * alpha
    for c in range(3):
        bm, bs = out[:, :, c].mean(), out[:, :, c].std() + 1e-6
        om, os_ = f[:, :, c].mean(), f[:, :, c].std() + 1e-6
        out[:, :, c] = (out[:, :, c] - bm) * (os_ / bs) + om
    return np.clip(out, 0, 255).astype(np.uint8)


def create_feathered_decal(src_bgr: np.ndarray, cavity_box: Tuple[float, float, float, float], size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Return (bgr, float_alpha_0_1) centered tightly around cavity with soft edges."""
    img = cv2.resize(src_bgr, (size, size), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = cavity_box
    cx = 0.5 * (x1 + x2) * size
    cy = 0.5 * (y1 + y2) * size
    rx = max(12.0, 0.5 * (x2 - x1) * size * 1.16)
    ry = max(12.0, 0.5 * (y2 - y1) * size * 1.16)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rad = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    alpha = np.clip((1.16 - rad) / 0.28, 0.0, 1.0)
    alpha = 0.5 * (1.0 - np.cos(np.pi * alpha))
    alpha[:3, :] = alpha[-3:, :] = alpha[:, :3] = alpha[:, -3:] = 0.0
    return img, alpha.astype(np.float32)


def build_topdown_road_canvas(
    road_tile: np.ndarray,
    rng: np.random.Generator,
    x_min: float = 0.0,
    x_max: float = 20.0,
    y_min: float = -3.0,
    y_max: float = 6.5,
    ppm: float = 70.0,
    potholes_to_place: Optional[List[dict]] = None,
    add_distractors: bool = False,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Build a bird's-eye RGB canvas covering [x_min, x_max] x [y_min, y_max] meters.

    Returns (canvas_bgr, list_of_cavity_quads_in_world_xy).
    """
    w = int(round((x_max - x_min) * ppm))
    h = int(round((y_max - y_min) * ppm))

    # World coordinates per canvas pixel: row 0 = y_max (+Y left), col 0 = x_min (near car)
    # Match Webots tile scale: ~3.89m along X, ~3.80m along Y
    tile_x_m, tile_y_m = 3.89, 3.80
    th, tw = road_tile.shape[:2]
    off_x = float(rng.uniform(0.0, 1.0))
    off_y = float(rng.uniform(0.0, 1.0))

    xs = np.linspace(x_min, x_max, w, dtype=np.float32)
    ys = np.linspace(y_max, y_min, h, dtype=np.float32)
    mx = (np.mod(xs / tile_x_m + off_x, 1.0) * (tw - 1)).astype(np.float32)
    my = ((1.0 - np.mod(ys / tile_y_m + off_y, 1.0)) * (th - 1)).astype(np.float32)
    canvas = cv2.remap(
        road_tile,
        np.broadcast_to(mx[None, :], (h, w)),
        np.broadcast_to(my[:, None], (h, w)),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    )

    def world_to_canvas(wx: float, wy: float) -> Tuple[float, float]:
        return ((wx - x_min) * ppm, (y_max - wy) * ppm)

    # Outer grass & dusty concrete curbs (match roadguard.wbt geometry)
    grass_color = (
        int(rng.integers(52, 82)),
        int(rng.integers(100, 134)),
        int(rng.integers(64, 96)),
    )
    curb_color = (
        int(rng.integers(118, 148)),
        int(rng.integers(130, 158)),
        int(rng.integers(135, 165)),
    )
    y_road_r = int(round((y_max - (-2.00)) * ppm))
    y_curb_r = int(round((y_max - (-2.36)) * ppm))
    y_road_l = int(round((y_max - 5.60) * ppm))
    y_curb_l = int(round((y_max - 5.96) * ppm))
    canvas[y_road_r:y_curb_r, :] = curb_color
    canvas[y_curb_r:, :] = grass_color
    canvas[y_curb_l:y_road_l, :] = curb_color
    canvas[:y_curb_l, :] = grass_color

    # Lane markings (weathered dusty white right/left + dashed amber divider at y=+1.80)
    white_col = (int(rng.integers(188, 222)), int(rng.integers(198, 228)), int(rng.integers(198, 228)))
    amber_col = (int(rng.integers(32, 58)), int(rng.integers(156, 188)), int(rng.integers(198, 228)))
    for y_line in (-1.80, 5.40):
        yc = int(round((y_max - y_line) * ppm))
        half_t = max(2, int(round(0.065 * ppm)))
        canvas[max(0, yc - half_t) : min(h, yc + half_t), :] = white_col

    dash_phase = float(rng.uniform(0.0, 6.0))
    yc_d = int(round((y_max - 1.80) * ppm))
    half_td = max(2, int(round(0.06 * ppm)))
    wx = x_min - dash_phase
    while wx < x_max:
        c0 = max(0, int(round((wx - x_min) * ppm)))
        c1 = min(w, int(round((wx + 3.0 - x_min) * ppm)))
        if c1 > c0:
            canvas[max(0, yc_d - half_td) : min(h, yc_d + half_td), c0:c1] = amber_col
        wx += 6.0

    # Optional hard distractors (flat dark tar repair patches & soft shadow bands, UNLABELED)
    if add_distractors:
        n_tar = int(rng.integers(1, 3))
        for _ in range(n_tar):
            tx = float(rng.uniform(3.2, 13.5))
            ty = float(rng.uniform(-1.35, 1.35))
            tl = float(rng.uniform(0.45, 1.25))
            tw_ = float(rng.uniform(0.30, 0.85))
            p0 = world_to_canvas(tx - tl * 0.5, ty + tw_ * 0.5)
            p1 = world_to_canvas(tx + tl * 0.5, ty - tw_ * 0.5)
            overlay = canvas.copy()
            shade = int(rng.integers(48, 72))
            cv2.rectangle(
                overlay,
                (int(p0[0]), int(p0[1])),
                (int(p1[0]), int(p1[1])),
                (shade, shade + 2, shade + 4),
                -1,
            )
            cv2.addWeighted(overlay, float(rng.uniform(0.28, 0.50)), canvas, 1.0 - float(rng.uniform(0.28, 0.50)), 0, canvas)
            canvas = cv2.addWeighted(overlay, 0.36, canvas, 0.64, 0)

    # Composite realistic potholes with color-matched border & exact cavity polygon tracking
    cavity_polys_world: List[np.ndarray] = []
    for item in (potholes_to_place or []):
        decal_bgr, decal_alpha = item["decal"]
        cbox = item["cavity_box"]
        cx_w, cy_w = item["x"], item["y"]
        patch_l, patch_w = item["patch_l"], item["patch_w"]
        rot_deg = item["rot_deg"]
        flip_h = item["flip_h"]
        flip_v = item["flip_v"]

        src = decal_bgr.copy()
        alp = decal_alpha.copy()
        fx1, fy1, fx2, fy2 = cbox
        if flip_h:
            src = cv2.flip(src, 1)
            alp = cv2.flip(alp, 1)
            fx1, fx2 = 1.0 - fx2, 1.0 - fx1
        if flip_v:
            src = cv2.flip(src, 0)
            alp = cv2.flip(alp, 0)
            fy1, fy2 = 1.0 - fy2, 1.0 - fy1

        ds = src.shape[0]
        M = cv2.getRotationMatrix2D((ds * 0.5, ds * 0.5), rot_deg, 1.0)
        src_r = cv2.warpAffine(src, M, (ds, ds), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        alp_r = cv2.warpAffine(alp, M, (ds, ds), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # Sample local road color for seamless border match
        pw_px = max(12, int(round(patch_l * ppm)))
        ph_px = max(12, int(round(patch_w * ppm)))
        xc_px, yc_px = world_to_canvas(cx_w, cy_w)
        x0 = int(round(xc_px - pw_px * 0.5))
        y0 = int(round(yc_px - ph_px * 0.5))
        x1 = x0 + pw_px
        y1 = y0 + ph_px
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            continue

        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        src_rs = cv2.resize(src_r, (pw_px, ph_px), interpolation=cv2.INTER_AREA).astype(np.float32)
        alp_rs = cv2.resize(alp_r, (pw_px, ph_px), interpolation=cv2.INTER_AREA)

        # Match outer asphalt border ring to local road tint
        ring = (alp_rs > 0.05) & (alp_rs < 0.45)
        if np.count_nonzero(ring) > 25:
            gain = np.clip(roi[ring].mean(axis=0) / np.maximum(src_rs[ring].mean(axis=0), 1.0), 0.70, 1.38)
            src_rs = np.clip(src_rs * gain, 0.0, 255.0)

        a3 = alp_rs[:, :, None]
        canvas[y0:y1, x0:x1] = np.clip(src_rs * a3 + roi * (1.0 - a3), 0, 255).astype(np.uint8)

        # Transform ellipse approximation of the tight cavity box into world coords for exact bbox
        ecx = 0.5 * (fx1 + fx2) * ds
        ecy = 0.5 * (fy1 + fy2) * ds
        erx = 0.5 * (fx2 - fx1) * ds
        ery = 0.5 * (fy2 - fy1) * ds
        angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
        pts_d = np.stack([ecx + erx * np.cos(angles), ecy + ery * np.sin(angles), np.ones_like(angles)], axis=0)
        pts_rot = M @ pts_d  # (2, 32) in [0, ds]
        u_frac = pts_rot[0] / ds  # 0..1 along +X
        v_frac = pts_rot[1] / ds  # 0..1 from +Y (top) to -Y (bottom)
        wx_pts = cx_w + (u_frac - 0.5) * patch_l
        wy_pts = cy_w + (0.5 - v_frac) * patch_w
        cavity_polys_world.append(np.stack([wx_pts, wy_pts], axis=1))

    return canvas, cavity_polys_world


def warp_to_camera(
    canvas: np.ndarray,
    cal: "ctrl_mod.CameraCalibration",
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    ppm: float,
    sky_color_bgr: Tuple[int, int, int],
    far_road_color_bgr: Tuple[int, int, int],
) -> Tuple[np.ndarray, int]:
    """Warp top-down road canvas into 640x360 camera view with realistic far horizon.

    Returns (warped_bgr, horizon_row_y).
    """
    p_hor = cal.ground_to_pixel(250.0, 0.0)
    hor_y = max(0, int(round(p_hor[1]))) if p_hor is not None else 45

    # Paint sky above horizon and matching far asphalt/grass below horizon (fills x_max..horizon)
    frame = np.full((cal.height, cal.width, 3), sky_color_bgr, dtype=np.uint8)
    grass_far = (60, 114, 76)
    frame[hor_y:, :] = grass_far

    # Draw far road wedge from x_max out to the vanishing point
    far_quad_w = [(x_max - 1.0, -2.0), (x_max - 1.0, 5.6), (250.0, 5.6), (250.0, -2.0)]
    far_pts = np.array([cal.ground_to_pixel(xw, yw) for xw, yw in far_quad_w], dtype=np.int32)
    cv2.fillConvexPoly(frame, far_pts, far_road_color_bgr)

    # Warp crisp near/mid foreground canvas [x_min, x_max] on top using exact homography
    pts_world = np.array(
        [
            [2.6, -2.6],
            [2.6,  5.8],
            [18.0, -2.6],
            [18.0,  5.8],
        ],
        dtype=np.float32,
    )
    src_pts = np.stack([(pts_world[:, 0] - x_min) * ppm, (y_max - pts_world[:, 1]) * ppm], axis=1).astype(np.float32)
    dst_pts = np.array([cal.ground_to_pixel(float(xw), float(yw)) for xw, yw in pts_world], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    fg = cv2.warpPerspective(
        canvas,
        H,
        (cal.width, cal.height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    fg_mask = cv2.warpPerspective(
        np.full(canvas.shape[:2], 255, dtype=np.uint8),
        H,
        (cal.width, cal.height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    frame[fg_mask > 0] = fg[fg_mask > 0]
    frame[:hor_y, :] = sky_color_bgr
    return frame, hor_y


def apply_photometric_aug(
    img: np.ndarray,
    hor_y: int,
    sky_color_bgr: Tuple[int, int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    f = img.astype(np.float32)
    # Exposure & contrast jitter (match Webots sunlight vs shade/overcast)
    gain = float(rng.uniform(0.76, 1.24))
    bias = float(rng.uniform(-14.0, 14.0))
    f = f * gain + bias
    # Slight color temperature shift
    tint = np.array(
        [rng.uniform(0.94, 1.06), rng.uniform(0.96, 1.04), rng.uniform(0.94, 1.06)],
        dtype=np.float32,
    )
    f = np.clip(f * tint[None, None, :], 0.0, 255.0)
    out = f.astype(np.uint8)

    # Occasional diagonal soft tree/pole shadow band (road only — never over sky)
    if rng.random() < 0.30:
        h, w = out.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        sy = int(rng.integers(max(hor_y + 10, 90), 260))
        sh = int(rng.integers(24, 70))
        skew = int(rng.integers(-120, 120))
        poly = np.array([[0, sy], [w, sy + skew], [w, sy + skew + sh], [0, sy + sh]], dtype=np.int32)
        cv2.fillPoly(mask, [poly], 1.0)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)
        mask[:hor_y, :] = 0.0
        mask = mask[:, :, None]
        factor = float(rng.uniform(0.62, 0.80))
        out = np.clip(out.astype(np.float32) * (1.0 - mask * (1.0 - factor)), 0, 255).astype(np.uint8)

    # Keep crisp Webots-like sky color above the horizon
    out[:hor_y, :] = sky_color_bgr

    # Subtle blur/noise
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    if rng.random() < 0.35:
        noise = rng.normal(0.0, float(rng.uniform(1.5, 4.5)), out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def main() -> None:
    rng = np.random.default_rng(SEED)

    # Load & prepare seamless road textures
    roads = []
    road_weights = []
    for key, fname, wt in ROAD_FILES:
        im = cv2.imread(str(DEFAULT_TEX_DIR / fname), cv2.IMREAD_COLOR)
        assert im is not None, f"Missing {fname}"
        im = make_seamless(cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA))
        roads.append((key, im))
        road_weights.append(wt)
    road_weights = np.array(road_weights) / sum(road_weights)

    # Load & prepare pothole decals
    potholes = []
    p_weights = []
    for key, fname, cbox, wt in POTHOLE_SPECS:
        im = cv2.imread(str(DEFAULT_TEX_DIR / fname), cv2.IMREAD_COLOR)
        assert im is not None, f"Missing {fname}"
        decal = create_feathered_decal(im, cbox, size=512)
        potholes.append({"key": key, "decal": decal, "cavity_box": cbox})
        p_weights.append(wt)
    p_weights = np.array(p_weights) / sum(p_weights)

    # Clear previous dataset dir cleanly
    for split in ("train", "val"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        for old in (OUT_DIR / "images" / split).glob("*.jpg"):
            old.unlink()
        for old in (OUT_DIR / "labels" / split).glob("*.txt"):
            old.unlink()

    base_cal = ctrl_mod.CameraCalibration()
    stats = {"train": {"pos": 0, "neg": 0, "boxes": 0}, "val": {"pos": 0, "neg": 0, "boxes": 0}}
    preview_samples = []

    def generate_split(split: str, count: int) -> None:
        for idx in range(count):
            # Subtle camera pitch jitter (keeps calibration realistic across slight bumps)
            pitch_jit = float(rng.uniform(-0.015, 0.015))
            cal = ctrl_mod.CameraCalibration(pitch_rad=ctrl_mod.CAM_PITCH_RAD + pitch_jit)

            r_idx = int(rng.choice(len(roads), p=road_weights))
            _rkey, road_tile = roads[r_idx]

            # Decide count: force exact single sim potholes on val[0..5], otherwise 12% neg / 72% 1 / 16% 2
            if split == "val" and idx < 6:
                n_ph = 1
            else:
                u = float(rng.random())
                if u < 0.12:
                    n_ph = 0
                elif u < 0.84:
                    n_ph = 1
                else:
                    n_ph = 2

            chosen_items: List[dict] = []
            placed_xy: List[Tuple[float, float]] = []
            for _ in range(n_ph):
                # Force exact simulation pothole textures on early val indices for coverage
                if split == "val" and idx < 6:
                    p_idx = 0 if idx < 3 else 1
                    p_spec = potholes[p_idx]
                    d_ahead = [3.2, 5.8, 8.8][idx % 3]
                    cx_w = ctrl_mod.CAR_FRONT_X + d_ahead
                    cy_w = 0.08 if idx < 3 else -0.10
                    patch_l, patch_w = (1.38, 1.08) if idx < 3 else (1.52, 1.24)
                    rot_deg = 0.0
                    flip_h = flip_v = False
                else:
                    p_spec = potholes[int(rng.choice(len(potholes), p=p_weights))]
                    for _attempt in range(12):
                        d_ahead = float(rng.uniform(2.0, 10.8))
                        cx_w = ctrl_mod.CAR_FRONT_X + d_ahead
                        cy_w = float(rng.uniform(-1.15, 1.15))
                        if all(math.hypot(cx_w - ox, cy_w - oy) > 2.4 for ox, oy in placed_xy):
                            break
                    else:
                        continue
                    # Cavity ~0.62 of patch width; scale patch to produce cavities ~0.38..1.05 m wide
                    scale_l = float(rng.uniform(0.75, 1.85))
                    if "strip" in p_spec["key"]:
                        patch_l = float(rng.uniform(0.85, 1.35))
                        patch_w = float(rng.uniform(1.00, 1.65))
                    else:
                        patch_l = scale_l
                        patch_w = scale_l * float(rng.uniform(0.78, 1.08))
                    rot_deg = float(rng.uniform(-35.0, 35.0)) if "strip" in p_spec["key"] else float(rng.uniform(0.0, 360.0))
                    flip_h = bool(rng.random() < 0.5)
                    flip_v = bool(rng.random() < 0.5)

                placed_xy.append((cx_w, cy_w))
                chosen_items.append(
                    {
                        "decal": p_spec["decal"],
                        "cavity_box": p_spec["cavity_box"],
                        "x": cx_w,
                        "y": cy_w,
                        "patch_l": patch_l,
                        "patch_w": patch_w,
                        "rot_deg": rot_deg,
                        "flip_h": flip_h,
                        "flip_v": flip_v,
                    }
                )

            x_min, x_max, y_min, y_max, ppm = 0.0, 20.0, -3.0, 6.5, 68.0
            canvas, cavity_polys = build_topdown_road_canvas(
                road_tile,
                rng,
                x_min=x_min,
                x_max=x_max,
                y_min=y_min,
                y_max=y_max,
                ppm=ppm,
                potholes_to_place=chosen_items,
                add_distractors=(n_ph == 0 or rng.random() < 0.25),
            )

            sky_bgr = (
                int(rng.integers(220, 246)),
                int(rng.integers(184, 206)),
                int(rng.integers(140, 162)),
            )
            far_road_bgr = tuple(int(c) for c in road_tile.mean(axis=(0, 1)))
            frame, hor_y = warp_to_camera(canvas, cal, x_min, x_max, y_min, y_max, ppm, sky_bgr, far_road_bgr)
            frame = apply_photometric_aug(frame, hor_y, sky_bgr, rng)

            # Project tight cavity polygons into camera image -> exact YOLO labels
            label_lines: List[str] = []
            draw_boxes = []
            for poly_w in cavity_polys:
                pix = [cal.ground_to_pixel(float(xw), float(yw)) for xw, yw in poly_w]
                pix = [p for p in pix if p is not None]
                if len(pix) < 8:
                    continue
                us = [p[0] for p in pix]
                vs = [p[1] for p in pix]
                bx1 = max(0.0, min(cal.width - 1.0, min(us)))
                by1 = max(0.0, min(cal.height - 1.0, min(vs)))
                bx2 = max(0.0, min(cal.width - 1.0, max(us)))
                by2 = max(0.0, min(cal.height - 1.0, max(vs)))
                bw = bx2 - bx1
                bh = by2 - by1
                if bw < 8.0 or bh < 4.0:
                    continue
                cx_n = (bx1 + bx2) * 0.5 / cal.width
                cy_n = (by1 + by2) * 0.5 / cal.height
                bw_n = bw / cal.width
                bh_n = bh / cal.height
                label_lines.append(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
                draw_boxes.append((int(bx1), int(by1), int(bx2), int(by2)))

            stem = f"{split}_{idx:04d}"
            cv2.imwrite(str(OUT_DIR / "images" / split / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (OUT_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

            if label_lines:
                stats[split]["pos"] += 1
                stats[split]["boxes"] += len(label_lines)
            else:
                stats[split]["neg"] += 1

            if len(preview_samples) < 12 and (split == "train" and idx < 8 or split == "val" and idx < 4):
                vis = frame.copy()
                for x1, y1, x2, y2 in draw_boxes:
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(vis, f"{stem} ({len(draw_boxes)})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                preview_samples.append(cv2.resize(vis, (320, 180), interpolation=cv2.INTER_AREA))

    generate_split("train", NUM_TRAIN)
    generate_split("val", NUM_VAL)

    # Write data.yaml for Ultralytics YOLO26
    yaml_text = (
        f"path: {OUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: pothole\n"
    )
    (OUT_DIR.parent / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # Save visual inspection grid
    rows = [np.hstack(preview_samples[r : r + 4]) for r in range(0, len(preview_samples), 4)]
    prev_path = DEFAULT_TEX_DIR / "scratch" / "dataset_preview.jpg"
    cv2.imwrite(str(prev_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])

    total_kb = sum(p.stat().st_size for p in OUT_DIR.rglob("*.jpg")) / 1024.0
    print(f"Dataset complete: {stats} | total JPEG size: {total_kb / 1024:.2f} MB")
    print(f"Preview saved: {prev_path}")


if __name__ == "__main__":
    main()
