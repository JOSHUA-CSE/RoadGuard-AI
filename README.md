# RoadGuard-AI

**RoadGuard AI** is a lightweight, vision-based road hazard detection and spatial rear warning simulation built for **Webots R2025a** and **webots.cloud**. It demonstrates how a four-wheeler that safely straddles a pothole can visually detect the hazard ahead and alert a following two-wheeler rider using a segmented rear LED warning bar.

---

## Problem Statement

Four-wheelers regularly pass *over* mid-lane potholes without their tyres making contact, because the cavity sits between the left and right wheel tracks. A motorcycle or scooter following closely behind rides directly down that same center path—often with the pothole **occluded by the car ahead** until it is too late to brake or swerve safely.

## Proposed Solution

Equip the lead four-wheeler with:

1. A **front-facing monocular camera** angled downward toward the road surface ahead.
2. An **OpenCV computer-vision pipeline** that detects dark asphalt depressions strictly from camera imagery (no ground-truth shortcut).
3. A **calibrated flat-ground pinhole projection** that converts bounding-box pixel coordinates into estimated longitudinal distance, lateral offset, and physical width.
4. An **odometry-referenced hazard tracker** that latches the hazard while the car drives over it (after the front camera loses sight) and clears it only after the following motorcycle passes.
5. An **11-segment horizontal rear LED warning strip** across the back of the car that illuminates the exact segments aligned with the pothole's lateral position and width—using **Amber** for standard hazards and **Red** for wider hazards.

---

## System Architecture

```mermaid
flowchart LR
    A["Front Camera\n(640x360, BGRA)"] --> B["OpenCV Pothole Detector\n(Grayscale/HSV, Adaptive Threshold,\nMorphology, Local Contrast)"]
    B --> C["Pinhole Ground Calibration\n(d_ahead, y_center, width_m)"]
    C --> D["Odometry Hazard Tracker\n(Debounce & Hold Window)"]
    D --> E["Spatial LED Mapper\n(11 Segments, L to R)"]
    E --> F["Rear LED Strip\n(Amber / Red Warning)"]
    B --> G["Live HUD Display Overlay\n(cv_display)"]
    E --> G
```

### Key Geometric Parameters

| Parameter | Value | Notes |
| --- | --- | --- |
| Coordinate system | `ENU` (`+X` fwd, `+Y` left, `+Z` up) | Webots R2025a standard |
| Simulation step | `32 ms` (31.25 FPS) | Smooth & lightweight on iGPU / webots.cloud |
| Cruising speed | `5.0 m/s` (18 km/h) | Deterministic scripted motion |
| Following distance | `10.0 m` center-to-center | `6.85 m` bumper-to-front-wheel gap |
| Car tyre inner edges | `y = -0.67 m` (right) / `+0.67 m` (left) | `1.34 m` clear underbody corridor |
| Motorcycle path | `y = 0.00 m` | Straight lane center (no auto-avoidance) |
| Front camera mount | `(0.72, 0.00, 1.50) m`, pitch `0.24 rad` | Windshield header, `640×360`, `hFOV = 1.10 rad` |
| Rear LED strip | 11 independent `LED` nodes (`led_0`..`led_10`) | `0.15 m` pitch (`+0.75 m` left to `-0.75 m` right) |

### Test Course Potholes

Both potholes lie **strictly between the car's tyre tracks** (`[-0.67, +0.67] m`) and intersect the following motorcycle's path (`y = 0.0 m`):

| Node | World `(x, y)` | Size `(L × W)` | Tyre Clearance | Expected LED Behaviour |
| --- | --- | --- | --- | --- |
| `POTHOLE_1` | `(28.0, +0.08) m` | Cavity `~0.88 × 0.65 m` (patch `1.38 × 1.08 m`) | Right `0.43 m`, Left `0.27 m` (cavity) | **Amber**, center-left segments |
| `POTHOLE_2` | `(58.0, -0.10) m` | Cavity `~1.06 × 0.76 m` (patch `1.52 × 1.24 m`) | Right `0.19 m`, Left `0.39 m` (cavity) | **Red**, wider center-right segments |

### Camera Calibration Method

The Webots planar `Camera` uses FLU local axes (`+X` forward, `+Y` left, `+Z` up) with pixel origin at top-left (`+u` right, `+v` down). Given image dimensions `(W, H)` and horizontal field of view `fov_h`:

- Focal length (square pixels): `fx = fy = (W / 2) / tan(fov_h / 2)`
- Optical ray in camera frame for pixel `(u, v)`: `r_cam = [1, -(u - W/2) / fx, -(v - H/2) / fy]`
- Rotated into the car-local horizontal frame by nose-down pitch `θ = 0.24 rad` about `+Y`:
  - `w_x = cos(θ) * r_x + sin(θ) * r_z`
  - `w_y = r_y`
  - `w_z = -sin(θ) * r_x + cos(θ) * r_z`
- Intersected with the flat road plane `z = 0` (`w_z < 0`):
  - `t = -cam_z / w_z`
  - `x_rel = cam_x + t * w_x`, `y_rel = t * w_y`
  - `d_ahead = x_rel - CAR_FRONT_X` (`CAR_FRONT_X = 2.10 m`)

Hazard width is computed by projecting `(bbox_x, v_eval)` and `(bbox_x + bbox_w, v_eval)` onto `z = 0` at `v_eval = bbox_y + 0.55 * bbox_h` (compensating slightly for flat-patch foreshortening).

---

## Scenario Timeline (`v = 5.0 m/s`, `car_x0 = 14.0 m`, `moto_x0 = 4.0 m`)

1. **`t = 0.0 – 0.6 s`**: Motorcycle trails behind the car; `POTHOLE_1` is occluded from the rider's line of sight by the car body.
2. **`t = 0.6 – 2.3 s`**: Front camera detects `POTHOLE_1` ahead, estimates width (`~0.65 m`) and center-left offset (`~+0.08 m`), and illuminates the corresponding **Amber** rear LED segments.
3. **`t = 2.4 – 3.2 s`**: Car straddles and passes safely over `POTHOLE_1` without either tyre touching it; odometry tracking keeps the rear warning **ON**.
4. **`t = 3.2 – 4.8 s`**: `POTHOLE_1` emerges behind the car into the motorcycle rider's view while the LED warning remains lit; rider reaches `POTHOLE_1` at `t = 4.8 s`.
5. **`t = 5.1 – 6.2 s`**: `POTHOLE_1` clears behind the motorcycle; all 11 LED segments switch **OFF**.
6. **`t = 6.2 – 11.1 s`**: `POTHOLE_2` (wider, center-right) is detected, turning on a wider **Red** band of right-center LED segments until the motorcycle clears it at `t = 11.1 s`.
7. **`t = 12.0 s`**: Scenario completes cleanly and logs a summary. Press **Reset** in Webots to replay deterministically.

---

## Repository Structure

```text
RoadGuardAI/
├── README.md
├── Dockerfile
├── webots.yml
├── .gitignore
├── worlds/
│   └── roadguard.wbt
├── controllers/
│   └── roadguard_controller/
│       ├── roadguard_controller.py
│       └── requirements.txt
├── protos/
│   └── README.md
└── assets/
    ├── README.md
    ├── indian_road_asphalt.jpg
    ├── indian_road_roughness.jpg
    ├── pothole_india_1.jpg
    └── pothole_india_2.jpg
```

---

## Installation & Execution (Local — Windows 11)

### 1. Install Webots R2025a
Download and install **Webots R2025a** for Windows from [cyberbotics.com](https://cyberbotics.com/).

### 2. Install Python dependencies
Open a terminal using the **same Python interpreter configured in Webots** (`Tools → Preferences → General → Python command`):

```powershell
python -m pip install -r controllers\roadguard_controller\requirements.txt
```

### 3. Run the simulation in Webots
1. Launch Webots R2025a.
2. Open `worlds/roadguard.wbt` (`File → Open World...`).
3. Ensure the scene runs in real time from the default **rear-left chase viewpoint following the motorcycle**.
4. *(Optional)* Right-click `roadguard_car` in the Scene Tree → `Show Robot Window` / open **View → Overlays → Camera (`front_camera`)** and **Display (`cv_display`)** to inspect the raw camera feed alongside the annotated OpenCV bounding boxes and LED bar mirror.
5. Press **Play** to run the 12-second deterministic demo, and **Reset** (`Ctrl+Shift+T`) to replay.

### Optional Environment Variables

| Variable | Effect |
| --- | --- |
| `ROADGUARD_DIAGNOSTIC=1` | Prints clearly labelled ground-truth vs. CV calibration audit errors (`[DIAGNOSTIC AUDIT - NOT USED BY LED LOGIC]`). **Does not feed the detector or LED strip.** |
| `ROADGUARD_SAVE_FRAMES=1` | Writes annotated camera PNG snapshots every 10 steps to `controllers/roadguard_controller/diagnostics/`. |
| `ROADGUARD_LOOP=1` | Continuously loops the deterministic scenario instead of stopping at `t = 12.0 s`. |

Example (PowerShell before launching Webots):

```powershell
$env:ROADGUARD_DIAGNOSTIC = "1"
```

---

## Running on webots.cloud

This repository includes official `webots.cloud` configuration files at its root:

- [`Dockerfile`](Dockerfile) — builds from `cyberbotics/webots.cloud:R2025a-ubuntu22.04` using `ARG PROJECT_PATH`, copies the project into `$PROJECT_PATH`, and installs `controllers/roadguard_controller/requirements.txt`.
- [`webots.yml`](webots.yml) — sets `publish: true` and `type: demo` (supported keys per the official Webots R2025a `webots.cloud` guide).

To register the simulation after pushing your repository to GitHub (public):

1. Open [https://webots.cloud/simulation](https://webots.cloud/simulation).
2. Click **Add a new simulation**.
3. Enter the GitHub URL pointing directly to your world file on your default branch (replace `<branch>` with `master` or `main`), for example:
   ```text
   https://github.com/JOSHUA-CSE/RoadGuard-AI/blob/master/worlds/roadguard.wbt
   ```
4. Confirm registration. `webots.cloud` builds the Docker image from `Dockerfile` and streams the interactive simulation directly in the browser.

*(Optional IDE note: To enable the browser-based Eclipse Theia editor on `webots.cloud`, add `dockerCompose:theia:webots-project/controllers/roadguard_controller/` to `webots.yml` per Cyberbotics documentation.)*

---

## Simulation Limitations

- **Kinematic motion**: Vehicle positions and wheel spin use deterministic Supervisor updates instead of tire-road dynamics, suspension bounce, or braking physics.
- **Classical computer vision**: Detection relies on adaptive dark-anomaly luminance thresholding, low saturation, morphology, and local ring contrast. While genuine camera-image CV, it is sensitive to harsh localized shadows, dark wet asphalt patches, tar cracks, manhole covers, or nighttime glare.
- **Flat-ground calibration assumption**: The analytical pinhole projection assumes a flat road (`z = 0`) and constant camera pitch (`0.24 rad`). Vehicle pitch/roll from braking, bumps, or hills will introduce ranging error.
- **Flat textured potholes**: Potholes use top-down photorealistic Indian road/pothole image textures mapped onto flat `IndexedFaceSet` quads (no physical recessed mesh cavity or collision response) for cross-platform performance and zero heavy 3D assets.
- **Single-lane straight road**: No curves, multi-vehicle occlusion, dynamic lane changes, or motorcycle automatic avoidance maneuvers are included in this baseline prototype.
- **Local verification environment**: Webots R2025a, `numpy`, and `opencv-python-headless` are not yet installed in the local development environment where these files were generated; full end-to-end visual verification must be run in Webots R2025a or on `webots.cloud`.

## Future Development Stages

1. **Dynamic Vehicle Physics & Suspension**: Replace kinematic motion with Webots vehicle/wheel physics and test camera-pitch compensation using an onboard IMU.
2. **Deep-Learning Hazard Perception**: Upgrade classical thresholding to a compact neural pothole/crack detector (e.g., YOLO-Nano / MobileNet segmentation) trained on real road datasets (RDD2022, Pothole-600) with stereo or monocular depth validation.
3. **Environmental Robustness**: Add curved roads, textured asphalt PBR maps, variable lighting (dusk/overcast), cast shadows, wet puddles, and distractor objects (manholes, speed bumps, tar patches).
4. **Motorcycle Rider View & Optional Avoidance Demo**: Add a dedicated motorcycle `Robot` node with a rider helmet `Camera` and an optional closed-loop lane-offset avoidance controller.
5. **V2X & Hardware Prototyping**: Mirror the spatial LED mapping logic onto physical ESP32/WS2812B LED hardware paired with a live dashcam feed and benchmark end-to-end detection-to-illumination latency.
