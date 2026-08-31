# System Architecture: AI-Based Volleyball Foul Detection System

This document outlines the detailed system architecture, dataset conversion flow, real-time computer vision pipeline, mathematical coordinate transitions, and officiating state machines of the Volleyball Foul Detection System.

---

## 1. Architectural Flowchart

The system runs sequentially from raw dataset processing or video streams down to real-time coordinate projections and foul alerts:

```mermaid
flowchart TD
    subgraph Data & Training Phase
        D1[Raw Dataset: images + annotations.txt] --> D2[scripts/convert_volleyball_dataset.py]
        D2 -->|Generate YOLO labels| D3[data/images/ & data/labels/]
        D3 -->|Train Custom weights| D4[scripts/train_yolo.py]
        D4 -->|Exported weights: yolov8_volleyball.pt| P2
    end

    subgraph Real-Time Frame Processing Pipeline
        I1[Input Sources: Webcam / Video / Dataset Frame Sequences] --> P1[Pre-processing & Court Calibration]
        P1 -->|Define pixel-to-meter Homography| H1[court_detector.py]
        
        P1 --> P2[Player & Ball Detection: player_detector.py & ball_detector.py]
        P2 -->|BBoxes & Centroids| P3[Multi-Object Tracker: tracker.py]
        
        P3 -->|Player BBox Crops| P4[Pose Estimation: pose_estimator.py]
        P4 -->|Extract Wrist & Ankle Landmarks| E1[Event Analyzer State Machines: event_analyzer.py]
        
        P3 -->|Referee BBox Crop| P5[Referee Detection & Gestures: referee_detector.py]
        P5 -->|Analyze Arm Postures| E1
    end

    subgraph Officiating Logic & Output
        E1 -->|Rule 1: Ball Bounce outside Court Homography| O1[Foul: OUT OF BOUNDS]
        E1 -->|Rule 2: Consecutive Player Hits < 40 Frames| O2[Foul: DOUBLE HIT]
        E1 -->|Rule 3: Wrist Landmark crosses Net Plane Y=9m| O3[Foul: NET TOUCH]
        E1 -->|Rule 4: Ankle crosses Baseline on Serve contact| O4[Foul: FOOT FAULT]
        E1 -->|Rule 5: Hits per Team possession > 3| O5[Foul: FOUR HITS]
        
        O1 & O2 & O3 & O4 & O5 --> UI[app.py Streamlit Dashboard]
        P1 & P2 & P4 & P5 -->|Overlay Video frame| UI
        H1 -->|Generate 2D Top-Down Projection Canvas| UI
    end
```

---

## 2. Core Subsystems

### A. Pre-processing & Court Mapping (`src/court_detector.py`)
This layer takes four raw pixel points representing the corners of the court (manually selected via the dashboard UI or auto-calibrated) and maps them to standard 2D court coordinates (9.0m width $\times$ 18.0m length) using a Homography transform matrix $H$.
- **Pixel to Court Transform**:
  $$\begin{bmatrix} X_{\text{meter}} \\ Y_{\text{meter}} \\ 1 \end{bmatrix} \sim H \begin{bmatrix} x_{\text{pixel}} \\ y_{\text{pixel}} \\ 1 \end{bmatrix}$$
- **Court zones**: Nets are established at the midpoint $Y = 9.0\text{m}$, splitting Team A and Team B. Service baselines are set at $Y = 0\text{m}$ and $Y = 18.0\text{m}$.

### B. Player & Ball Detection (`src/player_detector.py`, `src/ball_detector.py`)
- **Player Detection**: Employs YOLOv8 class `0` (person) with a high confidence threshold ($0.35$).
- **Ball Detection**: Uses YOLOv8 class `32` (sports ball) combined with a high-speed morphological foreground differencing fallback algorithm to track fast-moving volleyballs during motion blur. Calculates vertical speed ($V_y$) to identify peaks (bounces).

### C. Multi-Object Tracker (`src/tracker.py`)
- Maintains a consistent sequence of player coordinates.
- Calculates visual Intersection over Union (IOU) and Euclidean centroid distances to assign persistent IDs (`ID_1` to `ID_12`) and filter out cross-over track switches.

### D. Pose & Action Estimator (`src/pose_estimator.py`, `src/referee_detector.py`)
- Crops player boxes and feeds them to MediaPipe Pose to retrieve 3D skeletal joint coordinates.
- Translates crop joints back to global frame coordinates:
  $$x_{\text{abs}} = x_1 + (x_{\text{lm}} \times (x_2 - x_1))$$
  $$y_{\text{abs}} = y_1 + (y_{\text{lm}} \times (y_2 - y_1))$$
- Monitors the referee's shoulder-to-wrist angles to classify officiating arm signs (e.g. `POINTING LEFT`, `POINTING RIGHT`, `FOUL/ALERT SIGNAL`).

---

## 3. Officiating & Foul Classification Rules

The **Event Analyzer** (`src/event_analyzer.py`) runs these rules frame-by-frame:

| Foul Type | Technical Logic | Primary Landmarks Used |
| :--- | :--- | :--- |
| **OUT OF BOUNDS** | Ball $V_y$ trajectory reverses (bounce) at floor level, and transformed court coordinates $(X_m, Y_m)$ sit outside $[0 \le X_m \le 9]$ or $[0 \le Y_m \le 18]$. | Ball Centroid, Court Homography |
| **DOUBLE HIT** | Same Player ID makes contact with the ball (wrist-to-ball distance $< 45\text{px}$) twice consecutively within a $40\text{ frame}$ window. | Wrists, Ball Centroid |
| **NET TOUCH** | Player wrist/elbow coordinates project inside the net plane $8.85\text{m} < Y_m < 9.15\text{m}$ during gameplay. | Wrists, Elbows |
| **FOOT FAULT** | Server foot index (ankle joint) crosses baseline ($Y_m > 0.05\text{m}$ for Team A or $Y_m < 17.95\text{m}$ for Team B) at the frame of serve contact. | Ankles, Wrists, Ball |
| **FOUR HITS** | Accumulated player contacts on one side of the net plane exceeds 3 hits before the ball crosses to the opposing side. | Wrists, Ball Centroid |

---

## 4. UI Dashboard Output
The Streamlit app (`app.py`) aggregates frame overlays, the 2D Top-Down canvas, and the Event Analyzer logs to show:
- Glowing box overlays representing players, ball trajectory vectors, and skeletons.
- A live 2D Top-Down radar map showing position layouts.
- Dynamic red foul banner alerts and a structured officiating event table listing:
  - Timestamp
  - Foul Name
  - Player ID
  - Confidence Score
