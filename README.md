# AI-Based Volleyball Foul Detection System

A real-time and video-based volleyball foul detection system capable of automatically identifying fouls using computer vision, homography transformations, multi-object tracking, and pose estimation.

---

## Key Features

1. **Player Tracking**: Multi-object tracker assigning persistent IDs and computing speed metrics for players.
2. **Volleyball Trajectory Analytics**: Recognizes and maps volleyball coordinates to extract velocities and bounce coordinates.
3. **2D Court Homography**: Converts 2D pixel spaces into a top-down meter grid mapping standard boundaries, attack zones, and net lines.
4. **Pose Keypoint Extraction**: Integrates MediaPipe Pose to retrieve structural joint landmarks (ankle, wrist, knee, hip) for each tracked player.
5. **Referee Action Tracking**: Automatically identifies the game referee based on proximity to the net stand and classifies arm gestures.
6. **Automatic Foul Classifier**: Runs state machines tracking:
   - **Out of Bounds**: Ball bounce landed outside court boundaries.
   - **Double Hit**: Same player contacting the ball twice consecutively.
   - **Net Touch**: Wrist/arm crossing the net dividing boundary.
   - **Foot Fault**: Ankle crossing service lines at the moment of serving.
   - **Four Hits**: The active team contacting the ball 4 or more times during a possession.

---

## Project Structure

```
AI-Based Volleyball Foul Detection System/
│
├── data/                       # Dataset directory (YOLO Training)
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── dataset.yaml
│
├── src/                        # Core codebase
│   ├── __init__.py
│   ├── config.py               # Global parameters and styling metrics
│   ├── tracker.py              # Visual Centroid/IOU Tracker
│   ├── court_detector.py       # Court corner projection and 2D canvas generator
│   ├── player_detector.py      # YOLOv8 Person detector wrapper
│   ├── ball_detector.py        # Ball trajectory and motion tracking
│   ├── pose_estimator.py       # MediaPipe player crop pose extractor
│   ├── referee_detector.py     # Referee gesture classification
│   └── event_analyzer.py       # Foul state-machine analyzer
│
├── scripts/                    # Utilities and tests
│   ├── train_yolo.py           # Boilerplate dataset training script
│   └── test_inference.py       # Verification test suite
│
├── app.py                      # Streamlit Analytics Dashboard
├── requirements.txt            # System dependencies
└── README.md                   # Deployment guide
```

---

## Installation & Setup

### Prerequisites
- Python 3.8 to 3.11 installed.
- Highly recommended: NVIDIA GPU with CUDA support for accelerated frame processing (falls back to CPU automatically).

### Setup steps:

1. **Clone or Navigate to the Directory**:
   ```bash
   cd "c:/Users/LENOVO/OneDrive/Desktop/projects/AI FOUL DETECTION FINAL"
   ```

2. **Create a Virtual Environment** (Optional but recommended):
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Module Installations**:
   Run the unit test verification suite to ensure all mathematical spaces and detector configurations are fully integrated:
   ```bash
   python -m scripts.test_inference
   ```

---

## Running the Application Dashboard

Launch the dark-themed analytics dashboard using Streamlit:
```bash
streamlit run app.py
```

### Dashboard Usage Guide:
- **Demo Mode**: The dashboard starts in simulated rally mode by default, allowing you to instantly preview 2D court projections, skeletal estimations, trajectory overlays, and foul alerts without uploading custom footage.
- **Interactive Calibration**: Adjust the court boundaries dynamically using the sidebar coordinates sliders to align the homography transformation perfectly with your video feed.
- **Video Input**: Upload any volleyball play clip to run the live object detector.
- **Officiating Panel**: View real-time alerts and log logs listing player IDs, foul names, timestamps, and confidence percentages.

---

## Custom Model Training

To customize the YOLOv8 model for unique court configurations or specialized sports ball colors:
1. Populate `data/images/train` and `data/images/val` with your custom video frame frames.
2. Place respective YOLO label `.txt` coordinates under the `data/labels/` directories.
3. Configure `scripts/train_yolo.py` hyperparameters and run:
   ```bash
   python -m scripts.train_yolo
   ```
