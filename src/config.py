"""
Global configurations and constants for the Volleyball Foul Detection System.
"""
import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# YOLO Configs
CUSTOM_YOLO_MODEL_PATH = os.path.join(MODEL_DIR, "yolov8_volleyball.pt")
# If custom model weights exist, use them, otherwise default to coco yolov8n.pt
YOLO_MODEL_PATH = CUSTOM_YOLO_MODEL_PATH if os.path.exists(CUSTOM_YOLO_MODEL_PATH) else os.path.join(BASE_DIR, "yolov8n.pt")
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45

# Class indices for custom volleyball activity dataset
VOLLEYBALL_CLASSES = ['Defense-Move', 'attack', 'block', 'reception', 'service', 'setting', 'stand']

# Class indices for pretrained COCO model
CLASS_PERSON = 0
CLASS_SPORTS_BALL = 32

# MediaPipe Configs
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Court Specifications (Standard dimensions in meters)
COURT_WIDTH = 9.0  # Full width is 9m
COURT_LENGTH = 18.0  # Full length is 18m
NET_HEIGHT = 2.43  # Standard men's net height

# Colors for overlays (BGR format)
COLOR_PLAYER_BOX = (255, 140, 0)      # Deep Orange
COLOR_BALL = (0, 255, 255)            # Yellow/Cyan glow
COLOR_COURT_IN = (46, 204, 113)       # Emerald Green
COLOR_COURT_OUT = (231, 76, 60)       # Alizarin Red
COLOR_NET = (155, 89, 182)            # Amethyst Purple
COLOR_FOUL_ALERT = (52, 152, 219)     # Bright Blue
COLOR_TEXT = (255, 255, 255)          # White
COLOR_POSE_LANDMARK = (241, 196, 15)  # Sun Flower Yellow
COLOR_POSE_CONNECTION = (230, 126, 34)# Carrot Orange
COLOR_REFEREE_BOX = (149, 165, 166)   # Asbestos Gray

# Tracking constraints
TRACKER_MAX_DISAPPEARED = 15
TRACKER_MAX_DISTANCE = 80.0  # Max pixel distance for assignment

# Physics thresholds
BALL_BOUNCE_SPEED_DROP = 0.6  # Ratio of speed reduction to trigger bounce
BALL_GRAVITY_ACCEL = 9.81     # m/s^2 for trajectory checking
FPS = 30                      # Fallback FPS if not specified
