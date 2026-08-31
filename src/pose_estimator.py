"""
Player Skeleton and Pose Estimation.
Integrates MediaPipe Pose to estimate wrist, ankle, elbow, and knee joints for each player box.
"""
import cv2
import mediapipe as mp
import numpy as np
from src.config import COLOR_POSE_LANDMARK, COLOR_POSE_CONNECTION

class PoseEstimator:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils

    def estimate_player_pose(self, frame, bbox):
        """
        Crop player bbox, estimate pose, and map normalized landmarks back to original frame coordinates.
        bbox: [x1, y1, x2, y2]
        Returns a dict of landmark_name -> (x_abs, y_abs)
        """
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        
        # Guard bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return {}

        crop = frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        results = self.pose.process(crop_rgb)

        landmarks = {}
        confidences = {}
        if results.pose_landmarks:
            for idx, lm in enumerate(results.pose_landmarks.landmark):
                # We map normalized crop coordinates back to full-frame coordinates
                abs_x = int(x1 + lm.x * (x2 - x1))
                abs_y = int(y1 + lm.y * (y2 - y1))
                
                # Check confidence threshold
                if lm.visibility > 0.45:
                    landmarks[idx] = (abs_x, abs_y)
                    confidences[idx] = lm.visibility

        # Standard MediaPipe Keypoint Mappings:
        # Left Wrist: 15, Right Wrist: 16
        # Left Ankle: 27, Right Ankle: 28
        # Left Knee: 25, Right Knee: 26
        # Left Elbow: 13, Right Elbow: 14
        # Left Shoulder: 11, Right Shoulder: 12
        # Left Hip: 23, Right Hip: 24
        
        mapped_landmarks = {}
        landmark_map = {
            "left_shoulder": 11, "right_shoulder": 12,
            "left_elbow": 13, "right_elbow": 14,
            "left_wrist": 15, "right_wrist": 16,
            "left_hip": 23, "right_hip": 24,
            "left_knee": 25, "right_knee": 26,
            "left_ankle": 27, "right_ankle": 28
        }
        
        for name, key in landmark_map.items():
            if key in landmarks:
                mapped_landmarks[name] = landmarks[key]
                mapped_landmarks[name + "_confidence"] = confidences[key]

        return mapped_landmarks

    def draw_skeleton(self, frame, landmarks, color_connection=None, color_landmark=None):
        """
        Draw lines and circles representing the player's skeleton joints.
        """
        if not landmarks:
            return frame

        color_conn = color_connection if color_connection is not None else COLOR_POSE_CONNECTION
        color_lm = color_landmark if color_landmark is not None else COLOR_POSE_LANDMARK

        # Connections list: list of tuples (pt1_name, pt2_name)
        connections = [
            ("left_shoulder", "right_shoulder"),
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            ("left_shoulder", "left_hip"),
            ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"),
            ("left_hip", "left_knee"),
            ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"),
            ("right_knee", "right_ankle")
        ]

        # Draw connection lines
        for start, end in connections:
            if start in landmarks and end in landmarks:
                # Ensure they are valid tuples
                if isinstance(landmarks[start], tuple) and isinstance(landmarks[end], tuple):
                    cv2.line(frame, landmarks[start], landmarks[end], color_conn, 2)

        # Draw joint circles
        for name, pt in landmarks.items():
            if isinstance(pt, tuple):
                cv2.circle(frame, pt, 4, color_lm, -1)

        return frame
