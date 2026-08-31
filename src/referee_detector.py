"""
Referee Detection and Gesture Recognition.
Identifies the match referee based on position (elevated next to net) 
and tracks hand gestures using skeletal ratios.
"""
import cv2
import numpy as np
from src.config import COLOR_REFEREE_BOX

class RefereeDetector:
    def __init__(self):
        self.referee_track_id = None
        self.gesture_history = []

    def identify_referee(self, tracks, court_detector):
        """
        Locates the referee by finding the player track nearest to the elevated referee stand
        (conventionally located at one of the net ends: X_m ~ 0 or X_m ~ 9.0, Y_m ~ 9.0).
        """
        if len(tracks) == 0 or court_detector is None or court_detector.homography_matrix is None:
            return None

        best_score = float('inf')
        ref_id = None

        # Referee stand is historically at (0, 9.0) or (9.0, 9.0)
        stand_positions = [(0.0, 9.0), (9.0, 9.0)]

        for track_id, track in tracks.items():
            if track.class_id != 0:  # Person class
                continue

            cx, cy = track.centroid
            court_pos = court_detector.pixel_to_court((cx, cy))
            if court_pos is None:
                continue

            # Calculate min distance to any referee stand
            for stand in stand_positions:
                dist = np.sqrt((court_pos[0] - stand[0])**2 + (court_pos[1] - stand[1])**2)
                
                # Check height bounds (referee stands are elevated, meaning their bbox is higher up)
                # In 2D, the referee is usually static and very close to the net line ends
                if dist < best_score:
                    best_score = dist
                    ref_id = track_id

        # If matching track is close enough, nominate it as referee
        if ref_id is not None and best_score < 4.0:
            self.referee_track_id = ref_id
            return ref_id
        return None

    def classify_gesture(self, landmarks):
        """
        Classifies the referee's skeletal structure into a basic officiating call.
        - "POINTING_LEFT": Right hand extended left.
        - "POINTING_RIGHT": Left hand extended right.
        - "SIGNAL_FOUL": Both hands raised above shoulder height.
        - "REST": Normal standing pose.
        """
        if not landmarks:
            return "UNKNOWN"

        required_joints = ["left_shoulder", "right_shoulder", "left_wrist", "right_wrist", "left_hip", "right_hip"]
        if not all(j in landmarks for j in required_joints):
            return "REST"

        l_sh = landmarks["left_shoulder"]
        r_sh = landmarks["right_shoulder"]
        l_wr = landmarks["left_wrist"]
        r_wr = landmarks["right_wrist"]
        
        # In screen space, smaller Y coordinate is higher up
        # Both hands high above shoulder level
        if l_wr[1] < l_sh[1] - 40 and r_wr[1] < r_sh[1] - 40:
            return "FOUL/ALERT SIGNAL"
        
        # Pointing Left (referee's left / screen's right)
        if l_wr[0] > l_sh[0] + 60 and abs(l_wr[1] - l_sh[1]) < 40:
            return "POINTING LEFT (TEAM A)"

        # Pointing Right (referee's right / screen's left)
        if r_wr[0] < r_sh[0] - 60 and abs(r_wr[1] - r_sh[1]) < 40:
            return "POINTING RIGHT (TEAM B)"

        return "MONITORING GAME"

    def draw_referee(self, frame, tracks, landmarks=None):
        """
        Special boundary drawing for the identified referee.
        """
        if self.referee_track_id is None or self.referee_track_id not in tracks:
            return frame

        track = tracks[self.referee_track_id]
        x1, y1, x2, y2 = track.bbox
        
        # Purple color for referee
        cv2.rectangle(frame, (x1, y1), (x2, y2), (155, 89, 182), 3)
        
        gesture = self.classify_gesture(landmarks)
        label = f"REFEREE - {gesture}"
        
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.55, (155, 89, 182), 2, cv2.LINE_AA)

        return frame
