"""
YOLOv8-based Player Detection Module.
Identifies human players and referees using COCO pretrained weights.
"""
import cv2
import numpy as np
from ultralytics import YOLO
from src.config import YOLO_MODEL_PATH, CONFIDENCE_THRESHOLD, CLASS_PERSON

class PlayerDetector:
    def __init__(self, model_path=None):
        path = model_path if model_path else YOLO_MODEL_PATH
        try:
            self.model = YOLO(path)
            print(f"Loaded YOLO player detector model from: {path}")
        except Exception as e:
            print(f"Error loading YOLO model: {e}. Falling back to default YOLO initialization.")
            self.model = None

    def detect(self, frame, conf_threshold=None):
        """
        Run YOLOv8 inference to locate humans/players.
        Returns a list of dicts: [{'bbox': [x1, y1, x2, y2], 'centroid': (cx, cy), 'confidence': float, 'class_id': 0, 'action': str}]
        """
        if self.model is None:
            return []

        # Check if this is the custom volleyball action model (7 classes)
        is_custom = False
        if hasattr(self.model, 'names') and self.model.names and len(self.model.names) == 7:
            is_custom = True

        results = self.model(frame, verbose=False)[0]
        detections = []
        
        # Use provided conf_threshold, or default to CONFIDENCE_THRESHOLD config
        threshold = conf_threshold if conf_threshold is not None else CONFIDENCE_THRESHOLD

        for box in results.boxes:
            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())

            is_player = False
            action_name = "standing"

            if is_custom:
                # Volleyball Activity Dataset has 7 classes (0-6) representing player actions
                if 0 <= class_id < 7 and confidence >= threshold:
                    is_player = True
                    action_name = self.model.names[class_id]
            else:
                # Standard COCO model has class 0 for person
                if class_id == CLASS_PERSON and confidence >= threshold:
                    is_player = True

            if is_player:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "centroid": (cx, cy),
                    "confidence": confidence,
                    "class_id": CLASS_PERSON,  # Always map to CLASS_PERSON for tracker compatibility
                    "action": action_name
                })

        return detections

    def draw_detections(self, frame, tracks, referee_track_id=None):
        """
        Draw tracked bounding boxes, IDs, actions, and centroids onto the frame.
        """
        for track_id, track in tracks.items():
            if track.class_id != CLASS_PERSON:
                continue
            if referee_track_id is not None and track_id == referee_track_id:
                continue

            x1, y1, x2, y2 = track.bbox
            # Deep orange box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 104, 65), 2)
            
            # Text tag
            action_label = f" ({track.action})" if hasattr(track, 'action') else ""
            label = f"Player {track_id}{action_label}"
            cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.5, (255, 255, 255), 2, cv2.LINE_AA)

            # Draw trace trail
            if len(track.history) > 1:
                for i in range(1, len(track.history)):
                    cv2.line(frame, track.history[i-1], track.history[i], (230, 126, 34), 2)
                    
        return frame
