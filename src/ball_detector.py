"""
Volleyball Detection and Trajectory Estimation.
Utilizes YOLOv8 (class 32 - sports ball) with a Kalman Filter, motion/geometric validation,
and physical speed limits to calculate reliable speed, direction, and bounce locations.
"""
import os
import cv2
import numpy as np
from ultralytics import YOLO
from src.config import BASE_DIR, CLASS_SPORTS_BALL

class BallKalmanFilter:
    """
    2D Kalman Filter tracking the state vector [x, y, vx, vy]^T.
    """
    def __init__(self, init_pos, dt=1.0/30.0):
        # State vector: [x, y, vx, vy]^T
        self.state = np.array([init_pos[0], init_pos[1], 0.0, 0.0], dtype=np.float32)
        
        # State Transition Matrix (Constant Velocity Model)
        self.F = np.array([
            [1.0, 0.0, dt,  0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=np.float32)
        
        # Measurement Matrix (We measure position [x, y]^T)
        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0]
        ], dtype=np.float32)
        
        # Process Noise Covariance
        self.Q = np.array([
            [1e-2, 0.0,  0.0,  0.0],
            [0.0,  1e-2, 0.0,  0.0],
            [0.0,  0.0,  1e-1, 0.0],
            [0.0,  0.0,  0.0,  1e-1]
        ], dtype=np.float32) * 5.0
        
        # Measurement Noise Covariance
        self.R = np.array([
            [2.0, 0.0],
            [0.0, 2.0]
        ], dtype=np.float32)
        
        # Error Covariance
        self.P = np.eye(4, dtype=np.float32) * 100.0

    def predict(self):
        self.state = np.dot(self.F, self.state)
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q
        return self.state[:2]

    def update(self, measurement):
        y = np.array(measurement, dtype=np.float32) - np.dot(self.H, self.state)
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        self.state = self.state + np.dot(K, y)
        I = np.eye(4, dtype=np.float32)
        self.P = np.dot(I - np.dot(K, self.H), self.P)
        return self.state[:2]

class BallDetector:
    def __init__(self, model_path=None):
        path = model_path if model_path else os.path.join(BASE_DIR, "yolov8n.pt")
        try:
            self.model = YOLO(path)
            print(f"Loaded YOLO ball detector model from: {path}")
        except Exception as e:
            print(f"Error loading YOLO model for ball tracking: {e}")
            self.model = None
            
        self.trajectory = []        # List of verified centroids: (x, y, frame_idx)
        self.velocities = []
        self.speeds = []
        self.consecutive_misses = 0
        self.kf = None              # Kalman Filter instance
        self.last_bbox = None       # Bounding box of the last verified detection
        self.ball_lost = True
        self.smoothed_speed = 15.0  # Initial speed guess (15 m/s)

    def detect(self, frame, frame_idx=0, court_detector=None, conf_threshold=None, player_boxes=None):
        """
        Detect ball using YOLO with robust recovery, shape checks, Kalman Filter prediction, 
        and velocity consistency.
        """
        # Determine confidence threshold (default 0.45, range 0.45-0.60)
        threshold = conf_threshold if conf_threshold is not None else 0.45
        
        best_det = None
        detections = []
        
        # Run YOLO detection for sports ball class (COCO 32)
        if self.model is not None:
            results = self.model(frame, verbose=False)[0]
            for box in results.boxes:
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                
                # Rule 2: Track only the volleyball class (COCO 32)
                # Rule 1: Never predict a ball location unless confidence is greater than threshold
                if class_id == CLASS_SPORTS_BALL and confidence >= threshold:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    
                    # Basic vertical sanity check: ignore objects at the very top (ceiling/lights)
                    if cy < 80:
                        continue
                        
                    # Filter out candidates inside any player box to avoid mixing player parts
                    in_player = False
                    if player_boxes:
                        for pbox in player_boxes:
                            px1, py1, px2, py2 = pbox
                            if px1 <= cx <= px2 and py1 <= cy <= py2:
                                in_player = True
                                break
                    if in_player:
                        continue
                        
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "centroid": (cx, cy),
                        "confidence": confidence
                    })

        # Apply aspect ratio validation and court boundary validation
        valid_candidates = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            w = x2 - x1
            h = y2 - y1
            if w == 0 or h == 0:
                continue
                
            # Aspect ratio verification (must be close to a circle)
            aspect_ratio = w / h
            if not (0.6 <= aspect_ratio <= 1.6):
                continue
                
            # Reject detections outside the playable court region
            if court_detector is not None and court_detector.src_corners is not None:
                # Using a 100-pixel margin to define the playable/free-zone court area
                if not court_detector.is_pixel_in_court(det["centroid"], margin=100.0):
                    continue
                    
            valid_candidates.append(det)

        # Kalman state prediction
        predicted_pos = None
        if self.kf is not None:
            predicted_pos = self.kf.predict()

        if len(valid_candidates) > 0:
            # Rule 11: Match using cost = detection_distance + motion_prediction_error
            candidate_costs = []
            for det in valid_candidates:
                cx, cy = det["centroid"]
                cost = 0.0
                
                # Spatial distance to last verified position
                if len(self.trajectory) > 0:
                    last_pos = self.trajectory[-1][:2]
                    det_dist = np.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2)
                    cost += det_dist
                else:
                    det_dist = 0.0
                    
                # Motion prediction error
                if predicted_pos is not None:
                    pred_err = np.sqrt((cx - predicted_pos[0])**2 + (cy - predicted_pos[1])**2)
                    cost += pred_err
                else:
                    pred_err = 0.0
                    
                candidate_costs.append((cost, det, det_dist, pred_err))
                
            # Sort candidates by cost ascending
            candidate_costs.sort(key=lambda x: x[0])
            
            # Rule 13: Validate every new detection
            for cost, det, det_dist, pred_err in candidate_costs:
                cx, cy = det["centroid"]
                
                # Check 1: Bounding Box Area change limit (must not change by more than 3x)
                if self.last_bbox is not None:
                    last_w = self.last_bbox[2] - self.last_bbox[0]
                    last_h = self.last_bbox[3] - self.last_bbox[1]
                    last_area = last_w * last_h
                    
                    curr_w = det["bbox"][2] - det["bbox"][0]
                    curr_h = det["bbox"][3] - det["bbox"][1]
                    curr_area = curr_w * curr_h
                    
                    if last_area > 0 and (curr_area / last_area > 3.0 or last_area / curr_area > 3.0):
                        continue
                        
                # Check 2: Physical limit displacement check
                # Capped at max 40m/s (corresponds to 1.35m in court space or 180 pixels in screen space per frame)
                if len(self.trajectory) > 0:
                    last_pos = self.trajectory[-1][:2]
                    displacement = np.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2)
                    
                    if court_detector is not None and court_detector.homography_matrix is not None:
                        court_last = court_detector.pixel_to_court(last_pos)
                        court_curr = court_detector.pixel_to_court((cx, cy))
                        if court_last and court_curr:
                            dist_meters = np.sqrt((court_curr[0] - court_last[0])**2 + (court_curr[1] - court_last[1])**2)
                            if dist_meters > 1.35:  # Reject impossible jumps larger than physical limit
                                continue
                        elif displacement > 180.0:
                            continue
                    elif displacement > 180.0:
                        continue
                        
                # Check 3: Expected Trajectory check (validate candidate against Kalman prediction)
                if predicted_pos is not None:
                    if pred_err > 120.0:  # Candidate deviates too far from Kalman prediction
                        continue
                        
                # If all checks pass, nominate as the best detection
                best_det = det
                break

        # Recovery search: if no candidate passed the strict gates, perform search for nearest valid detection
        if best_det is None and len(valid_candidates) > 0:
            best_backup = None
            min_backup_err = float('inf')
            
            for det in valid_candidates:
                cx, cy = det["centroid"]
                
                # Check displacement limit (impossible jumps check, e.g. displacement > 250px)
                if len(self.trajectory) > 0:
                    last_pos = self.trajectory[-1][:2]
                    displacement = np.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2)
                    if displacement > 250.0:  # Reject impossible jumps
                        continue
                
                # Compare with Kalman predicted position if available
                pred_err = 0.0
                if predicted_pos is not None:
                    pred_err = np.sqrt((cx - predicted_pos[0])**2 + (cy - predicted_pos[1])**2)
                
                if pred_err < min_backup_err and pred_err < 200.0:
                    min_backup_err = pred_err
                    best_backup = det
                    
            if best_backup is not None:
                best_det = best_backup

        if best_det is not None:
            # Reconnect tracker immediately
            self.consecutive_misses = 0
            self.ball_lost = False
            cx, cy = best_det["centroid"]
            
            # Compute velocity and apply exponential smoothing
            if len(self.trajectory) > 0:
                last_pos = self.trajectory[-1][:2]
                last_frame = self.trajectory[-1][2]
                dt = (frame_idx - last_frame) / 30.0
                if dt <= 0:
                    dt = 1.0/30.0
                    
                if court_detector is not None and court_detector.homography_matrix is not None:
                    court_last = court_detector.pixel_to_court(last_pos)
                    court_curr = court_detector.pixel_to_court((cx, cy))
                    if court_last and court_curr:
                        dist_meters = np.sqrt((court_curr[0] - court_last[0])**2 + (court_curr[1] - court_last[1])**2)
                    else:
                        dist_meters = np.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2) * 0.015
                else:
                    dist_meters = np.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2) * 0.015
                    
                raw_speed = dist_meters / dt
                # Clamp maximum speed to realistic values (10 - 40 m/s)
                clamped_speed = np.clip(raw_speed, 10.0, 40.0)
                
                # Exponential smoothing (alpha = 0.3)
                self.smoothed_speed = 0.3 * clamped_speed + 0.7 * self.smoothed_speed
                self.speeds.append(self.smoothed_speed)
            else:
                self.smoothed_speed = 15.0  # default start speed
                self.speeds.append(self.smoothed_speed)

            # Never initialize Kalman from an estimated point. Initialize only from actual detected volleyball.
            if self.kf is None:
                self.kf = BallKalmanFilter((cx, cy))
            else:
                self.kf.update((cx, cy))
                
            self.trajectory.append((cx, cy, frame_idx))
            self.last_bbox = best_det["bbox"]
            
            if len(self.trajectory) > 90:
                self.trajectory.pop(0)
                self.speeds.pop(0)
        else:
            # Missed/unverified frame
            self.consecutive_misses += 1
            
            # Declare Ball Lost only after 5 consecutive frames with no valid detection
            if self.consecutive_misses >= 5:
                self.ball_lost = True
                # Reset tracker state completely upon teleportation, teleport limit, or drops
                self.kf = None
                self.trajectory = []
                self.last_bbox = None
            else:
                # Under 5 misses: keep self.ball_lost = False, continue extrapolation
                self.ball_lost = False
                if self.kf is not None:
                    # Extrapolate position to guide the filter
                    extrapolated = self.kf.predict()
                    # Do not append extrapolated points directly to the trajectory history to ensure
                    # that the trajectory is drawn ONLY from verified detections.
                
        return best_det

    def draw_ball(self, frame):
        """
        Draw ball bounding box, trajectory trail, speed vector.
        Rule 10: Draw trajectory only from verified detections.
        Rule 14: If no valid volleyball exists, display 'Ball Lost'.
        """
        if self.ball_lost or len(self.trajectory) == 0:
            h, w = frame.shape[:2]
            cv2.putText(frame, "Ball Lost", (w // 2 - 60, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 76, 231), 2, cv2.LINE_AA)
            return frame

        # Create overlay for transparent drawing
        overlay = frame.copy()
        num_pts = len(self.trajectory)
        for i in range(1, num_pts):
            pt1 = self.trajectory[i - 1][:2]
            pt2 = self.trajectory[i][:2]
            cv2.line(overlay, pt1, pt2, (0, 255, 255), 3)

        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Draw current ball circle on top
        curr_pt = self.trajectory[-1][:2]
        cv2.circle(frame, curr_pt, 10, (0, 255, 255), -1)
        cv2.circle(frame, curr_pt, 12, (255, 255, 255), 2)

        # Overlay velocity speed text
        if len(self.speeds) > 0:
            speed_text = f"{self.speeds[-1]:.1f} m/s"
            cv2.putText(frame, speed_text, (curr_pt[0] + 15, curr_pt[1] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        return frame
