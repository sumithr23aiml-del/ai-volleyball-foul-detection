"""
Lightweight and robust visual IOU and centroid tracking library
to maintain consistent player and object tracking IDs.
"""
import numpy as np
import torch
import cv2
from models.tracker_reid import PlayerReIDNet

class Track:
    def __init__(self, track_id, bbox, centroid, class_id, action="standing", embedding=None, confidence=1.0):
        self.track_id = track_id
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.centroid = centroid  # (x, y)
        self.class_id = class_id
        self.action = action  # 'Defense-Move', 'attack', etc.
        self.history = [centroid]  # list of past centroids
        self.bbox_history = [bbox]
        self.disappeared = 0
        self.active = True
        self.embeddings = [embedding] if embedding is not None else []
        self.confidence = confidence

    def update(self, bbox, centroid, action="standing", embedding=None, confidence=1.0):
        self.bbox = bbox
        self.centroid = centroid
        self.action = action
        self.confidence = confidence
        self.history.append(centroid)
        self.bbox_history.append(bbox)
        if embedding is not None:
            self.embeddings.append(embedding)
            if len(self.embeddings) > 15:  # Keep last 15 embeddings
                self.embeddings.pop(0)
        self.disappeared = 0
        if len(self.history) > 60:  # Keep last 60 frames (2 seconds at 30fps)
            self.history.pop(0)
            self.bbox_history.pop(0)

class CentroidIOUTracker:
    def __init__(self, max_disappeared=15, max_distance=80.0, use_reid=True):
        self.next_track_id = 1
        self.tracks = {}  # dict of track_id -> Track
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.use_reid = use_reid
        
        if self.use_reid:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.reid_net = PlayerReIDNet(embedding_dim=128).to(self.device)
            self.reid_net.eval()
            print(f"CentroidIOUTracker: PlayerReIDNet initialized on device: {self.device}")

    def _get_reid_embedding(self, frame, bbox):
        """
        Crop player, preprocess, and extract Re-ID feature descriptor.
        """
        if frame is None:
            return None
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))
        
        if x2 <= x1 or y2 <= y1:
            return np.zeros(128, dtype=np.float32)
            
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros(128, dtype=np.float32)
            
        crop_resized = cv2.resize(crop, (64, 128))
        
        # Convert to tensor
        crop_tensor = torch.from_numpy(crop_resized).permute(2, 0, 1).float() / 255.0
        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        crop_tensor = (crop_tensor - mean) / std
        
        crop_tensor = crop_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.reid_net(crop_tensor).cpu().numpy()[0]
            
        return embedding

    def _calculate_iou(self, boxA, boxB):
        # Determine the (x, y)-coordinates of the intersection rectangle
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])

        # Compute the area of intersection rectangle
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0

        # Compute the area of both the prediction and ground-truth rectangles
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

        # Compute the intersection over union
        iou = interArea / float(boxAArea + boxBArea - interArea)
        return iou

    def register(self, bbox, centroid, class_id, action="standing", embedding=None, confidence=1.0):
        track_id = self.next_track_id
        self.tracks[track_id] = Track(track_id, bbox, centroid, class_id, action, embedding, confidence)
        self.next_track_id += 1
        return track_id

    def deregister(self, track_id):
        if track_id in self.tracks:
            del self.tracks[track_id]

    def update(self, detections, frame=None):
        """
        detections: list of dicts: [{'bbox': [x1, y1, x2, y2], 'centroid': (x, y), 'class_id': int}]
        frame: Optional numpy array of the current video frame.
        Returns a dict of track_id -> Track
        """
        # If no detections, increment disappeared count of all active tracks
        if len(detections) == 0:
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id].disappeared += 1
                if self.tracks[track_id].disappeared > self.max_disappeared:
                    self.deregister(track_id)
            return self.tracks

        # Convert input detections to lists
        input_bboxes = [d['bbox'] for d in detections]
        input_centroids = [d['centroid'] for d in detections]
        input_classes = [d['class_id'] for d in detections]
        input_actions = [d.get('action', 'standing') for d in detections]
        input_confidences = [d.get('confidence', 1.0) for d in detections]

        # Extract Re-ID embeddings for incoming player detections
        input_embeddings = []
        if self.use_reid and frame is not None:
            for d in detections:
                if d['class_id'] == 0:  # Player/Person
                    emb = self._get_reid_embedding(frame, d['bbox'])
                    input_embeddings.append(emb)
                else:
                    input_embeddings.append(None)
        else:
            input_embeddings = [None] * len(detections)

        # If currently tracking no objects, register all input detections
        if len(self.tracks) == 0:
            for i in range(len(detections)):
                self.register(input_bboxes[i], input_centroids[i], input_classes[i], input_actions[i], input_embeddings[i], input_confidences[i])
            return self.tracks

        # Get list of current active track IDs
        track_ids = list(self.tracks.keys())
        track_centroids = [self.tracks[tid].centroid for tid in track_ids]

        # Calculate spatial distance matrix (Euclidean centroid distance)
        D_spatial = np.linalg.norm(np.array(track_centroids)[:, np.newaxis] - np.array(input_centroids), axis=2)

        # Calculate combined cost matrix combining spatial and appearance (Re-ID) metrics
        D_combined = D_spatial.copy()
        
        if self.use_reid and frame is not None:
            for i, tid in enumerate(track_ids):
                track = self.tracks[tid]
                for j in range(len(detections)):
                    emb_input = input_embeddings[j]
                    if emb_input is not None and len(track.embeddings) > 0:
                        # Cosine distance (1.0 - Cosine Similarity) to all track historic embeddings
                        cos_dists = [1.0 - np.dot(emb_input, emb_track) for emb_track in track.embeddings]
                        min_cos_dist = min(cos_dists)
                        # Combine: each 0.1 of cosine distance is treated as equivalent to 10 pixels
                        D_combined[i, j] += min_cos_dist * 100.0
                    elif emb_input is not None:
                        # Neutral penalty if track has no embeddings yet
                        D_combined[i, j] += 25.0

        # Sort the row and column indices based on smallest combined cost
        rows = D_combined.min(axis=1).argsort()
        cols = D_combined.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            # Class must match (e.g. don't track a player as a referee or ball)
            track_id = track_ids[row]
            if self.tracks[track_id].class_id != input_classes[col]:
                continue

            # Hard spatial gate
            if D_spatial[row, col] > self.max_distance:
                continue

            # Hard Re-ID gate: if appearance similarity is too low, reject the match.
            # This prevents identity swapping when players pass close to each other.
            if self.use_reid and input_embeddings[col] is not None and len(self.tracks[track_id].embeddings) > 0:
                cos_dists = [1.0 - np.dot(input_embeddings[col], emb_track) for emb_track in self.tracks[track_id].embeddings]
                if min(cos_dists) > 0.6:  # Gating threshold (Cosine distance > 0.6 equivalent to similarity < 0.4)
                    continue

            # Update existing track
            self.tracks[track_id].update(input_bboxes[col], input_centroids[col], input_actions[col], input_embeddings[col], input_confidences[col])
            used_rows.add(row)
            used_cols.add(col)

        # Handle unused tracks and unused detections
        unused_rows = set(range(D_combined.shape[0])).difference(used_rows)
        unused_cols = set(range(D_combined.shape[1])).difference(used_cols)

        # Increment disappeared for unmatched tracks
        for row in unused_rows:
            track_id = track_ids[row]
            self.tracks[track_id].disappeared += 1
            if self.tracks[track_id].disappeared > self.max_disappeared:
                self.deregister(track_id)

        # Register new detections
        for col in unused_cols:
            self.register(input_bboxes[col], input_centroids[col], input_classes[col], input_actions[col], input_embeddings[col], input_confidences[col])

        return self.tracks
