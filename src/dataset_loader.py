"""
Parser and Loader for the CVPR Volleyball Group Activity Dataset.
Reads frame sequence paths and annotations (bboxes, player actions, group activity).
"""
import os
import cv2

class VolleyballDatasetLoader:
    def __init__(self, dataset_dir="data/volleyball-simple"):
        self.dataset_dir = dataset_dir
        self.clips = ["39", "41"]

    def get_sequences(self):
        """
        Returns a dictionary listing available clip sequences and their keyframes.
        Structure: { '39': ['29885', '29905'], '41': ['19515', '19560'] }
        """
        sequences = {}
        for clip in self.clips:
            clip_path = os.path.join(self.dataset_dir, clip)
            if os.path.isdir(clip_path):
                sequences[clip] = []
                for item in os.listdir(clip_path):
                    item_path = os.path.join(clip_path, item)
                    if os.path.isdir(item_path):
                        sequences[clip].append(item)
        return sequences

    def parse_annotations(self, clip_id):
        """
        Parses annotations.txt for a given clip.
        Returns a dict of keyframe_name -> {'group_activity': str, 'players': [{'bbox': [x1, y1, x2, y2], 'action': str}]}
        """
        ann_path = os.path.join(self.dataset_dir, str(clip_id), "annotations.txt")
        annotations = {}
        
        if not os.path.exists(ann_path):
            return annotations

        with open(ann_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                
                frame_jpg = parts[0]
                keyframe_name = os.path.splitext(frame_jpg)[0]
                group_activity = parts[1]
                
                players = []
                # Remaining parts are sets of 5: x y w h action
                idx = 2
                while idx + 4 < len(parts):
                    try:
                        x = int(parts[idx])
                        y = int(parts[idx+1])
                        w = int(parts[idx+2])
                        h = int(parts[idx+3])
                        action = parts[idx+4]
                        
                        players.append({
                            "bbox": [x, y, x + w, y + h],
                            "action": action
                        })
                    except ValueError:
                        pass
                    idx += 5
                    
                annotations[keyframe_name] = {
                    "group_activity": group_activity,
                    "players": players
                }
        return annotations

    def load_sequence_frames(self, clip_id, sequence_id):
        """
        Loads all frame images (.jpg) for a given sequence folder.
        Returns a list of tuples: (frame_path, frame_name) sorted sequentially.
        """
        seq_dir = os.path.join(self.dataset_dir, str(clip_id), str(sequence_id))
        frames = []
        if not os.path.exists(seq_dir):
            return frames

        for file in os.listdir(seq_dir):
            if file.lower().endswith(".jpg"):
                frame_path = os.path.join(seq_dir, file)
                frame_name = os.path.splitext(file)[0]
                frames.append((frame_path, frame_name))
        
        # Sort based on frame number (e.g. 29880.jpg before 29881.jpg)
        frames.sort(key=lambda x: int(x[1]))
        return frames
