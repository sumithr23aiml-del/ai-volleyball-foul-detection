"""
Dataset Converter Utility.
Converts CVPR Volleyball dataset annotations to YOLOv8 format (images/labels)
and populates the training directory for custom weights tuning.
"""
import os
import cv2
import shutil
from src.dataset_loader import VolleyballDatasetLoader

def convert_to_yolo():
    print("Initializing CVPR Volleyball Dataset Conversion to YOLO format...")
    
    loader = VolleyballDatasetLoader()
    sequences = loader.get_sequences()
    
    # Destination Directories
    base_data_dir = "data"
    img_train_dir = os.path.join(base_data_dir, "images", "train")
    img_val_dir = os.path.join(base_data_dir, "images", "val")
    lbl_train_dir = os.path.join(base_data_dir, "labels", "train")
    lbl_val_dir = os.path.join(base_data_dir, "labels", "val")
    
    # Create target directories
    for path in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
        os.makedirs(path, exist_ok=True)

    total_converted = 0

    for clip, seq_list in sequences.items():
        print(f"Processing Clip {clip}...")
        annotations = loader.parse_annotations(clip)
        
        for seq in seq_list:
            # We locate the keyframe image (the one with annotations)
            keyframe_name = seq
            if keyframe_name not in annotations:
                continue

            ann_data = annotations[keyframe_name]
            
            # Source Image Path
            src_img_path = os.path.join(loader.dataset_dir, clip, seq, f"{keyframe_name}.jpg")
            if not os.path.exists(src_img_path):
                print(f"Warning: Image file not found {src_img_path}")
                continue
            
            # Read image to get dimensions
            img = cv2.imread(src_img_path)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]
            
            # Determine train/val split (simple split: clip 39 to train, clip 41 to val)
            is_train = (clip == "39")
            dst_img_dir = img_train_dir if is_train else img_val_dir
            dst_lbl_dir = lbl_train_dir if is_train else lbl_val_dir
            
            # Copy Image
            shutil.copy(src_img_path, dst_img_dir)
            
            # Map raw annotation action strings to model class indices (0 to 6)
            ACTION_MAP = {
                'moving': 0,        # Defense-Move
                'falling': 0,       # Defense-Move
                'jumping': 0,       # Defense-Move
                'spiking': 1,       # attack
                'spiked': 1,        # attack
                'spike': 1,         # attack
                'attack': 1,        # attack
                'blocking': 2,      # block
                'block': 2,         # block
                'digging': 3,       # reception
                'passing': 3,       # reception
                'receiving': 3,     # reception
                'reception': 3,     # reception
                'serving': 4,       # service
                'service': 4,       # service
                'serve': 4,         # service
                'setting': 5,       # setting
                'set': 5,           # setting
                'waiting': 6,       # stand
                'standing': 6,      # stand
                'stand': 6,         # stand
            }
            
            # Generate YOLO label file
            label_filename = f"{keyframe_name}.txt"
            label_filepath = os.path.join(dst_lbl_dir, label_filename)
            
            with open(label_filepath, "w") as f:
                for player in ann_data["players"]:
                    bbox = player["bbox"]
                    x1, y1, x2, y2 = bbox
                    
                    # Compute normalized center coordinates and dimensions
                    w = (x2 - x1)
                    h = (y2 - y1)
                    cx = x1 + w / 2.0
                    cy = y1 + h / 2.0
                    
                    norm_cx = cx / img_w
                    norm_cy = cy / img_h
                    norm_w = w / img_w
                    norm_h = h / img_h
                    
                    # Resolve action string to class ID
                    action_str = player.get("action", "stand").lower()
                    class_id = ACTION_MAP.get(action_str, 6)  # Default to 6 (stand)
                    
                    # YOLO format: class_id x_center y_center width height
                    f.write(f"{class_id} {norm_cx:.6f} {norm_cy:.6f} {norm_w:.6f} {norm_h:.6f}\n")
            
            total_converted += 1
            print(f"  Successfully converted keyframe sequence {seq} to YOLO format.")

    print("==================================================")
    print(f"CONVERSION COMPLETE: {total_converted} keyframe frames structured.")
    print(f"Images are stored in: {os.path.join(base_data_dir, 'images')}")
    print(f"Labels are stored in: {os.path.join(base_data_dir, 'labels')}")
    print("==================================================")

if __name__ == "__main__":
    convert_to_yolo()
