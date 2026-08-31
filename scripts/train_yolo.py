"""
Fine-tuning pipeline for YOLOv8 model on custom Volleyball Activity Dataset.
Automatically generates dataset.yaml and executes training.
Exposes command-line configuration arguments.
"""
import os
import shutil
import argparse
import torch
from ultralytics import YOLO

def generate_dataset_yaml(project_dir, mini_val=True):
    """
    Creates a standard dataset.yaml config for YOLOv8 volleyball action detection.
    """
    val_dir = "valid_mini/images" if mini_val else "valid/images"
    project_path = project_dir.replace('\\', '/')
    yaml_content = f"""# Custom Volleyball Dataset Config
path: {project_path} # dataset root dir
train: train/images
val: {val_dir}
test: test/images

# Classes
nc: 7
names: ['Defense-Move', 'attack', 'block', 'reception', 'service', 'setting', 'stand']
"""
    yaml_path = os.path.join(project_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
    print(f"Generated dataset config at: {yaml_path}")
    return yaml_path

def train_custom_yolo(project_dir, epochs=None, batch_size=16, img_size=640, fraction=None, freeze=20, cache=True, mini_val=True):
    """
    Fine-tunes pretrained YOLOv8 model on the volleyball activity dataset.
    """
    print("Initializing YOLO training pipeline...")
    
    # 1. Create dataset configurations
    yaml_path = generate_dataset_yaml(project_dir, mini_val=mini_val)
    
    # 2. Automatically select CUDA GPU if available
    cuda_avail = torch.cuda.is_available()
    device = 0 if cuda_avail else "cpu"
    
    # Default epochs
    if epochs is None:
        epochs = 50 if cuda_avail else 1
        
    # Default fraction
    if fraction is None:
        fraction = 0.005 if not cuda_avail else 1.0
        
    print(f"Device selected: {device} (CUDA available: {cuda_avail})")
    print(f"Target epochs: {epochs}")
    print(f"Training fraction: {fraction} ({'subset' if fraction < 1.0 else 'full dataset'})")
    print(f"Backbone layers frozen: {freeze}")
    print(f"RAM image caching: {cache}")
    print(f"Using mini-validation set (50 images): {mini_val}")
    
    # 3. Load model (pretrained nano for speed and real-time efficiency)
    # Using local yolov8n.pt if it exists in the workspace
    local_weights = os.path.join(project_dir, "yolov8n.pt")
    model_path = local_weights if os.path.exists(local_weights) else "yolov8n.pt"
    model = YOLO(model_path)
    
    # 4. Train model
    print(f"Starting training for {epochs} epochs at image resolution {img_size}...")
    
    # Configure worker count. On Windows CPU, workers=0 prevents heavy multiprocessing overhead
    workers = 0 if not cuda_avail else (2 if os.name == 'nt' else 4)
    
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        fraction=fraction,
        workers=workers,
        freeze=freeze,
        cache=cache,
        project="volleyball_foul_detection",
        name="yolov8_volleyball",
        exist_ok=True
    )
    
    print("Training successfully completed.")
    
    # Copy best weights to models/yolov8_volleyball.pt
    best_weights_path = os.path.join(project_dir, "runs", "detect", "volleyball_foul_detection", "yolov8_volleyball", "weights", "best.pt")
    target_weights_path = os.path.join(project_dir, "models", "yolov8_volleyball.pt")
    
    if os.path.exists(best_weights_path):
        os.makedirs(os.path.dirname(target_weights_path), exist_ok=True)
        shutil.copy(best_weights_path, target_weights_path)
        print(f"Successfully copied best model weights to: {target_weights_path}")
    else:
        # Fallback to copy last.pt or current weights if best.pt is not created yet (e.g. 1 epoch)
        last_weights_path = os.path.join(project_dir, "runs", "detect", "volleyball_foul_detection", "yolov8_volleyball", "weights", "last.pt")
        if os.path.exists(last_weights_path):
            os.makedirs(os.path.dirname(target_weights_path), exist_ok=True)
            shutil.copy(last_weights_path, target_weights_path)
            print(f"Successfully copied last model weights to: {target_weights_path}")
        else:
            print("Warning: Trained weights not found in standard runs directory.")
            
    return results

if __name__ == "__main__":
    PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Setup argparse for flexible configurations
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on Volleyball Activity Dataset")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs (default: 50 on GPU, 1 on CPU)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument("--fraction", type=float, default=None, help="Fraction of dataset to use (default: 1.0 on GPU, 0.005 on CPU)")
    parser.add_argument("--freeze", type=int, default=20, help="Number of backbone layers to freeze (default: 20)")
    parser.add_argument("--cache", action="store_true", default=True, help="Cache training images in RAM (default: True)")
    parser.add_argument("--no-cache", dest="cache", action="store_false", help="Do not cache training images in RAM")
    parser.add_argument("--full-val", action="store_true", default=False, help="Use the full validation set instead of the 50-image subset")
    
    args = parser.parse_args()
    
    # Check if dataset actually exists in workspace before running
    train_img_dir = os.path.join(PROJECT_DIR, "train", "images")
    if not os.path.exists(train_img_dir):
        print(f"Error: Dataset images folder not found at {train_img_dir}")
        print("Please ensure dataset is extracted in the workspace root.")
    else:
        # Run custom training with CLI arguments
        train_custom_yolo(
            PROJECT_DIR,
            epochs=args.epochs,
            batch_size=args.batch,
            img_size=args.imgsz,
            fraction=args.fraction,
            freeze=args.freeze,
            cache=args.cache,
            mini_val=(not args.full_val if hasattr(args, 'full_val') else True) # mini_val default to True unless full_val is specified
        )
