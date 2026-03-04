from ultralytics import YOLO
import torch

# Check GPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Training on: {device}")

# Load base model
model = YOLO('yolov8n.pt')

# Train with Roboflow dataset
results = model.train(
    data='data/data.yaml',    # Roboflow data config
    epochs=100,
    imgsz=640,
    batch=16,
    device=device,
    project='runs/train',
    name='smart_cane_roboflow',
    patience=20,
    save=True,
    
    # Let Roboflow augmentation handle most augmentation
    # These are additional augmentations during training
    mosaic=0.0,  # Roboflow already did mosaic
    mixup=0.0,
)

print("Training complete!")
print(f"Best model: runs/train/smart_cane_roboflow/weights/best.pt")

# Validate
metrics = model.val()
print(f"mAP50: {metrics.box.map50}")
print(f"mAP50-95: {metrics.box.map}")