import cv2
import numpy as np
from ultralytics import YOLO
import logging

class ObjectDetector:
    def __init__(self, config):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config
        
        # Load YOLO model
        self.model = YOLO(config['model']['yolo_model'])
        self.confidence_threshold = config['model']['confidence_threshold']
        self.target_classes = config['target_objects']
        
        self.logger.info(f"Loaded YOLO model: {config['model']['yolo_model']}")
        self.logger.info(f"Target classes: {self.target_classes}")
    
    def detect_objects(self, frame):
        """Detect objects in frame and return filtered results"""
        try:
            # Run YOLO inference
            results = self.model(frame, verbose=False)
            detections = []
            
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        # Extract detection info
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        class_name = self.model.names[cls_id]
                        
                        # Filter by confidence and target classes
                        if (class_name in self.target_classes and 
                            conf >= self.confidence_threshold):
                            
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            center_x = (x1 + x2) // 2
                            center_y = (y1 + y2) // 2
                            area = (x2 - x1) * (y2 - y1)
                            
                            detection = {
                                'class': class_name,
                                'confidence': conf,
                                'bbox': (x1, y1, x2, y2),
                                'center': (center_x, center_y),
                                'area': area
                            }
                            detections.append(detection)
            
            return detections
            
        except Exception as e:
            self.logger.error(f"Error in object detection: {e}")
            return []
    
    def draw_detections(self, frame, detections):
        """Draw bounding boxes and labels on frame"""
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 5), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame