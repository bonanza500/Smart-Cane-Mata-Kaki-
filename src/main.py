import cv2
import time
import logging
from object_detection import ObjectDetector
from spatial_analysis import SpatialAnalyzer
from audio_feedback import AudioFeedback
from utils import load_config, setup_logging, calculate_fps

class SmartCaneSystem:
    def __init__(self, config_path="config/config.yaml"):
        # Load configuration
        self.config = load_config(config_path)
        
        # Setup logging
        self.logger = setup_logging()
        self.logger.info("Starting Smart Cane System")
        
        # Initialize components
        self.detector = ObjectDetector(self.config)
        self.spatial_analyzer = SpatialAnalyzer(self.config)
        self.audio_feedback = AudioFeedback(self.config)
        
        # Performance monitoring
        self.fps_counter = calculate_fps()
        
        # Camera setup
        self.setup_camera()
        
    def setup_camera(self):
        """Initialize camera"""
        camera_config = self.config['camera']
        self.cap = cv2.VideoCapture(camera_config['source'])
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config['width'])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config['height'])
        self.cap.set(cv2.CAP_PROP_FPS, camera_config['fps'])
        
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        self.logger.info(f"Camera initialized: {camera_config['width']}x{camera_config['height']} @ {camera_config['fps']}fps")
    
    def process_frame(self, frame):
        """Process single frame through the complete pipeline"""
        # Object detection
        detections = self.detector.detect_objects(frame)
        
        if detections:
            # Prioritize objects
            detections = self.spatial_analyzer.prioritize_objects(detections)
            
            # Spatial analysis
            spatial_info = []
            for detection in detections:
                center_x, center_y = detection['center']
                h_pos, v_pos = self.spatial_analyzer.analyze_position(center_x, center_y)
                distance = self.spatial_analyzer.estimate_distance(
                    detection['area'], detection['class']
                )
                spatial_info.append((h_pos, v_pos))
                detection['distance'] = distance
            
            # Audio feedback
            self.audio_feedback.process_detections(detections, spatial_info)
            
            # Draw annotations
            frame = self.detector.draw_detections(frame, detections)
            
            # Add spatial info to display
            for i, (detection, (h_pos, v_pos)) in enumerate(zip(detections, spatial_info)):
                y_offset = 30 + (i * 25)
                text = f"{detection['class']}: {h_pos}-{v_pos} ({detection['distance']})"
                cv2.putText(frame, text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def run(self):
        """Main execution loop"""
        self.logger.info("Smart Cane System running...")
        
        try:
            while True:
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.error("Failed to capture frame")
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Update FPS counter
                self.fps_counter.update()
                
                # Display FPS on frame
                fps = self.fps_counter.get_fps()
                cv2.putText(processed_frame, f"FPS: {fps:.1f}", (10, processed_frame.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Display frame
                cv2.imshow('Smart Cane - Computer Vision', processed_frame)
                
                # Break on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources"""
        self.logger.info("Cleaning up...")
        if hasattr(self, 'cap'):
            self.cap.release()
        cv2.destroyAllWindows()

def main():
    """Entry point"""
    try:
        system = SmartCaneSystem()
        system.run()
    except Exception as e:
        print(f"Failed to start system: {e}")

if __name__ == "__main__":
    main()