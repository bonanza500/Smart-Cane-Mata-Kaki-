import yaml
import logging
import os
from datetime import datetime

def load_config(config_path="config/config.yaml"):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config

def setup_logging(log_dir="logs"):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    log_filename = f"{log_dir}/smart_cane_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def calculate_fps():
    """FPS calculator for performance monitoring"""
    import time
    
    class FPSCounter:
        def __init__(self):
            self.frame_count = 0
            self.start_time = time.time()
            
        def update(self):
            self.frame_count += 1
            
        def get_fps(self):
            elapsed_time = time.time() - self.start_time
            if elapsed_time > 0:
                return self.frame_count / elapsed_time
            return 0
            
        def reset(self):
            self.frame_count = 0
            self.start_time = time.time()
    
    return FPSCounter()