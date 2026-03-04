import logging
import numpy as np

class SpatialAnalyzer:
    def __init__(self, config):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config
        
        # Get camera dimensions
        self.width = config['camera']['width']
        self.height = config['camera']['height']
        
        # Define spatial zones
        self.setup_zones()
        
    def setup_zones(self):
        """Setup horizontal and vertical zones"""
        # Horizontal zones (left, center, right)
        h_zones = self.config['spatial']['horizontal_zones']
        zone_width = self.width // h_zones
        
        self.horizontal_zones = {}
        zone_names = ['left', 'center', 'right']
        for i in range(h_zones):
            start = i * zone_width
            end = (i + 1) * zone_width if i < h_zones - 1 else self.width
            self.horizontal_zones[zone_names[i]] = (start, end)
        
        # Vertical zones (high, middle, low)
        v_zones = self.config['spatial']['vertical_zones']
        zone_height = self.height // v_zones
        
        self.vertical_zones = {}
        zone_names = ['high', 'middle', 'low']
        for i in range(v_zones):
            start = i * zone_height
            end = (i + 1) * zone_height if i < v_zones - 1 else self.height
            self.vertical_zones[zone_names[i]] = (start, end)
        
        self.logger.info(f"Horizontal zones: {self.horizontal_zones}")
        self.logger.info(f"Vertical zones: {self.vertical_zones}")
    
    def analyze_position(self, center_x, center_y):
        """Determine spatial position of object"""
        # Find horizontal position
        h_position = 'center'  # default
        for zone_name, (start, end) in self.horizontal_zones.items():
            if start <= center_x < end:
                h_position = zone_name
                break
        
        # Find vertical position
        v_position = 'middle'  # default
        for zone_name, (start, end) in self.vertical_zones.items():
            if start <= center_y < end:
                v_position = zone_name
                break
        
        return h_position, v_position
    
    def estimate_distance(self, bbox_area, object_class):
        """Estimate relative distance based on bounding box size"""
        # These thresholds should be calibrated based on real-world testing
        distance_thresholds = {
            'person': {'very_close': 40000, 'close': 20000, 'medium': 8000},
            'chair': {'very_close': 30000, 'close': 15000, 'medium': 6000},
            'car': {'very_close': 60000, 'close': 35000, 'medium': 15000},
            'default': {'very_close': 35000, 'close': 18000, 'medium': 7000}
        }
        
        thresholds = distance_thresholds.get(object_class, distance_thresholds['default'])
        
        if bbox_area >= thresholds['very_close']:
            return 'very_close'
        elif bbox_area >= thresholds['close']:
            return 'close'
        elif bbox_area >= thresholds['medium']:
            return 'medium'
        else:
            return 'far'
    
    def prioritize_objects(self, detections):
        """Prioritize objects by importance and proximity"""
        if not detections:
            return []
        
        # Priority weights for different object classes
        priority_weights = {
            'person': 10,
            'car': 9,
            'bicycle': 8,
            'door': 7,
            'stairs': 7,
            'chair': 5,
            'table': 5,
            'bench': 4,
            'bottle': 2,
            'cup': 1
        }
        
        # Calculate priority scores
        for detection in detections:
            class_weight = priority_weights.get(detection['class'], 3)
            size_factor = detection['area'] / (self.width * self.height)  # Normalized size
            detection['priority'] = class_weight * (1 + size_factor)
        
        # Sort by priority (highest first)
        prioritized = sorted(detections, key=lambda x: x['priority'], reverse=True)
        
        # Limit to max objects
        max_objects = self.config['audio']['max_objects']
        return prioritized[:max_objects]