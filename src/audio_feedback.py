import pyttsx3
import pygame
import os
import logging
import time
import hashlib
from gtts import gTTS
import threading

class AudioFeedback:
    def __init__(self, config):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.config = config
        
        # Setup audio engine
        self.engine_type = config['audio']['engine']
        self.cache_enabled = config['audio']['cache_enabled']
        self.cache_dir = "audio_cache"
        
        if self.cache_enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
        
        # Initialize audio engine
        self.setup_audio_engine()
        
        # Timing control
        self.last_announcement = 0
        self.announcement_interval = config['audio']['announcement_interval']
        
        # Threading for non-blocking audio
        self.audio_thread = None
        
    def setup_audio_engine(self):
        """Initialize text-to-speech engine"""
        try:
            if self.engine_type == "pyttsx3":
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty('rate', self.config['audio']['rate'])
                self.tts_engine.setProperty('volume', self.config['audio']['volume'])
                
                # List available voices (optional)
                voices = self.tts_engine.getProperty('voices')
                if voices:
                    self.tts_engine.setProperty('voice', voices[0].id)
                    
            elif self.engine_type == "gtts":
                pygame.mixer.init()
                
            self.logger.info(f"Audio engine initialized: {self.engine_type}")
            
        except Exception as e:
            self.logger.error(f"Error initializing audio engine: {e}")
            # Fallback to basic engine
            self.engine_type = "pyttsx3"
            self.tts_engine = pyttsx3.init()
    
    def generate_message(self, detections, spatial_info):
        """Generate audio message from detections"""
        if not detections:
            return ""
        
        messages = []
        for detection, (h_pos, v_pos) in zip(detections, spatial_info):
            obj_class = detection['class']
            confidence = detection['confidence']
            
            # Create natural language message
            message = f"{h_pos} {v_pos}, {obj_class}"
            messages.append(message)
        
        # Combine messages
        if len(messages) == 1:
            return messages[0]
        elif len(messages) == 2:
            return f"{messages[0]}, and {messages[1]}"
        else:
            return f"{', '.join(messages[:-1])}, and {messages[-1]}"
    
    def should_announce(self):
        """Check if enough time has passed for new announcement"""
        current_time = time.time()
        return (current_time - self.last_announcement) >= self.announcement_interval
    
    def speak_message_pyttsx3(self, message):
        """Speak using pyttsx3 engine"""
        try:
            self.tts_engine.say(message)
            self.tts_engine.runAndWait()
        except Exception as e:
            self.logger.error(f"Error with pyttsx3: {e}")
    
    def speak_message_gtts(self, message):
        """Speak using Google TTS with caching"""
        try:
            # Generate cache filename
            message_hash = hashlib.md5(message.encode()).hexdigest()
            cache_file = os.path.join(self.cache_dir, f"{message_hash}.mp3")
            
            # Generate audio file if not cached
            if not os.path.exists(cache_file):
                tts = gTTS(text=message, lang='en', slow=False)
                tts.save(cache_file)
            
            # Play audio file
            pygame.mixer.music.load(cache_file)
            pygame.mixer.music.play()
            
            # Wait for playback to finish
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
                
        except Exception as e:
            self.logger.error(f"Error with GTTS: {e}")
            # Fallback to pyttsx3
            self.speak_message_pyttsx3(message)
    
    def speak_async(self, message):
        """Speak message in separate thread to avoid blocking"""
        if self.audio_thread and self.audio_thread.is_alive():
            return  # Skip if already speaking
        
        def speak_worker():
            if self.engine_type == "pyttsx3":
                self.speak_message_pyttsx3(message)
            else:
                self.speak_message_gtts(message)
        
        self.audio_thread = threading.Thread(target=speak_worker)
        self.audio_thread.daemon = True
        self.audio_thread.start()
    
    def process_detections(self, detections, spatial_info):
        """Process detections and provide audio feedback"""
        if not detections or not self.should_announce():
            return
        
        message = self.generate_message(detections, spatial_info)
        if message:
            self.logger.info(f"Audio message: {message}")
            self.speak_async(message)
            self.last_announcement = time.time()