"""
Class detection and parameter profile selection.

Implements simple heuristics for detecting object class from images
and applying appropriate parameter profiles.
"""
from typing import Optional
from PIL import Image
import numpy as np

from logger_config import logger
from config.settings import ClassProfile


class ClassDetector:
    """
    Lightweight class detector for parameter profile selection.
    Uses simple heuristics to detect object category.
    """
    
    # Keywords to look for in potential metadata or filename
    CLASS_KEYWORDS = {
        'chair': ['chair', 'seat', 'stool'],
        'table': ['table', 'desk'],
        'sofa': ['sofa', 'couch'],
        'car': ['car', 'vehicle', 'auto'],
        'airplane': ['airplane', 'plane', 'aircraft'],
        'lamp': ['lamp', 'light'],
    }
    
    def __init__(self, class_profiles: dict[str, ClassProfile]):
        self.class_profiles = class_profiles
        logger.info(f"ClassDetector initialized with {len(class_profiles)} profiles")
    
    def detect_class_from_metadata(self, image: Image.Image, prompt: Optional[str] = None) -> Optional[str]:
        """
        Detect class from image metadata or prompt.
        
        Args:
            image: Input PIL Image
            prompt: Optional text prompt
            
        Returns:
            Detected class name or None
        """
        # Check prompt if available
        if prompt:
            prompt_lower = prompt.lower()
            for class_name, keywords in self.CLASS_KEYWORDS.items():
                if any(keyword in prompt_lower for keyword in keywords):
                    logger.info(f"Detected class '{class_name}' from prompt")
                    return class_name
        
        # Check image filename if available
        if hasattr(image, 'filename') and image.filename:
            filename_lower = image.filename.lower()
            for class_name, keywords in self.CLASS_KEYWORDS.items():
                if any(keyword in filename_lower for keyword in keywords):
                    logger.info(f"Detected class '{class_name}' from filename")
                    return class_name
        
        return None
    
    def detect_class_from_shape(self, image: Image.Image) -> Optional[str]:
        """
        Detect class from image shape heuristics.
        Simple aspect ratio and complexity checks.
        
        Args:
            image: Input PIL Image
            
        Returns:
            Detected class name or None
        """
        width, height = image.size
        aspect_ratio = width / height if height > 0 else 1.0
        
        # Convert to numpy for analysis
        img_array = np.array(image.convert('RGB'))
        
        # Check if image has alpha channel
        if image.mode == 'RGBA':
            alpha = np.array(image)[:, :, 3]
            # Calculate fill ratio (non-transparent pixels)
            fill_ratio = np.sum(alpha > 128) / (width * height) if (width * height) > 0 else 0
        else:
            fill_ratio = 1.0
        
        # Simple heuristics based on aspect ratio and fill
        if 1.5 < aspect_ratio < 3.0 and fill_ratio < 0.4:
            # Wide and sparse - likely vehicle
            return 'car'
        elif 0.7 < aspect_ratio < 1.3 and fill_ratio > 0.5:
            # Square-ish and dense - likely furniture
            return 'chair'
        
        return None
    
    def get_profile_for_class(self, class_name: Optional[str]) -> ClassProfile:
        """
        Get parameter profile for detected class.
        Falls back to 'default' profile if class not found.
        
        Args:
            class_name: Detected class name or None
            
        Returns:
            ClassProfile for the class
        """
        if class_name and class_name in self.class_profiles:
            logger.info(f"Using class profile: {class_name}")
            return self.class_profiles[class_name]
        
        # Fallback to default
        if 'default' in self.class_profiles:
            logger.info("Using default class profile")
            return self.class_profiles['default']
        
        # Return empty profile if no default
        logger.warning("No class profile found, using system defaults")
        return ClassProfile()
    
    def detect_and_get_profile(self, image: Image.Image, prompt: Optional[str] = None) -> tuple[Optional[str], ClassProfile]:
        """
        Detect class and return appropriate profile.
        
        Args:
            image: Input PIL Image
            prompt: Optional text prompt
            
        Returns:
            Tuple of (detected_class, profile)
        """
        # Try metadata detection first
        detected_class = self.detect_class_from_metadata(image, prompt)
        
        # Fallback to shape detection if needed
        if not detected_class:
            detected_class = self.detect_class_from_shape(image)
        
        profile = self.get_profile_for_class(detected_class)
        
        return detected_class, profile

