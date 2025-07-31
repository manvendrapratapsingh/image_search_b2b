import cv2
import numpy as np
from PIL import Image, ImageEnhance
import base64
import io
from typing import Tuple, Optional

class ImageProcessor:
    def __init__(self, max_size: Tuple[int, int] = (1024, 1024)):
        self.max_size = max_size
    
    def preprocess_image(self, image_bytes: bytes) -> Tuple[bytes, dict]:
        try:
            image = Image.open(io.BytesIO(image_bytes))
            
            original_size = image.size
            original_format = image.format
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            image = self._resize_image(image)
            image = self._enhance_image(image)
            
            processed_bytes = io.BytesIO()
            image.save(processed_bytes, format='JPEG', quality=85, optimize=True)
            processed_bytes = processed_bytes.getvalue()
            
            metadata = {
                'original_size': original_size,
                'processed_size': image.size,
                'original_format': original_format,
                'file_size_bytes': len(processed_bytes)
            }
            
            return processed_bytes, metadata
            
        except Exception as e:
            raise ValueError(f"Error processing image: {str(e)}")
    
    def _resize_image(self, image: Image.Image) -> Image.Image:
        if image.size[0] <= self.max_size[0] and image.size[1] <= self.max_size[1]:
            return image
        
        image.thumbnail(self.max_size, Image.Resampling.LANCZOS)
        return image
    
    def _enhance_image(self, image: Image.Image) -> Image.Image:
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.1)
        
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.05)
        
        return image
    
    def image_to_base64(self, image_bytes: bytes) -> str:
        return base64.b64encode(image_bytes).decode('utf-8')
    
    def remove_background(self, image_bytes: bytes) -> bytes:
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                padding = 20
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(image.shape[1] - x, w + 2 * padding)
                h = min(image.shape[0] - y, h + 2 * padding)
                
                cropped = image[y:y+h, x:x+w]
                
                _, buffer = cv2.imencode('.jpg', cropped)
                return buffer.tobytes()
            
            return image_bytes
            
        except Exception:
            return image_bytes
    
    def validate_image(self, image_bytes: bytes, max_size_mb: float = 10) -> bool:
        try:
            if len(image_bytes) > max_size_mb * 1024 * 1024:
                return False
            
            image = Image.open(io.BytesIO(image_bytes))
            
            if image.size[0] < 100 or image.size[1] < 100:
                return False
            
            return True
            
        except Exception:
            return False