import cv2
import numpy as np
from PIL import Image, ImageEnhance
import base64
import io
import gc
from typing import Tuple, Optional
from app.services.memory_manager import memory_manager

class ImageProcessor:
    def __init__(self, max_size: Tuple[int, int] = (768, 768)):
        self.max_size = max_size  # Reduced from 1024 to save memory
        self.jpeg_quality = 80  # Reduced quality for smaller files
    
    def preprocess_image(self, image_bytes: bytes) -> Tuple[bytes, dict]:
        try:
            memory_manager.log_memory_usage("Before image processing")
            
            # Open image with memory optimization
            with Image.open(io.BytesIO(image_bytes)) as image:
                original_size = image.size
                original_format = image.format
                
                # Convert to RGB if needed
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                
                # Resize first to save memory
                image = self._resize_image_optimized(image)
                
                # Light enhancement (reduced processing)
                image = self._enhance_image_light(image)
                
                # Save with optimized settings
                processed_bytes = io.BytesIO()
                image.save(
                    processed_bytes, 
                    format='JPEG', 
                    quality=self.jpeg_quality, 
                    optimize=True,
                    progressive=True  # Better compression
                )
                processed_bytes = processed_bytes.getvalue()
            
            # Force cleanup
            gc.collect()
            
            metadata = {
                'original_size': original_size,
                'processed_size': image.size,
                'original_format': original_format,
                'file_size_bytes': len(processed_bytes),
                'compression_ratio': len(image_bytes) / len(processed_bytes)
            }
            
            memory_manager.log_memory_usage("After image processing")
            return processed_bytes, metadata
            
        except Exception as e:
            gc.collect()  # Cleanup on error
            raise ValueError(f"Error processing image: {str(e)}")
    
    def _resize_image_optimized(self, image: Image.Image) -> Image.Image:
        """Optimized resizing with memory efficiency"""
        if image.size[0] <= self.max_size[0] and image.size[1] <= self.max_size[1]:
            return image
        
        # Use more memory-efficient resampling
        image.thumbnail(self.max_size, Image.Resampling.BILINEAR)  # Faster than LANCZOS
        return image
    
    def _enhance_image_light(self, image: Image.Image) -> Image.Image:
        """Light enhancement to reduce processing overhead"""
        # Minimal enhancement to save memory and processing time
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.05)  # Reduced from 1.1
        
        return image
    
    def image_to_base64(self, image_bytes: bytes) -> str:
        return base64.b64encode(image_bytes).decode('utf-8')
    
    def remove_background(self, image_bytes: bytes) -> bytes:
        """Background removal with memory optimization"""
        try:
            # Check memory before processing
            estimated_memory = self.get_memory_usage_estimate(image_bytes)
            if not memory_manager.check_memory_available(estimated_memory * 2):  # Need 2x for processing
                return image_bytes  # Skip background removal if low memory
            
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if image is None:
                return image_bytes
            
            # Resize image if too large for background processing
            height, width = image.shape[:2]
            if width * height > 1024 * 1024:  # 1MP limit for background removal
                scale = np.sqrt(1024 * 1024 / (width * height))
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                
                padding = 10  # Reduced padding
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = min(image.shape[1] - x, w + 2 * padding)
                h = min(image.shape[0] - y, h + 2 * padding)
                
                cropped = image[y:y+h, x:x+w]
                
                _, buffer = cv2.imencode('.jpg', cropped, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                
                # Cleanup
                del image, gray, thresh, nparr
                gc.collect()
                
                return buffer.tobytes()
            
            # Cleanup
            del image, gray, thresh, nparr
            gc.collect()
            return image_bytes
            
        except Exception as e:
            gc.collect()  # Cleanup on error
            return image_bytes
    
    def validate_image(self, image_bytes: bytes, max_size_mb: float = 5) -> bool:  # Reduced from 10MB to 5MB
        try:
            if len(image_bytes) > max_size_mb * 1024 * 1024:
                return False
            
            # Quick validation without loading full image into memory
            with Image.open(io.BytesIO(image_bytes)) as image:
                if image.size[0] < 100 or image.size[1] < 100:
                    return False
                
                # Check if image is too large (memory consideration)
                if image.size[0] * image.size[1] > 4096 * 4096:  # 16MP limit
                    return False
            
            return True
            
        except Exception:
            return False
    
    def get_memory_usage_estimate(self, image_bytes: bytes) -> float:
        """Estimate memory usage for processing this image (in GB)"""
        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                width, height = image.size
                channels = len(image.getbands())
                # Estimate: width * height * channels * bytes_per_pixel * processing_overhead
                estimated_bytes = width * height * channels * 4 * 3  # 4 bytes per pixel, 3x overhead
                return estimated_bytes / (1024**3)  # Convert to GB
        except Exception:
            return 0.1  # Default estimate