import torch
import gc
import base64
import io
import logging
from typing import Optional, Dict, Any
from PIL import Image
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration, BitsAndBytesConfig
import threading
from app.models.schemas import ExtractedKeywords, ProductAttribute
from app.services.memory_manager import memory_manager

logger = logging.getLogger(__name__)

class QuantizedLLaVAService:
    """
    Optimized LLaVA service with 4-bit quantization for M3 Pro MacBook (18GB RAM)
    Falls back to this when Ollama is unavailable or memory constrained
    """
    
    def __init__(self, model_name: str = "llava-hf/llava-v1.6-mistral-7b-hf"):
        self.model_name = model_name
        self.model = None
        self.processor = None
        self._lock = threading.Lock()
        self._model_loaded = False
        self.device = self._get_optimal_device()
        self.use_quantization = self._check_quantization_support()
        
        # Quantization config for memory efficiency (only if supported)
        if self.use_quantization:
            self.quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
        else:
            self.quantization_config = None
            logger.warning("⚠️ Quantization not supported on this device, using regular precision")
        
        logger.info(f"QuantizedLLaVAService initialized with device: {self.device}")
    
    def _get_optimal_device(self) -> str:
        """Determine the best device for inference"""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    
    def _check_quantization_support(self) -> bool:
        """Check if quantization is supported on current device"""
        try:
            # Import here to catch the error gracefully
            from transformers import BitsAndBytesConfig
            
            # Check if we're on macOS with MPS
            if self.device == "mps":
                # bitsandbytes doesn't support MPS yet
                return False
            elif self.device == "cuda":
                # CUDA should work with bitsandbytes
                return True
            else:
                # CPU quantization might not be supported
                return False
        except ImportError as e:
            logger.warning(f"BitsAndBytesConfig import failed: {e}")
            return False
        except Exception as e:
            logger.warning(f"Quantization check failed: {e}")
            return False
    
    def _load_model_if_needed(self):
        """Load model with memory optimization"""
        if self._model_loaded:
            return
        
        with self._lock:
            if self._model_loaded:
                return
            
            try:
                memory_manager.log_memory_usage("Before model loading")
                
                # Check available memory
                if not memory_manager.check_memory_available(4.0):  # Need ~4GB
                    memory_manager.aggressive_cleanup()
                
                logger.info(f"Loading quantized LLaVA model: {self.model_name}")
                
                # Load processor (lightweight)
                self.processor = LlavaNextProcessor.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16
                )
                
                # Load model with or without quantization based on support
                load_kwargs = {
                    "torch_dtype": torch.float16,
                    "low_cpu_mem_usage": True,
                    "trust_remote_code": True
                }
                
                if self.use_quantization and self.quantization_config is not None:
                    load_kwargs["quantization_config"] = self.quantization_config
                    load_kwargs["device_map"] = "auto"
                else:
                    # Load without quantization for MPS/unsupported devices
                    logger.info("Loading model without quantization for MPS compatibility")
                
                self.model = LlavaNextForConditionalGeneration.from_pretrained(
                    self.model_name,
                    **load_kwargs
                )
                
                # Move to device if not using device_map
                if not self.use_quantization:
                    self.model = self.model.to(self.device)
                
                self._model_loaded = True
                memory_manager.log_memory_usage("After model loading")
                logger.info("✅ Quantized LLaVA model loaded successfully")
                
            except Exception as e:
                logger.error(f"Failed to load quantized model: {str(e)}")
                self._cleanup_model()
                raise
    
    def _cleanup_model(self):
        """Unload model to free memory"""
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
            if self.processor is not None:
                del self.processor
                self.processor = None
            
            self._model_loaded = False
            memory_manager.aggressive_cleanup()
            logger.info("Model unloaded and memory cleaned")
    
    async def analyze_image(self, image_base64: str, prompt: Optional[str] = None) -> ExtractedKeywords:
        """Analyze image with quantized model"""
        try:
            memory_manager.log_memory_usage("Before inference")
            
            # Load model if not already loaded
            self._load_model_if_needed()
            
            if not prompt:
                prompt = self._get_optimized_prompt()
            
            # Decode and prepare image
            image_bytes = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # Resize image to reduce memory usage
            max_size = 768  # Reduced from 1024
            if max(image.size) > max_size:
                image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
            
            # Prepare inputs
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image},
                    ],
                },
            ]
            
            prompt_text = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = self.processor(
                prompt_text, 
                image, 
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512  # Limit input length
            )
            
            # Move inputs to device
            if self.device != "cpu":
                inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
            
            # Generate response with memory-optimized settings
            with torch.no_grad():
                with torch.autocast(device_type=self.device.replace("mps", "cpu"), dtype=torch.float16):
                    output = self.model.generate(
                        **inputs,
                        max_new_tokens=200,  # Reduced from 512
                        do_sample=True,
                        temperature=0.3,
                        top_p=0.9,
                        pad_token_id=self.processor.tokenizer.eos_token_id,
                        use_cache=False  # Disable KV cache to save memory
                    )
            
            # Decode response
            response = self.processor.decode(output[0], skip_special_tokens=True)
            
            # Extract the generated part (after the prompt)
            generated_text = response.split("ASSISTANT:")[-1].strip()
            
            memory_manager.log_memory_usage("After inference")
            
            # Clean up tensors
            del inputs, output
            if self.device != "cpu":
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # Parse the response
            parsed_result = self._parse_llava_response(generated_text)
            
            logger.info(f"✅ Quantized inference completed: {len(parsed_result.keywords)} keywords extracted")
            
            return parsed_result
            
        except Exception as e:
            logger.error(f"Quantized inference failed: {str(e)}")
            # Clean up on error
            memory_manager.aggressive_cleanup()
            raise
    
    def _get_optimized_prompt(self) -> str:
        """Optimized prompt for memory-constrained inference"""
        return """Analyze this B2B product image. Provide a concise description focusing on:
1. Product type (screw, container, tool, etc.)
2. Material (steel, plastic, wood, etc.)
3. Key attributes (size, shape, color, function)

Be specific and use technical terms. Keep response under 150 words."""
    
    def _parse_llava_response(self, raw_description: str) -> ExtractedKeywords:
        """Parse LLaVA response into structured format"""
        keywords = []
        attributes = []
        
        # Extract keywords using the same logic as original service
        product_keywords = self._extract_product_keywords(raw_description)
        material_keywords = self._extract_material_keywords(raw_description)
        shape_keywords = self._extract_shape_keywords(raw_description)
        function_keywords = self._extract_function_keywords(raw_description)
        
        keywords.extend(product_keywords)
        keywords.extend(material_keywords)
        keywords.extend(shape_keywords)
        keywords.extend(function_keywords)
        
        # Remove duplicates and limit
        keywords = list(dict.fromkeys([kw.lower() for kw in keywords if len(kw) > 2]))[:10]
        
        # Create attributes
        for material in material_keywords:
            attributes.append(ProductAttribute(name="material", value=material, confidence=0.8))
        
        for shape in shape_keywords:
            attributes.append(ProductAttribute(name="shape", value=shape, confidence=0.7))
            
        for func in function_keywords:
            attributes.append(ProductAttribute(name="function", value=func, confidence=0.6))
        
        confidence_score = self._calculate_confidence(raw_description)
        
        return ExtractedKeywords(
            keywords=keywords,
            attributes=attributes,
            raw_description=raw_description,
            confidence_score=confidence_score
        )
    
    def _extract_product_keywords(self, text: str) -> list:
        """Extract product-related keywords"""
        product_terms = [
            'screw', 'bolt', 'nut', 'washer', 'nail', 'rivet', 'fastener',
            'container', 'box', 'case', 'tray', 'bin', 'storage',
            'pallet', 'crate', 'drum', 'barrel', 'tank',
            'pipe', 'tube', 'fitting', 'valve', 'coupling',
            'bearing', 'gear', 'pulley', 'belt', 'chain',
            'plate', 'sheet', 'bar', 'rod', 'beam',
            'tool', 'wrench', 'hammer', 'drill', 'bit',
            'gasket', 'seal', 'o-ring', 'hose', 'cable'
        ]
        
        found_terms = []
        text_lower = text.lower()
        
        for term in product_terms:
            if term in text_lower:
                found_terms.append(term)
        
        return found_terms
    
    def _extract_material_keywords(self, text: str) -> list:
        """Extract material-related keywords"""
        materials = [
            'steel', 'stainless steel', 'aluminum', 'brass', 'copper', 'iron',
            'plastic', 'pvc', 'abs', 'nylon', 'polyethylene', 'polypropylene',
            'wood', 'oak', 'pine', 'plywood', 'mdf',
            'ceramic', 'porcelain', 'glass', 'fiberglass',
            'rubber', 'silicone', 'vinyl', 'leather',
            'carbon fiber', 'titanium', 'zinc', 'nickel'
        ]
        
        found_materials = []
        text_lower = text.lower()
        
        for material in materials:
            if material in text_lower:
                found_materials.append(material)
        
        return found_materials
    
    def _extract_shape_keywords(self, text: str) -> list:
        """Extract shape-related keywords"""
        shapes = [
            'round', 'circular', 'square', 'rectangular', 'hexagonal', 'octagonal',
            'cylindrical', 'conical', 'spherical', 'flat', 'curved',
            'threaded', 'smooth', 'ridged', 'grooved', 'perforated',
            'hollow', 'solid', 'tapered', 'flanged'
        ]
        
        found_shapes = []
        text_lower = text.lower()
        
        for shape in shapes:
            if shape in text_lower:
                found_shapes.append(shape)
        
        return found_shapes
    
    def _extract_function_keywords(self, text: str) -> list:
        """Extract function-related keywords"""
        functions = [
            'fastening', 'connecting', 'sealing', 'insulating', 'supporting',
            'mounting', 'clamping', 'gripping', 'cutting', 'drilling',
            'measuring', 'lifting', 'carrying', 'storing', 'containing'
        ]
        
        found_functions = []
        text_lower = text.lower()
        
        for function in functions:
            if function in text_lower:
                found_functions.append(function)
        
        return found_functions
    
    def _calculate_confidence(self, description: str) -> float:
        """Calculate confidence score"""
        confidence = 0.6  # Base confidence for quantized model
        
        if len(description) > 50:
            confidence += 0.1
        if len(description) > 100:
            confidence += 0.1
        
        technical_terms = ['material', 'dimension', 'specification', 'thread', 'diameter']
        for term in technical_terms:
            if term.lower() in description.lower():
                confidence += 0.05
        
        return min(confidence, 0.9)
    
    def health_check(self) -> bool:
        """Check if quantized model can be loaded"""
        try:
            return memory_manager.check_memory_available(3.0)  # Need ~3GB minimum
        except Exception:
            return False
    
    def __del__(self):
        """Cleanup when service is destroyed"""
        try:
            self._cleanup_model()
        except:
            pass