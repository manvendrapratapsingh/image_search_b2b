import requests
import base64
import logging
from typing import Optional
import os
from app.models.schemas import ExtractedKeywords, ProductAttribute

logger = logging.getLogger(__name__)

class HuggingFaceLLaVAService:
    """
    LLaVA service using Hugging Face Inference API
    No local model loading required!
    """
    
    def __init__(self):
        self.api_key = os.getenv("HF_API_KEY")  # Get from environment
        self.model_url = "https://api-inference.huggingface.co/models/llava-hf/llava-v1.6-mistral-7b-hf"
        
        if not self.api_key:
            logger.warning("HF_API_KEY not set. Using public API (rate limited)")
        
        logger.info("HuggingFace LLaVA service initialized")
    
    async def analyze_image(self, image_base64: str, prompt: Optional[str] = None) -> ExtractedKeywords:
        """Analyze image using HF Inference API"""
        try:
            if not prompt:
                prompt = self._get_b2b_prompt()
            
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            
            # Prepare payload for HF API
            payload = {
                "inputs": {
                    "image": f"data:image/jpeg;base64,{image_base64}",
                    "text": prompt
                }
            }
            
            logger.info("🚀 Calling Hugging Face LLaVA API...")
            
            response = requests.post(
                self.model_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("generated_text", "")
                
                # Parse the response
                parsed_result = self._parse_llava_response(generated_text)
                logger.info(f"✅ HF API analysis completed: {len(parsed_result.keywords)} keywords")
                
                return parsed_result
            else:
                logger.error(f"HF API error: {response.status_code} - {response.text}")
                # Return fallback result
                return self._get_fallback_result()
        
        except Exception as e:
            logger.error(f"HF API request failed: {str(e)}")
            return self._get_fallback_result()
    
    def _get_b2b_prompt(self) -> str:
        """Optimized prompt for B2B product analysis"""
        return """Analyze this B2B product image and provide a detailed description focusing on:
1. Product type (fastener, container, tool, component, etc.)
2. Material (steel, plastic, aluminum, etc.)
3. Key features (size, shape, function, specifications)
4. Industrial applications

Be specific and use technical terminology."""
    
    def _parse_llava_response(self, raw_description: str) -> ExtractedKeywords:
        """Parse LLaVA response into structured format"""
        keywords = []
        attributes = []
        
        if not raw_description:
            return self._get_fallback_result()
        
        # Extract keywords using keyword extraction logic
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
        
        confidence_score = min(0.85, max(0.6, len(keywords) * 0.1))
        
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
            'pipe', 'tube', 'fitting', 'valve', 'coupling',
            'bearing', 'gear', 'pulley', 'belt', 'chain',
            'tool', 'wrench', 'hammer', 'drill', 'component'
        ]
        
        found_terms = []
        text_lower = text.lower()
        
        for term in product_terms:
            if term in text_lower:
                found_terms.append(term)
        
        return found_terms
    
    def _extract_material_keywords(self, text: str) -> list:
        """Extract material keywords"""
        materials = [
            'steel', 'stainless steel', 'aluminum', 'brass', 'copper', 'iron',
            'plastic', 'pvc', 'abs', 'nylon', 'polyethylene',
            'wood', 'ceramic', 'glass', 'rubber', 'silicone'
        ]
        
        found_materials = []
        text_lower = text.lower()
        
        for material in materials:
            if material in text_lower:
                found_materials.append(material)
        
        return found_materials
    
    def _extract_shape_keywords(self, text: str) -> list:
        """Extract shape keywords"""
        shapes = [
            'round', 'circular', 'square', 'rectangular', 'hexagonal',
            'cylindrical', 'flat', 'curved', 'threaded', 'smooth'
        ]
        
        found_shapes = []
        text_lower = text.lower()
        
        for shape in shapes:
            if shape in text_lower:
                found_shapes.append(shape)
        
        return found_shapes
    
    def _extract_function_keywords(self, text: str) -> list:
        """Extract function keywords"""
        functions = [
            'fastening', 'connecting', 'sealing', 'mounting',
            'storing', 'containing', 'supporting', 'lifting'
        ]
        
        found_functions = []
        text_lower = text.lower()
        
        for function in functions:
            if function in text_lower:
                found_functions.append(function)
        
        return found_functions
    
    def _get_fallback_result(self) -> ExtractedKeywords:
        """Fallback result when API fails"""
        return ExtractedKeywords(
            keywords=["product", "b2b", "industrial"],
            attributes=[],
            raw_description="Unable to analyze image - API unavailable",
            confidence_score=0.3
        )
    
    async def health_check(self) -> bool:
        """Check if HF API is available"""
        try:
            response = requests.get(
                "https://huggingface.co/api/models/llava-hf/llava-v1.6-mistral-7b-hf",
                timeout=5
            )
            return response.status_code == 200
        except:
            return False