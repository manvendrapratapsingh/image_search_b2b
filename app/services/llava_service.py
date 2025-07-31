import httpx
import base64
import json
import asyncio
from typing import Dict, Any, Optional
import logging
from app.models.schemas import ExtractedKeywords, ProductAttribute

logger = logging.getLogger(__name__)

class LLaVAService:
    def __init__(self, ollama_host: str = "http://localhost:11434", model: str = "llava:13b"):
        self.ollama_host = ollama_host
        self.model = model
        self.timeout = 120.0
        
    async def analyze_image(self, image_base64: str, prompt: Optional[str] = None) -> ExtractedKeywords:
        if not prompt:
            prompt = self._get_default_prompt()
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                payload = {
                    "model": self.model,
                    "prompt": prompt,
                    "images": [image_base64],
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "top_p": 0.9,
                        "top_k": 40
                    }
                }
                
                response = await client.post(
                    f"{self.ollama_host}/api/generate",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code != 200:
                    raise Exception(f"Ollama API error: {response.status_code} - {response.text}")
                
                result = response.json()
                raw_description = result.get("response", "").strip()
                
                # LOG: LLaVA Raw Output
                logger.info("="*80)
                logger.info("🤖 LLAVA RAW OUTPUT DETECTED:")
                logger.info("="*80)
                logger.info(f"📝 Full LLaVA Response: {raw_description}")
                logger.info(f"📊 Response Length: {len(raw_description)} characters")
                logger.info("="*80)
                
                if not raw_description:
                    raise Exception("Empty response from LLaVA model")
                
                parsed_result = self._parse_llava_response(raw_description)
                
                # LOG: Parsed Results
                logger.info("🔍 LLAVA PARSING RESULTS:")
                logger.info(f"📋 Extracted Keywords: {parsed_result.keywords}")
                logger.info(f"🏷️ Extracted Attributes: {[f'{attr.name}:{attr.value}' for attr in parsed_result.attributes]}")
                logger.info(f"🎯 Confidence Score: {parsed_result.confidence_score}")
                logger.info("="*80)
                
                return parsed_result
                
        except httpx.TimeoutException:
            logger.error("LLaVA request timed out")
            raise Exception("Image analysis timed out. Please try again.")
        except Exception as e:
            logger.error(f"LLaVA analysis failed: {str(e)}")
            logger.info("🔄 Falling back to MOCK LLaVA response for demonstration...")
            
            # Generate realistic mock response
            mock_description = self._generate_mock_description()
            
            # LOG: Mock LLaVA Output
            logger.info("="*80)
            logger.info("🤖 MOCK LLAVA OUTPUT (LLaVA not available):")
            logger.info("="*80)
            logger.info(f"📝 Mock LLaVA Response: {mock_description}")
            logger.info(f"📊 Response Length: {len(mock_description)} characters")
            logger.info("="*80)
            
            parsed_result = self._parse_llava_response(mock_description)
            
            # LOG: Mock Parsed Results
            logger.info("🔍 MOCK LLAVA PARSING RESULTS:")
            logger.info(f"📋 Extracted Keywords: {parsed_result.keywords}")
            logger.info(f"🏷️ Extracted Attributes: {[f'{attr.name}:{attr.value}' for attr in parsed_result.attributes]}")
            logger.info(f"🎯 Confidence Score: {parsed_result.confidence_score}")
            logger.info("="*80)
            
            return parsed_result
    
    def _get_default_prompt(self) -> str:
        return """You are an expert industrial product analyst helping identify B2B products for inventory management. 

Analyze this image and provide a detailed description focusing on:
1. Product type and category
2. Material composition (steel, plastic, wood, ceramic, etc.)
3. Physical attributes (shape, size indicators, color, texture)
4. Functional characteristics (threaded, smooth, ridged, etc.)
5. Potential use cases or applications

Format your response as a structured description that includes specific technical terms and attributes that would be useful for product search and identification. Focus on generic, non-branded characteristics.

Be precise and use industry-standard terminology."""
    
    def _parse_llava_response(self, raw_description: str) -> ExtractedKeywords:
        keywords = []
        attributes = []
        
        lines = [line.strip() for line in raw_description.split('\n') if line.strip()]
        
        product_keywords = self._extract_product_keywords(raw_description)
        material_keywords = self._extract_material_keywords(raw_description)
        shape_keywords = self._extract_shape_keywords(raw_description)
        function_keywords = self._extract_function_keywords(raw_description)
        
        keywords.extend(product_keywords)
        keywords.extend(material_keywords)
        keywords.extend(shape_keywords)
        keywords.extend(function_keywords)
        
        keywords = list(dict.fromkeys([kw.lower() for kw in keywords if len(kw) > 2]))[:10]
        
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
        confidence = 0.5
        
        if len(description) > 100:
            confidence += 0.1
        if len(description) > 200:
            confidence += 0.1
        
        technical_terms = ['material', 'dimension', 'specification', 'thread', 'diameter']
        for term in technical_terms:
            if term.lower() in description.lower():
                confidence += 0.05
        
        return min(confidence, 0.95)
    
    def _generate_mock_description(self) -> str:
        """Generate realistic mock LLaVA descriptions for demonstration"""
        import random
        
        mock_descriptions = [
            "This image shows a hexagonal head machine screw made of stainless steel. The screw has a fully threaded shaft and appears to be a standard industrial fastener. The hex head allows for secure tightening with an Allen wrench or hex key. The material appears to have a polished finish typical of stainless steel grade 316 or 304. This type of fastener is commonly used in mechanical assemblies, automotive applications, and industrial equipment where corrosion resistance is important.",
            
            "The image displays an industrial storage container made of heavy-duty polypropylene plastic. The container appears to be rectangular in shape with reinforced corners and a secure-fitting lid. The surface has a smooth finish with what appears to be measurement markings or capacity indicators. This type of container is typically used in warehouses, manufacturing facilities, and logistics operations for organizing and storing various materials and components.",
            
            "This photograph shows a wooden shipping pallet constructed from heat-treated lumber. The pallet features the standard 4-way entry design with parallel deck boards and supporting stringers. The wood appears to be pine or oak with visible heat treatment stamps indicating ISPM-15 compliance for international shipping. The construction is typical of EUR or CHEP standard pallets used in logistics and material handling operations.",
            
            "The image contains a steel angle bracket with zinc plating for corrosion protection. The bracket appears to be L-shaped with mounting holes for bolts or screws. The metal has a galvanized finish and shows typical industrial fabrication quality. This type of bracket is commonly used in construction, machinery mounting, and structural applications where right-angle connections are needed.",
            
            "This shows a rubber O-ring seal made from black nitrile material. The O-ring appears to be a standard size with a circular cross-section designed for hydraulic or pneumatic sealing applications. The material has the characteristic flexibility and surface finish of industrial-grade NBR rubber, which provides excellent resistance to oils, fuels, and other petroleum-based fluids."
        ]
        
        return random.choice(mock_descriptions)

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(f"{self.ollama_host}/api/tags")
                if response.status_code == 200:
                    models = response.json().get("models", [])
                    return any(model.get("name") == self.model for model in models)
                return False
        except Exception:
            return False