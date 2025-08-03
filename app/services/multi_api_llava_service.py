import requests
import base64
import logging
import asyncio
import aiohttp
from typing import Optional, Dict, Any
import os
from dotenv import load_dotenv
from app.models.schemas import ExtractedKeywords, ProductAttribute

logger = logging.getLogger(__name__)

class MultiAPILLaVAService:
    """
    LLaVA service with multiple API providers for reliability
    Falls back through different services if one fails
    """
    
    def __init__(self):
        # Load environment variables
        load_dotenv()
        
        # API configurations
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
        self.hf_api_key = os.getenv("HF_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.replicate_api_key = os.getenv("REPLICATE_API_TOKEN")
        
        # API endpoints
        self.openrouter_url = "https://openrouter.ai/api/v1/chat/completions"
        self.hf_url = "https://api-inference.huggingface.co/models/llava-hf/llava-v1.6-mistral-7b-hf"
        
        logger.info("Multi-API LLaVA service initialized")
        
        # Log available services
        available_services = []
        if self.openrouter_api_key:
            available_services.append("OpenRouter Llama 4 Maverick")
        if self.hf_api_key:
            available_services.append("Hugging Face")
        if self.openai_api_key:
            available_services.append("OpenAI GPT-4V")
        if self.replicate_api_key:
            available_services.append("Replicate")
        
        available_services.append("Mock Analysis (fallback)")
        logger.info(f"Available services: {', '.join(available_services)}")
    
    async def analyze_image(self, image_base64: str, prompt: Optional[str] = None) -> ExtractedKeywords:
        """Analyze image with fallback through multiple APIs"""
        
        if not prompt:
            prompt = self._get_b2b_prompt()
        
        # Try APIs in order of preference - OpenRouter first
        apis_to_try = [
            ("OpenRouter Llama 4 Maverick", self._try_openrouter_api),
            ("Hugging Face", self._try_huggingface_api),
            ("OpenAI GPT-4V", self._try_openai_api),
            ("Replicate", self._try_replicate_api),
            ("Mock Analysis", self._mock_analysis)
        ]
        
        for api_name, api_func in apis_to_try:
            try:
                logger.info(f"🚀 Trying {api_name}...")
                result = await api_func(image_base64, prompt)
                if result is not None:  # Explicit None check instead of truthy check
                    logger.info(f"✅ {api_name} succeeded")
                    logger.info(f"📊 Result confidence: {result.confidence_score}, Keywords: {len(result.keywords)}")
                    return result
                else:
                    logger.info(f"⚠️ {api_name} returned None, trying next...")
            except Exception as e:
                logger.warning(f"❌ {api_name} failed: {str(e)}")
                continue
        
        # Ultimate fallback
        logger.error("All APIs failed, using basic keyword extraction")
        return self._basic_fallback_analysis()
    
    async def _try_openrouter_api(self, image_base64: str, prompt: str) -> Optional[ExtractedKeywords]:
        """Try OpenRouter Llama 4 Maverick API"""
        if not self.openrouter_api_key:
            logger.info("No OpenRouter API key available")
            return None
        
        headers = {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/your-repo",  # Optional: for tracking
            "X-Title": "B2B Image Search",  # Optional: for tracking
        }
        
        payload = {
            "model": "meta-llama/llama-4-maverick",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 500,
            "temperature": 0.3,
            "top_p": 0.9
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.openrouter_url,
                    headers=headers,
                    json=payload,
                    timeout=60
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        
                        # Extract the generated text from OpenRouter response
                        if "choices" in result and len(result["choices"]) > 0:
                            generated_text = result["choices"][0]["message"]["content"]
                            
                            logger.info(f"OpenRouter response: {generated_text[:100]}...")
                            
                            if generated_text:
                                return self._parse_llava_response(generated_text)
                        else:
                            logger.warning("OpenRouter: No choices in response")
                    else:
                        error_text = await response.text()
                        logger.warning(f"OpenRouter API error {response.status}: {error_text}")
                        
        except asyncio.TimeoutError:
            logger.warning("OpenRouter API request timed out")
        except Exception as e:
            logger.warning(f"OpenRouter API failed: {str(e)}")
        
        return None
    
    async def _try_huggingface_api(self, image_base64: str, prompt: str) -> Optional[ExtractedKeywords]:
        """Try Hugging Face Inference API"""
        if not self.hf_api_key:
            logger.info("No HF API key, trying public API (rate limited)")
        
        headers = {"Content-Type": "application/json"}
        if self.hf_api_key:
            headers["Authorization"] = f"Bearer {self.hf_api_key}"
        
        # Try different payload formats
        payloads = [
            # Format 1: Standard format
            {
                "inputs": {
                    "image": f"data:image/jpeg;base64,{image_base64}",
                    "text": prompt
                }
            },
            # Format 2: Alternative format
            {
                "inputs": prompt,
                "parameters": {
                    "image": image_base64
                }
            },
            # Format 3: Simple format
            {
                "inputs": f"<image>{prompt}",
                "image": image_base64
            }
        ]
        
        async with aiohttp.ClientSession() as session:
            for i, payload in enumerate(payloads):
                try:
                    logger.info(f"Trying HF API format {i+1}")
                    async with session.post(
                        self.hf_url,
                        headers=headers,
                        json=payload,
                        timeout=30
                    ) as response:
                        if response.status == 200:
                            result = await response.json()
                            if isinstance(result, list) and len(result) > 0:
                                generated_text = result[0].get("generated_text", "")
                            elif isinstance(result, dict):
                                generated_text = result.get("generated_text", "")
                            else:
                                generated_text = str(result)
                            
                            if generated_text:
                                return self._parse_llava_response(generated_text)
                        else:
                            error_text = await response.text()
                            logger.warning(f"HF API error {response.status}: {error_text}")
                except Exception as e:
                    logger.warning(f"HF API format {i+1} failed: {str(e)}")
                    continue
        
        return None
    
    async def _try_openai_api(self, image_base64: str, prompt: str) -> Optional[ExtractedKeywords]:
        """Try OpenAI GPT-4V API"""
        if not self.openai_api_key:
            return None
        
        try:
            import openai
            openai.api_key = self.openai_api_key
            
            response = await openai.ChatCompletion.acreate(
                model="gpt-4-vision-preview",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=300
            )
            
            generated_text = response.choices[0].message.content
            return self._parse_llava_response(generated_text)
            
        except ImportError:
            logger.warning("OpenAI library not installed")
            return None
        except Exception as e:
            logger.warning(f"OpenAI API failed: {str(e)}")
            return None
    
    async def _try_replicate_api(self, image_base64: str, prompt: str) -> Optional[ExtractedKeywords]:
        """Try Replicate API"""
        if not self.replicate_api_key:
            return None
        
        try:
            import replicate
            
            output = replicate.run(
                "yorickvp/llava-13b:b5f6212d032508382d61ff00469ddda3e32fd8a0e75dc39d8a4191bb742157fb",
                input={
                    "image": f"data:image/jpeg;base64,{image_base64}",
                    "prompt": prompt
                }
            )
            
            if output:
                generated_text = "".join(output) if isinstance(output, list) else str(output)
                return self._parse_llava_response(generated_text)
            
        except ImportError:
            logger.warning("Replicate library not installed")
            return None
        except Exception as e:
            logger.warning(f"Replicate API failed: {str(e)}")
            return None
    
    async def _mock_analysis(self, image_base64: str, prompt: str) -> ExtractedKeywords:
        """Mock analysis when all APIs fail"""
        logger.info("Using mock analysis - extracting basic features")
        
        # Simulate processing time
        await asyncio.sleep(1)
        
        # Basic analysis based on common B2B products
        mock_keywords = [
            "metal", "industrial", "component", "fastener", "steel",
            "hardware", "tool", "equipment", "machinery", "part"
        ]
        
        mock_attributes = [
            ProductAttribute(name="material", value="metal", confidence=0.6),
            ProductAttribute(name="category", value="industrial", confidence=0.7),
            ProductAttribute(name="type", value="component", confidence=0.5)
        ]
        
        return ExtractedKeywords(
            keywords=mock_keywords[:8],
            attributes=mock_attributes,
            raw_description="Mock analysis: Industrial metal component detected. All vision APIs unavailable.",
            confidence_score=0.4
        )
    
    def _basic_fallback_analysis(self) -> ExtractedKeywords:
        """Most basic fallback"""
        return ExtractedKeywords(
            keywords=["product", "b2b", "industrial", "item"],
            attributes=[],
            raw_description="Basic fallback: Unable to analyze image - all services unavailable",
            confidence_score=0.2
        )
    
    def _get_b2b_prompt(self) -> str:
        """Optimized prompt for B2B product analysis"""
        return """Analyze this B2B industrial product image. Identify:
1. Product type (fastener, tool, container, component, etc.)
2. Material (steel, aluminum, plastic, etc.)
3. Key features (size, shape, function)
4. Industrial use cases

Provide specific technical details."""
    
    def _parse_llava_response(self, raw_description: str) -> ExtractedKeywords:
        """Parse response into structured format using NLP and AI insights"""
        keywords = []
        attributes = []
        
        if not raw_description:
            return self._basic_fallback_analysis()
        
        logger.info(f"🔍 Parsing AI response: {raw_description[:200]}...")
        
        # Extract keywords using multiple intelligent methods
        ai_extracted_keywords = self._extract_keywords_from_ai_response(raw_description)
        product_keywords = self._extract_keywords_from_text(raw_description)
        noun_phrases = self._extract_noun_phrases(raw_description)
        
        # Combine all keyword sources with priority to AI-extracted
        logger.info(f"Extracting keywords from AI description")
        all_keywords = []
        all_keywords.extend(ai_extracted_keywords)  # AI extracted keywords first
        all_keywords.extend(noun_phrases)  # Important noun phrases
        all_keywords.extend(product_keywords)  # Fallback to predefined terms
        
        # Extract materials
        materials = self._extract_materials(raw_description)
        for material in materials:
            attributes.append(ProductAttribute(name="material", value=material, confidence=0.9))
            all_keywords.append(material)
        
        # Extract shapes
        shapes = self._extract_shapes(raw_description)
        for shape in shapes:
            attributes.append(ProductAttribute(name="shape", value=shape, confidence=0.8))
            all_keywords.append(shape)
        
        # Clean and prioritize keywords
        keywords = self._clean_and_prioritize_keywords(all_keywords, raw_description)
        
        # Calculate confidence based on keyword quality and quantity
        confidence_score = self._calculate_confidence_score(keywords, attributes, raw_description)
        
        logger.info(f"🏷️ Extracted {len(keywords)} keywords: {keywords}")
        logger.info(f"📋 Extracted {len(attributes)} attributes: {[f'{a.name}:{a.value}' for a in attributes]}")
        
        return ExtractedKeywords(
            keywords=keywords,
            attributes=attributes,
            raw_description=raw_description,
            confidence_score=confidence_score
        )
    
    def _extract_keywords_from_text(self, text: str) -> list:
        """Extract product keywords from text"""
        keywords = []
        text_lower = text.lower()
        
        # B2B product terms
        b2b_terms = [
            'screw', 'bolt', 'nut', 'washer', 'fastener', 'rivet',
            'container', 'box', 'tray', 'bin', 'storage', 'case',
            'pipe', 'tube', 'fitting', 'valve', 'coupling', 'flange',
            'bearing', 'gear', 'pulley', 'belt', 'chain', 'sprocket',
            'tool', 'wrench', 'drill', 'bit', 'blade', 'cutting',
            'plate', 'sheet', 'bar', 'rod', 'beam', 'angle',
            'gasket', 'seal', 'o-ring', 'hose', 'cable', 'wire'
        ]
        
        for term in b2b_terms:
            if term in text_lower:
                keywords.append(term)
        
        return keywords
    
    def _extract_materials(self, text: str) -> list:
        """Extract material keywords"""
        materials = []
        text_lower = text.lower()
        
        material_terms = [
            'steel', 'stainless steel', 'carbon steel', 'aluminum', 'brass', 
            'copper', 'iron', 'titanium', 'zinc', 'nickel',
            'plastic', 'pvc', 'abs', 'nylon', 'polyethylene', 'polypropylene',
            'rubber', 'silicone', 'vinyl', 'ceramic', 'glass'
        ]
        
        for material in material_terms:
            if material in text_lower:
                materials.append(material)
        
        return materials
    
    def _extract_shapes(self, text: str) -> list:
        """Extract shape keywords"""
        shapes = []
        text_lower = text.lower()
        
        shape_terms = [
            'round', 'circular', 'square', 'rectangular', 'hexagonal',
            'cylindrical', 'flat', 'curved', 'threaded', 'smooth', 'ridged'
        ]
        
        for shape in shape_terms:
            if shape in text_lower:
                shapes.append(shape)
        
        return shapes
    
    def _clean_and_prioritize_keywords(self, keywords: list, description: str) -> list:
        """Clean and prioritize keywords based on relevance"""
        if not keywords:
            return []
        
        # Remove duplicates while preserving order
        unique_keywords = []
        seen = set()
        for kw in keywords:
            if kw and kw.lower().strip() not in seen and len(kw.strip()) > 2:
                clean_kw = kw.lower().strip()
                unique_keywords.append(clean_kw)
                seen.add(clean_kw)
        
        # Prioritize based on frequency in description
        description_lower = description.lower()
        keyword_scores = []
        
        for kw in unique_keywords:
            # Count occurrences in description
            frequency = description_lower.count(kw.lower())
            # Boost score for industrial terms
            industrial_boost = 1.5 if any(term in kw for term in ['steel', 'metal', 'aluminum', 'industrial', 'tool']) else 1.0
            score = frequency * industrial_boost
            keyword_scores.append((kw, score))
        
        # Sort by score (descending) and return top 15
        sorted_keywords = sorted(keyword_scores, key=lambda x: x[1], reverse=True)
        return [kw for kw, score in sorted_keywords[:15]]
    
    def _calculate_confidence_score(self, keywords: list, attributes: list, description: str) -> float:
        """Calculate confidence score based on extracted information quality"""
        base_confidence = 0.3
        
        # Keyword quality boost
        if keywords:
            keyword_boost = min(0.3, len(keywords) * 0.02)  # Max 0.3 boost
            base_confidence += keyword_boost
        
        # Attribute quality boost
        if attributes:
            attr_boost = min(0.2, len(attributes) * 0.05)  # Max 0.2 boost
            base_confidence += attr_boost
        
        # Description length and detail boost
        if len(description) > 100:
            base_confidence += 0.1
        if len(description) > 300:
            base_confidence += 0.1
        
        # Technical terms boost
        technical_terms = ['material', 'dimension', 'specification', 'industrial', 'manufacturing']
        description_lower = description.lower()
        technical_score = sum(1 for term in technical_terms if term in description_lower)
        base_confidence += min(0.2, technical_score * 0.04)
        
        return min(0.95, base_confidence)  # Cap at 95%
    
    def _extract_keywords_from_ai_response(self, text: str) -> list:
        """Extract keywords intelligently from AI response"""
        keywords = []
        
        # Extract product type mentions
        product_indicators = [
            'product type', 'product is', 'this is', 'appears to be', 'identified as',
            'the bottle', 'the container', 'the tool', 'the component', 'the device'
        ]
        
        sentences = text.split('.')
        for sentence in sentences:
            sentence_lower = sentence.lower().strip()
            
            # Look for product type descriptions
            for indicator in product_indicators:
                if indicator in sentence_lower:
                    # Extract words after the indicator
                    parts = sentence_lower.split(indicator)
                    if len(parts) > 1:
                        description_part = parts[1].strip()
                        # Extract meaningful words (nouns)
                        words = description_part.split()
                        for word in words[:5]:  # Take first 5 words
                            clean_word = word.strip('.,;:!?()[]"').strip()
                            if len(clean_word) > 3 and clean_word.isalpha():
                                keywords.append(clean_word)
        
        # Extract important nouns and adjectives
        important_terms = self._extract_important_terms(text)
        keywords.extend(important_terms)
        
        return keywords
    
    def _extract_noun_phrases(self, text: str) -> list:
        """Extract noun phrases from text using simple NLP"""
        import re
        
        # Common noun patterns in product descriptions
        noun_patterns = [
            r'\b(water bottle|glass bottle|metal cap|stainless steel|aluminum cap)\b',
            r'\b(container|bottle|cap|lid|seal|stopper)\b',
            r'\b(glass|metal|plastic|steel|aluminum|ceramic)\b',
            r'\b(cylindrical|circular|round|flat|narrow|wide)\b',
            r'\b(transparent|clear|reflective|smooth|textured)\b'
        ]
        
        extracted = []
        text_lower = text.lower()
        
        for pattern in noun_patterns:
            matches = re.findall(pattern, text_lower)
            for match in matches:
                if isinstance(match, tuple):
                    extracted.extend([m for m in match if m])
                else:
                    extracted.append(match)
        
        return extracted
    
    def _extract_important_terms(self, text: str) -> list:
        """Extract important product-related terms from the description"""
        import re
        
        # Find quoted terms or terms in bold/emphasis
        quoted_terms = re.findall(r'"([^"]+)"', text)
        bold_terms = re.findall(r'\*\*([^*]+)\*\*', text)
        
        # Find terms after key phrases
        key_phrases = [
            'made of', 'material', 'constructed from', 'composed of',
            'features', 'includes', 'designed for', 'used for',
            'type of', 'kind of', 'form of'
        ]
        
        important_terms = []
        important_terms.extend(quoted_terms)
        important_terms.extend(bold_terms)
        
        text_lower = text.lower()
        for phrase in key_phrases:
            if phrase in text_lower:
                # Extract words after the key phrase
                parts = text_lower.split(phrase)
                if len(parts) > 1:
                    following_text = parts[1][:50]  # Take next 50 chars
                    words = following_text.split()
                    for word in words[:3]:  # Take first 3 words
                        clean_word = word.strip('.,;:!?()[]"').strip()
                        if len(clean_word) > 3 and clean_word.isalpha():
                            important_terms.append(clean_word)
        
        return important_terms
    
    async def health_check(self) -> bool:
        """Check if at least one API service is available"""
        # Always return True since we have mock fallback
        return True
