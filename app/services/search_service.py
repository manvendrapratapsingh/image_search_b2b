import httpx
import asyncio
import random
from typing import List, Dict, Any
import logging
from app.models.schemas import SearchResult, B2BSearchResponse

logger = logging.getLogger(__name__)

class B2BSearchService:
    def __init__(self, api_url: str = None, api_key: str = None):
        self.api_url = api_url
        self.api_key = api_key
        self.timeout = 30.0
        
    async def search_products(self, keywords: List[str], max_results: int = 20) -> B2BSearchResponse:
        query = " ".join(keywords)
        
        # LOG: Final Search Terms
        logger.info("="*80)
        logger.info("🔍 FINAL SEARCH TERMS DETECTED:")
        logger.info("="*80)
        logger.info(f"📋 Input Keywords List: {keywords}")
        logger.info(f"🔗 Combined Search Query: '{query}'")
        logger.info(f"📊 Number of Keywords: {len(keywords)}")
        logger.info(f"🎯 Max Results Requested: {max_results}")
        logger.info(f"🌐 API Mode: {'REAL API' if (self.api_url and self.api_key) else 'MOCK MODE'}")
        logger.info("="*80)
        
        try:
            if self.api_url and self.api_key:
                result = await self._real_api_search(query, max_results)
            else:
                result = await self._mock_search(query, keywords, max_results)
            
            # LOG: Search Results Summary
            logger.info("📊 SEARCH RESULTS SUMMARY:")
            logger.info(f"✅ Total Results Found: {result.total_results}")
            logger.info(f"📦 Results Returned: {len(result.results)}")
            logger.info(f"⏱️ Search Time: {result.search_time_ms}ms")
            if result.results:
                logger.info("🏆 Top 3 Results:")
                for i, res in enumerate(result.results[:3]):
                    logger.info(f"  {i+1}. {res.title} (Score: {res.relevance_score:.2f})")
            logger.info("="*80)
            
            return result
                
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            return B2BSearchResponse(
                query=query,
                total_results=0,
                results=[],
                search_time_ms=0
            )
    
    async def _real_api_search(self, query: str, max_results: int) -> B2BSearchResponse:
        start_time = asyncio.get_event_loop().time()
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                params = {
                    "q": query,
                    "limit": max_results,
                    "category": "industrial"
                }
                
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                
                response = await client.get(
                    self.api_url,
                    params=params,
                    headers=headers
                )
                
                if response.status_code != 200:
                    raise Exception(f"API error: {response.status_code}")
                
                data = response.json()
                
                results = []
                for item in data.get("products", []):
                    result = SearchResult(
                        product_id=item.get("id", ""),
                        title=item.get("title", ""),
                        description=item.get("description", ""),
                        price=item.get("price"),
                        supplier=item.get("supplier", ""),
                        image_url=item.get("image_url"),
                        relevance_score=item.get("relevance", 0.0),
                        attributes=item.get("attributes", {})
                    )
                    results.append(result)
                
                search_time = int((asyncio.get_event_loop().time() - start_time) * 1000)
                
                return B2BSearchResponse(
                    query=query,
                    total_results=data.get("total", len(results)),
                    results=results,
                    search_time_ms=search_time
                )
                
        except Exception as e:
            logger.error(f"Real API search failed: {str(e)}")
            return await self._mock_search(query, query.split(), max_results)
    
    async def _mock_search(self, query: str, keywords: List[str], max_results: int) -> B2BSearchResponse:
        await asyncio.sleep(0.1)
        
        start_time = asyncio.get_event_loop().time()
        
        mock_products = self._generate_mock_products(keywords)
        
        results = []
        for i, product in enumerate(mock_products[:max_results]):
            relevance = max(0.3, 1.0 - (i * 0.05))
            
            result = SearchResult(
                product_id=f"PROD-{1000 + i:04d}",
                title=product["title"],
                description=product["description"],
                price=product.get("price"),
                supplier=product["supplier"],
                image_url=product.get("image_url"),
                relevance_score=round(relevance, 2),
                attributes=product.get("attributes", {})
            )
            results.append(result)
        
        search_time = int((asyncio.get_event_loop().time() - start_time) * 1000)
        
        return B2BSearchResponse(
            query=query,
            total_results=len(mock_products),
            results=results,
            search_time_ms=search_time
        )
    
    def _generate_mock_products(self, keywords: List[str]) -> List[Dict[str, Any]]:
        suppliers = [
            "Industrial Supply Co.", "TechParts Ltd.", "ProMech Industries",
            "Global Components Inc.", "Precision Parts Corp.", "MechTech Solutions",
            "Industrial Direct", "ComponentHub", "PartsMaster", "TechSupply Pro"
        ]
        
        mock_products = []
        
        if any(kw in ['screw', 'bolt', 'fastener', 'threaded'] for kw in keywords):
            mock_products.extend([
                {
                    "title": "Hex Head Cap Screw - Stainless Steel",
                    "description": "High-grade stainless steel hex head cap screws. Fully threaded, corrosion resistant. Available in various sizes.",
                    "price": "$0.15 - $2.50 each",
                    "supplier": random.choice(suppliers),
                    "image_url": "https://example.com/images/hex-screw.jpg",
                    "attributes": {
                        "material": "stainless steel",
                        "head_type": "hex",
                        "thread": "fully threaded",
                        "finish": "plain"
                    }
                },
                {
                    "title": "Phillips Pan Head Machine Screws",
                    "description": "Zinc plated steel machine screws with Phillips drive. Standard threading for general applications.",
                    "price": "$0.08 - $1.20 each",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "steel",
                        "head_type": "pan",
                        "drive": "phillips",
                        "finish": "zinc plated"
                    }
                }
            ])
        
        if any(kw in ['container', 'box', 'storage', 'bin'] for kw in keywords):
            mock_products.extend([
                {
                    "title": "Industrial Storage Container - 50L",
                    "description": "Heavy-duty polypropylene storage container with secure lid. Stackable design for efficient storage.",
                    "price": "$25.99 - $45.99",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "polypropylene",
                        "capacity": "50 liters",
                        "features": "stackable, secure lid"
                    }
                },
                {
                    "title": "Steel Storage Bin - Perforated",
                    "description": "Galvanized steel storage bin with perforated sides for visibility. Industrial grade construction.",
                    "price": "$35.00 - $75.00",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "galvanized steel",
                        "type": "perforated",
                        "grade": "industrial"
                    }
                }
            ])
        
        if any(kw in ['pallet', 'wooden', 'wood'] for kw in keywords):
            mock_products.extend([
                {
                    "title": "Standard Wood Pallet - 48x40",
                    "description": "Heat-treated wooden pallet, ISPM-15 compliant. Standard 4-way entry design.",
                    "price": "$12.50 - $18.00",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "heat-treated wood",
                        "size": "48x40 inches",
                        "compliance": "ISPM-15",
                        "entry": "4-way"
                    }
                }
            ])
        
        if any(kw in ['steel', 'metal', 'aluminum'] for kw in keywords):
            mock_products.extend([
                {
                    "title": "Aluminum Angle Bar - 2x2 inch",
                    "description": "6061-T6 aluminum angle bar, precision cut to length. Excellent corrosion resistance.",
                    "price": "$8.50 per foot",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "6061-T6 aluminum",
                        "dimensions": "2x2 inches",
                        "finish": "mill finish"
                    }
                },
                {
                    "title": "Carbon Steel Round Bar",
                    "description": "Cold finished carbon steel round bar. Various diameters available.",
                    "price": "$3.20 - $15.80 per foot",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "carbon steel",
                        "finish": "cold finished",
                        "shape": "round"
                    }
                }
            ])
        
        if len(mock_products) < 5:
            mock_products.extend([
                {
                    "title": "Industrial Grade O-Ring Set",
                    "description": "Nitrile rubber O-rings in various sizes. Chemical and temperature resistant.",
                    "price": "$15.99 - $89.99",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "nitrile rubber",
                        "type": "o-ring",
                        "resistance": "chemical, temperature"
                    }
                },
                {
                    "title": "Heavy Duty Caster Wheels",
                    "description": "Polyurethane caster wheels with steel frame. Swivel and fixed options available.",
                    "price": "$25.00 - $125.00",
                    "supplier": random.choice(suppliers),
                    "attributes": {
                        "material": "polyurethane wheel, steel frame",
                        "type": "caster",
                        "duty": "heavy"
                    }
                }
            ])
        
        return mock_products