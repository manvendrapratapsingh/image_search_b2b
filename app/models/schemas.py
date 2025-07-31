from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class ImageUploadRequest(BaseModel):
    confidence_threshold: Optional[float] = Field(default=0.7, ge=0.0, le=1.0)
    max_keywords: Optional[int] = Field(default=10, ge=1, le=20)

class ProductAttribute(BaseModel):
    name: str
    value: str
    confidence: Optional[float] = None

class ExtractedKeywords(BaseModel):
    keywords: List[str]
    attributes: List[ProductAttribute]
    raw_description: str
    confidence_score: Optional[float] = None

class SearchResult(BaseModel):
    product_id: str
    title: str
    description: str
    price: Optional[str] = None
    supplier: str
    image_url: Optional[str] = None
    relevance_score: float
    attributes: Dict[str, Any] = {}

class B2BSearchResponse(BaseModel):
    query: str
    total_results: int
    results: List[SearchResult]
    search_time_ms: int

class ImageSearchResponse(BaseModel):
    success: bool
    message: str
    extracted_keywords: Optional[ExtractedKeywords] = None
    search_results: Optional[B2BSearchResponse] = None
    processing_time_ms: int
    timestamp: datetime = Field(default_factory=datetime.now)
    error_details: Optional[str] = None