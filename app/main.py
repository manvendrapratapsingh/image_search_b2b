from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import time
import logging
from typing import Optional, List
from dotenv import load_dotenv

from app.models.schemas import ImageSearchResponse, ImageUploadRequest
from app.services.llava_service import LLaVAService
from app.services.search_service import B2BSearchService
from app.utils.image_processor import ImageProcessor
from app.utils.keyword_extractor import KeywordExtractor

load_dotenv()

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),  # Console output
        logging.FileHandler("image_search.log", mode='a')  # File output
    ]
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="B2B Image Search API",
    description="AI-powered image recognition for non-branded B2B product search",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize services
llava_service = LLaVAService(
    ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
    model=os.getenv("LLAVA_MODEL", "llava:13b")
)

search_service = B2BSearchService(
    api_url=os.getenv("B2B_SEARCH_API_URL"),
    api_key=os.getenv("B2B_API_KEY")
)

image_processor = ImageProcessor(max_size=(1024, 1024))
keyword_extractor = KeywordExtractor()

ALLOWED_EXTENSIONS = os.getenv("ALLOWED_EXTENSIONS", "jpg,jpeg,png").split(",")
MAX_IMAGE_SIZE = int(os.getenv("MAX_IMAGE_SIZE", "10485760"))

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the demo web interface"""
    try:
        with open("templates/index.html", "r") as f:
            return HTMLResponse(content=f.read())
    except FileNotFoundError:
        return HTMLResponse(content="""
        <html>
            <head><title>B2B Image Search</title></head>
            <body>
                <h1>B2B Image Search API</h1>
                <p>API is running. Use POST /image-search to upload images.</p>
                <p>Visit <a href="/docs">/docs</a> for API documentation.</p>
            </body>
        </html>
        """)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    llava_status = await llava_service.health_check()
    
    return {
        "status": "healthy" if llava_status else "degraded",
        "services": {
            "llava": "connected" if llava_status else "disconnected",
            "search": "available",
            "image_processing": "available"
        },
        "timestamp": time.time()
    }

@app.post("/image-search", response_model=ImageSearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = Form(0.7),
    max_keywords: Optional[int] = Form(10),
    max_results: Optional[int] = Form(20)
):
    """
    Upload an image of a B2B product and get search results
    
    - **file**: Image file (JPG, JPEG, PNG)
    - **confidence_threshold**: Minimum confidence for results (0.0-1.0)
    - **max_keywords**: Maximum number of keywords to extract
    - **max_results**: Maximum number of search results to return
    """
    start_time = time.time()
    
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        file_extension = file.filename.split(".")[-1].lower()
        if file_extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
            )
        
        # Read and validate image
        image_bytes = await file.read()
        
        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=413, 
                detail=f"File too large. Maximum size: {MAX_IMAGE_SIZE // 1024 // 1024}MB"
            )
        
        if not image_processor.validate_image(image_bytes):
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Process image
        logger.info(f"Processing image: {file.filename}")
        processed_image, metadata = image_processor.preprocess_image(image_bytes)
        image_base64 = image_processor.image_to_base64(processed_image)
        
        # Analyze with LLaVA
        logger.info("🚀 Starting LLaVA image analysis...")
        extracted_keywords = await llava_service.analyze_image(image_base64)
        
        # Filter keywords by confidence
        if confidence_threshold and extracted_keywords.confidence_score:
            if extracted_keywords.confidence_score < confidence_threshold:
                logger.warning(f"⚠️ Low confidence score: {extracted_keywords.confidence_score} < {confidence_threshold}")
        
        # LOG: Keyword Enhancement Process
        logger.info("="*80)
        logger.info("🔧 KEYWORD ENHANCEMENT PROCESS:")
        logger.info("="*80)
        logger.info(f"📝 Original Keywords from LLaVA: {extracted_keywords.keywords[:max_keywords]}")
        
        # Enhance keywords
        enhanced_keywords = keyword_extractor.enhance_keywords_with_synonyms(
            extracted_keywords.keywords[:max_keywords]
        )
        
        logger.info(f"✨ Enhanced Keywords (with synonyms): {enhanced_keywords}")
        logger.info(f"📊 Enhancement: {len(extracted_keywords.keywords[:max_keywords])} → {len(enhanced_keywords)} terms")
        logger.info("="*80)
        
        # Search for products
        logger.info("🚀 Starting B2B product search...")
        search_results = await search_service.search_products(
            enhanced_keywords, 
            max_results
        )
        
        processing_time = int((time.time() - start_time) * 1000)
        
        logger.info(f"Search completed in {processing_time}ms")
        
        return ImageSearchResponse(
            success=True,
            message="Image processed and search completed successfully",
            extracted_keywords=extracted_keywords,
            search_results=search_results,
            processing_time_ms=processing_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image search: {str(e)}")
        processing_time = int((time.time() - start_time) * 1000)
        
        return ImageSearchResponse(
            success=False,
            message="Error processing image",
            processing_time_ms=processing_time,
            error_details=str(e)
        )

@app.get("/keywords/test")
async def test_keyword_extraction(text: str):
    """Test endpoint for keyword extraction"""
    keywords = keyword_extractor.extract_keywords(text)
    enhanced = keyword_extractor.enhance_keywords_with_synonyms(keywords)
    
    return {
        "text": text,
        "extracted_keywords": keywords,
        "enhanced_keywords": enhanced
    }

@app.get("/search/mock")
async def test_mock_search(keywords: str):
    """Test endpoint for mock search"""
    keyword_list = [kw.strip() for kw in keywords.split(",")]
    results = await search_service.search_products(keyword_list)
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )