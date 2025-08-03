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
from app.services.multi_api_llava_service import MultiAPILLaVAService
from app.services.search_service import B2BSearchService
from app.utils.image_processor import ImageProcessor
from app.utils.keyword_extractor import KeywordExtractor
from app.services.memory_manager import memory_manager
from app.middleware.memory_middleware import MemoryManagementMiddleware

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

# Add memory management middleware
app.add_middleware(MemoryManagementMiddleware, memory_threshold=0.8)

app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize services
llava_service = MultiAPILLaVAService()

search_service = B2BSearchService(
    api_url=os.getenv("B2B_SEARCH_API_URL"),
    api_key=os.getenv("B2B_API_KEY")
)

image_processor = ImageProcessor(max_size=(768, 768))  # Reduced for memory efficiency
keyword_extractor = KeywordExtractor()

ALLOWED_EXTENSIONS = os.getenv("ALLOWED_EXTENSIONS", "jpg,jpeg,png").split(",")
MAX_IMAGE_SIZE = int(os.getenv("MAX_IMAGE_SIZE", "5242880"))  # Reduced from 10MB to 5MB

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
    memory_stats = memory_manager.get_memory_stats()
    
    return {
        "status": "healthy" if llava_status else "degraded",
        "services": {
            "llava": "connected" if llava_status else "disconnected",
            "search": "available",
            "image_processing": "available"
        },
        "memory": {
            "total_ram_gb": round(memory_stats.total_ram_gb, 2),
            "available_ram_gb": round(memory_stats.available_ram_gb, 2),
            "used_ram_gb": round(memory_stats.used_ram_gb, 2),
            "gpu_allocated_gb": round(memory_stats.gpu_allocated_gb, 2),
            "process_memory_gb": round(memory_stats.process_memory_gb, 2)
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
    
    # Log initial memory state
    memory_manager.log_memory_usage("Request start")
    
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
        
        # Check memory before processing
        estimated_memory = image_processor.get_memory_usage_estimate(image_bytes)
        if not memory_manager.check_memory_available(estimated_memory):
            memory_manager.aggressive_cleanup()
            if not memory_manager.check_memory_available(estimated_memory * 0.5):  # 50% of estimate
                raise HTTPException(status_code=503, detail="Insufficient memory for image processing")
        
        # Process image
        logger.info(f"Processing image: {file.filename}")
        processed_image, metadata = image_processor.preprocess_image(image_bytes)
        image_base64 = image_processor.image_to_base64(processed_image)
        
        logger.info(f"Image processed - Original: {metadata['original_size']}, " +
                   f"Processed: {metadata['processed_size']}, " +
                   f"Compression: {metadata.get('compression_ratio', 1.0):.2f}x")
        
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
        
        # Final memory log
        memory_manager.log_memory_usage("Request completed")
        
        logger.info(f"Search completed in {processing_time}ms")
        
        return ImageSearchResponse(
            success=True,
            message="Image processed and search completed successfully",
            extracted_keywords=extracted_keywords,
            search_results=search_results,
            processing_time_ms=processing_time
        )
        
    except HTTPException:
        # Cleanup on HTTP exceptions
        memory_manager.aggressive_cleanup()
        raise
    except Exception as e:
        logger.error(f"Error processing image search: {str(e)}")
        processing_time = int((time.time() - start_time) * 1000)
        
        # Cleanup on error
        memory_manager.aggressive_cleanup()
        memory_manager.log_memory_usage("Request failed - after cleanup")
        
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

@app.get("/memory/stats")
async def get_memory_stats():
    """Get current memory usage statistics"""
    stats = memory_manager.get_memory_stats()
    return {
        "memory_stats": {
            "total_ram_gb": round(stats.total_ram_gb, 2),
            "available_ram_gb": round(stats.available_ram_gb, 2),
            "used_ram_gb": round(stats.used_ram_gb, 2),
            "memory_usage_percent": round((stats.used_ram_gb / stats.total_ram_gb) * 100, 1),
            "gpu_allocated_gb": round(stats.gpu_allocated_gb, 2),
            "gpu_reserved_gb": round(stats.gpu_reserved_gb, 2),
            "process_memory_gb": round(stats.process_memory_gb, 2)
        },
        "should_cleanup": memory_manager.should_trigger_cleanup(),
        "timestamp": time.time()
    }

@app.post("/memory/cleanup")
async def trigger_memory_cleanup():
    """Manually trigger memory cleanup"""
    cleanup_stats = memory_manager.aggressive_cleanup()
    return {
        "message": "Memory cleanup completed",
        "cleanup_stats": cleanup_stats,
        "timestamp": time.time()
    }

@app.get("/search/mock")
async def test_mock_search(keywords: str):
    """Test endpoint for mock search"""
    keyword_list = [kw.strip() for kw in keywords.split(",")]
    results = await search_service.search_products(keyword_list)
    return results

if __name__ == "__main__":
    import uvicorn
    
    # Log initial system info
    memory_stats = memory_manager.get_memory_stats()
    logger.info(f"🚀 Starting server with {memory_stats.total_ram_gb:.1f}GB total RAM")
    logger.info(f"💾 Available RAM: {memory_stats.available_ram_gb:.1f}GB")
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )