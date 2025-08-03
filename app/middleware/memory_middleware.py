import time
import logging
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from app.services.memory_manager import memory_manager

logger = logging.getLogger(__name__)

class MemoryManagementMiddleware(BaseHTTPMiddleware):
    """
    Middleware to monitor and manage memory usage across requests
    """
    
    def __init__(self, app, memory_threshold: float = 0.85):
        super().__init__(app)
        self.memory_threshold = memory_threshold
        self.request_count = 0
        
    async def dispatch(self, request: Request, call_next):
        start_time = time.time()
        self.request_count += 1
        
        # Log memory before request
        memory_stats = memory_manager.get_memory_stats()
        memory_usage_ratio = memory_stats.used_ram_gb / memory_stats.total_ram_gb
        
        # Check if memory usage is critical
        if memory_usage_ratio > self.memory_threshold:
            logger.warning(f"🚨 High memory usage detected: {memory_usage_ratio:.1%}")
            
            # Trigger aggressive cleanup
            cleanup_stats = memory_manager.aggressive_cleanup()
            logger.info(f"Emergency cleanup freed {cleanup_stats['memory_freed_gb']:.2f}GB")
            
            # Check again after cleanup
            updated_stats = memory_manager.get_memory_stats()
            updated_ratio = updated_stats.used_ram_gb / updated_stats.total_ram_gb
            
            if updated_ratio > 0.9:  # Still critical after cleanup
                return JSONResponse(
                    status_code=503,
                    content={
                        "error": "Service temporarily unavailable due to high memory usage",
                        "memory_usage": f"{updated_ratio:.1%}",
                        "retry_after": 30
                    }
                )
        
        # Process request
        try:
            response = await call_next(request)
            
            # Log memory after request
            end_stats = memory_manager.get_memory_stats()
            end_usage_ratio = end_stats.used_ram_gb / end_stats.total_ram_gb
            processing_time = (time.time() - start_time) * 1000
            
            # Add memory info to response headers
            response.headers["X-Memory-Usage"] = f"{end_usage_ratio:.1%}"
            response.headers["X-Processing-Time"] = f"{processing_time:.1f}ms"
            response.headers["X-Request-Count"] = str(self.request_count)
            
            # Trigger periodic cleanup
            if self.request_count % 5 == 0:  # Every 5 requests
                if memory_manager.should_trigger_cleanup():
                    cleanup_stats = memory_manager.aggressive_cleanup()
                    logger.info(f"Periodic cleanup freed {cleanup_stats['memory_freed_gb']:.2f}GB")
            
            return response
            
        except Exception as e:
            # Cleanup on error
            memory_manager.aggressive_cleanup()
            logger.error(f"Request failed, memory cleaned up: {str(e)}")
            raise