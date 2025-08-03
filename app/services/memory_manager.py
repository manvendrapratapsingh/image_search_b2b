import gc
import psutil
import torch
import logging
from typing import Dict, Optional
from dataclasses import dataclass
import threading
import time

logger = logging.getLogger(__name__)

@dataclass
class MemoryStats:
    total_ram_gb: float
    available_ram_gb: float
    used_ram_gb: float
    gpu_allocated_gb: float
    gpu_reserved_gb: float
    process_memory_gb: float

class MemoryManager:
    def __init__(self, max_memory_threshold: float = 0.85):
        self.max_memory_threshold = max_memory_threshold
        self._lock = threading.Lock()
        self._last_cleanup = 0
        self.cleanup_interval = 30  # seconds
        
    def get_memory_stats(self) -> MemoryStats:
        """Get current memory usage statistics"""
        # System memory
        memory = psutil.virtual_memory()
        total_ram = memory.total / (1024**3)
        available_ram = memory.available / (1024**3)
        used_ram = memory.used / (1024**3)
        
        # Process memory
        process = psutil.Process()
        process_memory = process.memory_info().rss / (1024**3)
        
        # GPU memory (if available)
        gpu_allocated = 0.0
        gpu_reserved = 0.0
        
        if torch.backends.mps.is_available():
            try:
                gpu_allocated = torch.mps.current_allocated_memory() / (1024**3)
            except:
                pass
        elif torch.cuda.is_available():
            gpu_allocated = torch.cuda.memory_allocated() / (1024**3)
            gpu_reserved = torch.cuda.memory_reserved() / (1024**3)
        
        return MemoryStats(
            total_ram_gb=total_ram,
            available_ram_gb=available_ram,
            used_ram_gb=used_ram,
            gpu_allocated_gb=gpu_allocated,
            gpu_reserved_gb=gpu_reserved,
            process_memory_gb=process_memory
        )
    
    def should_trigger_cleanup(self) -> bool:
        """Check if memory cleanup should be triggered"""
        stats = self.get_memory_stats()
        memory_usage_ratio = stats.used_ram_gb / stats.total_ram_gb
        
        current_time = time.time()
        time_since_cleanup = current_time - self._last_cleanup
        
        # Trigger cleanup if memory usage is high or enough time has passed
        return (memory_usage_ratio > self.max_memory_threshold or 
                time_since_cleanup > self.cleanup_interval)
    
    def aggressive_cleanup(self) -> Dict[str, float]:
        """Perform aggressive memory cleanup"""
        with self._lock:
            stats_before = self.get_memory_stats()
            
            # Python garbage collection
            collected = gc.collect()
            
            # PyTorch cleanup
            if torch.backends.mps.is_available():
                try:
                    torch.mps.empty_cache()
                except:
                    pass
            elif torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            # Additional cleanup for transformers cache
            try:
                from transformers import pipeline
                # Clear any cached pipelines
                if hasattr(pipeline, '_cached_pipeline'):
                    pipeline._cached_pipeline.clear()
            except:
                pass
            
            stats_after = self.get_memory_stats()
            self._last_cleanup = time.time()
            
            memory_freed = stats_before.used_ram_gb - stats_after.used_ram_gb
            gpu_freed = stats_before.gpu_allocated_gb - stats_after.gpu_allocated_gb
            
            logger.info(f"Memory cleanup completed: {memory_freed:.2f}GB RAM freed, "
                       f"{gpu_freed:.2f}GB GPU freed, {collected} objects collected")
            
            return {
                "memory_freed_gb": memory_freed,
                "gpu_freed_gb": gpu_freed,
                "objects_collected": collected,
                "memory_usage_before": stats_before.used_ram_gb,
                "memory_usage_after": stats_after.used_ram_gb
            }
    
    def log_memory_usage(self, context: str = ""):
        """Log current memory usage"""
        stats = self.get_memory_stats()
        logger.info(f"[{context}] Memory: {stats.used_ram_gb:.2f}/{stats.total_ram_gb:.2f}GB "
                   f"({(stats.used_ram_gb/stats.total_ram_gb)*100:.1f}%), "
                   f"GPU: {stats.gpu_allocated_gb:.2f}GB allocated, "
                   f"Process: {stats.process_memory_gb:.2f}GB")
    
    def check_memory_available(self, required_gb: float) -> bool:
        """Check if enough memory is available for operation"""
        stats = self.get_memory_stats()
        return stats.available_ram_gb >= required_gb
    
    def get_optimal_batch_size(self, base_batch_size: int = 1) -> int:
        """Calculate optimal batch size based on available memory"""
        stats = self.get_memory_stats()
        memory_ratio = stats.available_ram_gb / stats.total_ram_gb
        
        if memory_ratio > 0.6:
            return base_batch_size * 2
        elif memory_ratio > 0.4:
            return base_batch_size
        else:
            return max(1, base_batch_size // 2)

# Global memory manager instance
memory_manager = MemoryManager()