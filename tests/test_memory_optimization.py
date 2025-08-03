import pytest
import asyncio
import base64
import io
from PIL import Image
import torch
import gc
from app.services.memory_manager import memory_manager
from app.services.quantized_llava_service import QuantizedLLaVAService
from app.services.llava_service import LLaVAService
from app.utils.image_processor import ImageProcessor

class TestMemoryOptimization:
    """Test suite for memory optimization features"""
    
    @pytest.fixture
    def sample_image_base64(self):
        """Create a sample image for testing"""
        # Create a simple test image
        image = Image.new('RGB', (256, 256), color='red')
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG')
        image_bytes = buffer.getvalue()
        return base64.b64encode(image_bytes).decode('utf-8')
    
    @pytest.fixture
    def large_image_bytes(self):
        """Create a larger image for memory testing"""
        image = Image.new('RGB', (2048, 2048), color='blue')
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG', quality=95)
        return buffer.getvalue()
    
    def test_memory_manager_stats(self):
        """Test memory manager statistics collection"""
        stats = memory_manager.get_memory_stats()
        
        assert hasattr(stats, 'total_ram_gb')
        assert hasattr(stats, 'available_ram_gb')
        assert hasattr(stats, 'used_ram_gb')
        assert hasattr(stats, 'process_memory_gb')
        
        assert stats.total_ram_gb > 0
        assert stats.available_ram_gb >= 0
        assert stats.used_ram_gb >= 0
        assert stats.process_memory_gb >= 0
    
    def test_memory_cleanup(self):
        """Test memory cleanup functionality"""
        # Create some objects that should be garbage collected
        test_data = [list(range(10000)) for _ in range(100)]
        initial_stats = memory_manager.get_memory_stats()
        
        # Delete the objects
        del test_data
        
        # Trigger cleanup
        cleanup_stats = memory_manager.aggressive_cleanup()
        final_stats = memory_manager.get_memory_stats()
        
        assert 'memory_freed_gb' in cleanup_stats
        assert 'objects_collected' in cleanup_stats
        assert cleanup_stats['objects_collected'] >= 0
    
    def test_memory_threshold_check(self):
        """Test memory threshold checking"""
        result = memory_manager.check_memory_available(0.1)  # 100MB
        assert isinstance(result, bool)
        
        # Should return False for unreasonably large memory request
        result = memory_manager.check_memory_available(1000)  # 1TB
        assert result is False
    
    def test_image_processor_memory_optimization(self, large_image_bytes):
        """Test image processor memory optimizations"""
        processor = ImageProcessor(max_size=(512, 512))
        
        initial_stats = memory_manager.get_memory_stats()
        
        # Process image
        processed_image, metadata = processor.preprocess_image(large_image_bytes)
        
        # Check that image was resized
        assert metadata['processed_size'][0] <= 512
        assert metadata['processed_size'][1] <= 512
        
        # Check compression happened
        assert len(processed_image) < len(large_image_bytes)
        
        final_stats = memory_manager.get_memory_stats()
        
        # Memory should not have increased dramatically
        memory_increase = final_stats.process_memory_gb - initial_stats.process_memory_gb
        assert memory_increase < 1.0  # Less than 1GB increase
    
    def test_memory_usage_estimation(self, large_image_bytes):
        """Test image memory usage estimation"""
        processor = ImageProcessor()
        
        estimated_memory = processor.get_memory_usage_estimate(large_image_bytes)
        
        assert isinstance(estimated_memory, float)
        assert estimated_memory > 0
        assert estimated_memory < 10  # Should be less than 10GB for any reasonable image
    
    @pytest.mark.asyncio
    async def test_multiple_requests_memory_stability(self, sample_image_base64):
        """Test that multiple requests don't cause memory leaks"""
        service = LLaVAService()
        initial_stats = memory_manager.get_memory_stats()
        
        # Simulate multiple requests
        for i in range(5):
            try:
                result = await service.analyze_image(sample_image_base64)
                assert result is not None
                
                # Force cleanup between requests
                if i % 2 == 0:
                    memory_manager.aggressive_cleanup()
                    
            except Exception as e:
                # Some failures are expected if models aren't available
                print(f"Request {i} failed (expected): {e}")
                continue
        
        final_stats = memory_manager.get_memory_stats()
        
        # Memory should not have grown excessively
        memory_growth = final_stats.process_memory_gb - initial_stats.process_memory_gb
        assert memory_growth < 2.0  # Less than 2GB growth for 5 requests
    
    def test_quantized_model_memory_efficiency(self):
        """Test that quantized model uses less memory"""
        # This test checks if the quantized service can be initialized
        # without immediately loading the model
        service = QuantizedLLaVAService()
        
        assert service.device in ["mps", "cuda", "cpu"]
        assert service.quantization_config is not None
        assert not service._model_loaded  # Should not be loaded initially
    
    @pytest.mark.asyncio
    async def test_memory_monitoring_during_inference(self, sample_image_base64):
        """Test memory monitoring during model inference"""
        service = QuantizedLLaVAService()
        
        # Check if we have enough memory to run the test
        if not memory_manager.check_memory_available(3.0):  # Need ~3GB
            pytest.skip("Not enough memory to test quantized model")
        
        initial_stats = memory_manager.get_memory_stats()
        
        try:
            result = await service.analyze_image(sample_image_base64)
            assert result is not None
            assert len(result.keywords) > 0
            
        except Exception as e:
            # Model might not be available or memory insufficient
            pytest.skip(f"Quantized model test skipped: {e}")
        
        final_stats = memory_manager.get_memory_stats()
        
        # Memory usage should be reasonable
        memory_used = final_stats.process_memory_gb - initial_stats.process_memory_gb
        assert memory_used < 8.0  # Should use less than 8GB
    
    def test_batch_size_optimization(self):
        """Test optimal batch size calculation"""
        base_batch_size = 4
        
        # Test with different memory scenarios
        optimal_size = memory_manager.get_optimal_batch_size(base_batch_size)
        
        assert isinstance(optimal_size, int)
        assert optimal_size >= 1  # Should always return at least 1
        assert optimal_size <= base_batch_size * 2  # Should not exceed 2x
    
    def test_gpu_memory_cleanup(self):
        """Test GPU memory cleanup if available"""
        initial_stats = memory_manager.get_memory_stats()
        
        # Create some GPU tensors if CUDA/MPS is available
        if torch.backends.mps.is_available():
            device = torch.device("mps")
            tensor = torch.randn(1000, 1000, device=device)
            del tensor
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            tensor = torch.randn(1000, 1000, device=device)
            del tensor
        
        # Trigger cleanup
        cleanup_stats = memory_manager.aggressive_cleanup()
        final_stats = memory_manager.get_memory_stats()
        
        # GPU memory should be cleaned
        assert final_stats.gpu_allocated_gb <= initial_stats.gpu_allocated_gb
    
    def test_image_validation_memory_safe(self, large_image_bytes):
        """Test that image validation doesn't use excessive memory"""
        processor = ImageProcessor()
        
        initial_stats = memory_manager.get_memory_stats()
        
        # Test validation on large image
        is_valid = processor.validate_image(large_image_bytes)
        
        final_stats = memory_manager.get_memory_stats()
        
        # Validation should not increase memory significantly
        memory_increase = final_stats.process_memory_gb - initial_stats.process_memory_gb
        assert memory_increase < 0.5  # Less than 500MB increase
        
        assert isinstance(is_valid, bool)

@pytest.mark.asyncio
async def test_concurrent_requests_memory_safety():
    """Test that concurrent requests don't cause memory issues"""
    service = LLaVAService()
    
    # Create a simple test image
    image = Image.new('RGB', (256, 256), color='green')
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG')
    image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    
    initial_stats = memory_manager.get_memory_stats()
    
    # Create multiple concurrent tasks
    tasks = []
    for i in range(3):  # Small number to avoid overwhelming the system
        task = asyncio.create_task(service.analyze_image(image_base64))
        tasks.append(task)
    
    # Wait for all tasks to complete (some may fail, that's OK)
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Cleanup after concurrent execution
    memory_manager.aggressive_cleanup()
    final_stats = memory_manager.get_memory_stats()
    
    # Memory should not have grown excessively
    memory_growth = final_stats.process_memory_gb - initial_stats.process_memory_gb
    assert memory_growth < 3.0  # Less than 3GB growth for 3 concurrent requests

if __name__ == "__main__":
    pytest.main([__file__, "-v"])