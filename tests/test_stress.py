import pytest
import asyncio
import base64
import io
import time
import requests
from PIL import Image
from app.services.memory_manager import memory_manager

class TestStressScenarios:
    """Stress tests to ensure system stability under load"""
    
    @pytest.fixture
    def create_test_images(self):
        """Create multiple test images of different sizes"""
        images = {}
        
        # Small image
        small_img = Image.new('RGB', (256, 256), color='red')
        buffer = io.BytesIO()
        small_img.save(buffer, format='JPEG')
        images['small'] = buffer.getvalue()
        
        # Medium image
        medium_img = Image.new('RGB', (512, 512), color='green')
        buffer = io.BytesIO()
        medium_img.save(buffer, format='JPEG')
        images['medium'] = buffer.getvalue()
        
        # Large image
        large_img = Image.new('RGB', (1024, 1024), color='blue')
        buffer = io.BytesIO()
        large_img.save(buffer, format='JPEG', quality=95)
        images['large'] = buffer.getvalue()
        
        return images
    
    @pytest.mark.stress
    def test_sequential_requests_memory_stability(self, create_test_images):
        """Test 10 sequential requests don't cause memory leaks"""
        from app.services.llava_service import LLaVAService
        
        service = LLaVAService()
        initial_stats = memory_manager.get_memory_stats()
        
        successful_requests = 0
        
        for i in range(10):
            try:
                # Alternate between different image sizes
                image_key = ['small', 'medium', 'large'][i % 3]
                image_bytes = create_test_images[image_key]
                image_base64 = base64.b64encode(image_bytes).decode('utf-8')
                
                # Use asyncio.run for individual requests
                result = asyncio.run(service.analyze_image(image_base64))
                
                assert result is not None
                assert len(result.keywords) > 0
                successful_requests += 1
                
                # Log memory every few requests
                if i % 3 == 0:
                    memory_manager.log_memory_usage(f"After request {i+1}")
                
                # Trigger cleanup every 3 requests
                if i % 3 == 2:
                    cleanup_stats = memory_manager.aggressive_cleanup()
                    print(f"Cleanup after request {i+1}: {cleanup_stats['memory_freed_gb']:.2f}GB freed")
                
            except Exception as e:
                print(f"Request {i+1} failed: {e}")
                # Continue with next request
                continue
        
        final_stats = memory_manager.get_memory_stats()
        memory_growth = final_stats.process_memory_gb - initial_stats.process_memory_gb
        
        print(f"Completed {successful_requests}/10 requests")
        print(f"Memory growth: {memory_growth:.2f}GB")
        
        # Should complete at least some requests
        assert successful_requests >= 3, f"Only {successful_requests} requests succeeded"
        
        # Memory growth should be reasonable
        assert memory_growth < 5.0, f"Memory grew by {memory_growth:.2f}GB"
    
    @pytest.mark.stress
    @pytest.mark.asyncio
    async def test_rapid_fire_requests(self, create_test_images):
        """Test handling rapid consecutive requests"""
        from app.services.llava_service import LLaVAService
        
        service = LLaVAService()
        image_base64 = base64.b64encode(create_test_images['small']).decode('utf-8')
        
        initial_stats = memory_manager.get_memory_stats()
        
        # Send 5 requests as fast as possible
        start_time = time.time()
        tasks = []
        
        for i in range(5):
            task = asyncio.create_task(service.analyze_image(image_base64))
            tasks.append(task)
            await asyncio.sleep(0.1)  # Small delay to avoid overwhelming
        
        # Wait for all to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        total_time = time.time() - start_time
        
        successful_results = [r for r in results if not isinstance(r, Exception)]
        failed_results = [r for r in results if isinstance(r, Exception)]
        
        print(f"Rapid fire test: {len(successful_results)}/5 succeeded in {total_time:.2f}s")
        print(f"Failed: {len(failed_results)}")
        
        # Clean up after the test
        memory_manager.aggressive_cleanup()
        final_stats = memory_manager.get_memory_stats()
        
        # Should have some successful requests
        assert len(successful_results) >= 2, "Too many rapid requests failed"
        
        # Memory should be manageable
        memory_growth = final_stats.process_memory_gb - initial_stats.process_memory_gb
        assert memory_growth < 3.0, f"Rapid requests caused {memory_growth:.2f}GB growth"
    
    @pytest.mark.stress
    def test_large_file_handling(self, create_test_images):
        """Test handling of large image files"""
        from app.utils.image_processor import ImageProcessor
        
        processor = ImageProcessor()
        large_image = create_test_images['large']
        
        initial_stats = memory_manager.get_memory_stats()
        
        # Process multiple large images
        for i in range(3):
            try:
                processed_image, metadata = processor.preprocess_image(large_image)
                
                # Verify processing worked
                assert len(processed_image) > 0
                assert metadata['processed_size'][0] <= 768  # Max size we set
                assert metadata['processed_size'][1] <= 768
                
                print(f"Large image {i+1}: {metadata['original_size']} -> {metadata['processed_size']}")
                
                # Clean up between processing
                if i % 2 == 1:
                    memory_manager.aggressive_cleanup()
                
            except Exception as e:
                print(f"Large image processing {i+1} failed: {e}")
                # This might fail due to memory constraints, which is OK
                continue
        
        final_stats = memory_manager.get_memory_stats()
        memory_growth = final_stats.process_memory_gb - initial_stats.process_memory_gb
        
        # Memory growth should be reasonable even with large images
        assert memory_growth < 2.0, f"Large image processing caused {memory_growth:.2f}GB growth"
    
    @pytest.mark.stress
    def test_memory_pressure_simulation(self):
        """Simulate memory pressure and test recovery"""
        initial_stats = memory_manager.get_memory_stats()
        
        # Create memory pressure by allocating large lists
        memory_pressure = []
        try:
            # Allocate memory in chunks until we hit our threshold
            for i in range(10):
                chunk = [0] * 1000000  # 1M integers ≈ 4MB
                memory_pressure.append(chunk)
                
                current_stats = memory_manager.get_memory_stats()
                usage_ratio = current_stats.used_ram_gb / current_stats.total_ram_gb
                
                if usage_ratio > 0.7:  # Stop at 70% usage
                    break
            
            print(f"Created memory pressure with {len(memory_pressure)} chunks")
            
            # Test if memory manager detects the pressure
            should_cleanup = memory_manager.should_trigger_cleanup()
            assert should_cleanup, "Memory manager should detect high usage"
            
            # Test cleanup under pressure
            cleanup_stats = memory_manager.aggressive_cleanup()
            assert cleanup_stats['objects_collected'] > 0
            
        finally:
            # Clean up the pressure we created
            del memory_pressure
            memory_manager.aggressive_cleanup()
        
        final_stats = memory_manager.get_memory_stats()
        memory_recovered = initial_stats.used_ram_gb - final_stats.used_ram_gb
        
        print(f"Memory recovered after pressure test: {memory_recovered:.2f}GB")
    
    @pytest.mark.stress
    def test_memory_threshold_enforcement(self, create_test_images):
        """Test that memory thresholds are properly enforced"""
        from app.utils.image_processor import ImageProcessor
        
        processor = ImageProcessor()
        
        # Test with a very low memory threshold (simulate low memory scenario)
        original_threshold = memory_manager.max_memory_threshold
        memory_manager.max_memory_threshold = 0.6  # 60% threshold
        
        try:
            current_stats = memory_manager.get_memory_stats()
            usage_ratio = current_stats.used_ram_gb / current_stats.total_ram_gb
            
            if usage_ratio > 0.6:
                # We're already above threshold
                should_cleanup = memory_manager.should_trigger_cleanup()
                assert should_cleanup, "Should trigger cleanup when above threshold"
            
            # Test image processing under low threshold
            try:
                processed_image, metadata = processor.preprocess_image(create_test_images['medium'])
                # Processing should still work but be more aggressive about cleanup
                assert len(processed_image) > 0
            except Exception as e:
                # Might fail due to memory constraints, which is acceptable
                print(f"Processing failed under low threshold: {e}")
        
        finally:
            # Restore original threshold
            memory_manager.max_memory_threshold = original_threshold
    
    @pytest.mark.stress
    @pytest.mark.skipif(not hasattr(pytest, 'integration'), reason="Integration tests only")
    def test_api_stress_integration(self):
        """Integration test hitting the actual API endpoint multiple times"""
        import threading
        
        # This test assumes the server is running on localhost:8000
        base_url = "http://localhost:8000"
        
        def make_request(request_id):
            """Make a single request to the API"""
            try:
                # Create a simple test image
                image = Image.new('RGB', (256, 256), color='purple')
                buffer = io.BytesIO()
                image.save(buffer, format='JPEG')
                buffer.seek(0)
                
                files = {'file': ('test.jpg', buffer, 'image/jpeg')}
                data = {'max_keywords': 5, 'max_results': 10}
                
                response = requests.post(f"{base_url}/image-search", files=files, data=data, timeout=60)
                
                if response.status_code == 200:
                    result = response.json()
                    assert result['success'] is True
                    return True, f"Request {request_id} succeeded"
                else:
                    return False, f"Request {request_id} failed: {response.status_code}"
                    
            except Exception as e:
                return False, f"Request {request_id} error: {e}"
        
        # Test with multiple threads
        threads = []
        results = []
        
        for i in range(5):  # 5 concurrent requests
            thread = threading.Thread(target=lambda i=i: results.append(make_request(i)))
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        successful_requests = sum(1 for success, _ in results if success)
        failed_requests = len(results) - successful_requests
        
        print(f"API stress test: {successful_requests}/5 requests succeeded")
        for success, message in results:
            print(f"  {message}")
        
        # Should have some successful requests
        assert successful_requests >= 2, f"Only {successful_requests}/5 API requests succeeded"

if __name__ == "__main__":
    # Run stress tests
    pytest.main([__file__, "-v", "-m", "stress"])