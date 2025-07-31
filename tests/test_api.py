import pytest
import asyncio
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import io
from PIL import Image

from app.main import app

client = TestClient(app)

class TestImageSearchAPI:
    
    def create_test_image(self, format="JPEG"):
        """Create a test image for testing"""
        image = Image.new('RGB', (200, 200), color='red')
        img_bytes = io.BytesIO()
        image.save(img_bytes, format=format)
        img_bytes.seek(0)
        return img_bytes
    
    def test_health_endpoint(self):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "services" in data
        assert "timestamp" in data
    
    def test_root_endpoint(self):
        """Test root endpoint returns HTML"""
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
    
    @patch('app.services.llava_service.LLaVAService.analyze_image')
    @patch('app.services.search_service.B2BSearchService.search_products')
    def test_image_search_success(self, mock_search, mock_analyze):
        """Test successful image search"""
        # Mock LLaVA response
        from app.models.schemas import ExtractedKeywords, ProductAttribute
        mock_analyze.return_value = ExtractedKeywords(
            keywords=["hex head", "screw", "steel"],
            attributes=[
                ProductAttribute(name="material", value="steel", confidence=0.8)
            ],
            raw_description="A hex head screw made of steel",
            confidence_score=0.85
        )
        
        # Mock search response
        from app.models.schemas import B2BSearchResponse, SearchResult
        mock_search.return_value = B2BSearchResponse(
            query="hex head screw steel",
            total_results=5,
            results=[
                SearchResult(
                    product_id="TEST-001",
                    title="Test Hex Head Screw",
                    description="Test product description",
                    supplier="Test Supplier",
                    relevance_score=0.95
                )
            ],
            search_time_ms=100
        )
        
        # Create test image
        test_image = self.create_test_image()
        
        # Make request
        response = client.post(
            "/image-search",
            files={"file": ("test.jpg", test_image, "image/jpeg")},
            data={
                "confidence_threshold": 0.7,
                "max_keywords": 10,
                "max_results": 20
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "extracted_keywords" in data
        assert "search_results" in data
        assert data["extracted_keywords"]["keywords"] == ["hex head", "screw", "steel"]
    
    def test_image_search_no_file(self):
        """Test image search without file"""
        response = client.post(
            "/image-search",
            data={"confidence_threshold": 0.7}
        )
        assert response.status_code == 422  # Validation error
    
    def test_image_search_invalid_file_type(self):
        """Test image search with invalid file type"""
        # Create a text file
        text_file = io.BytesIO(b"This is not an image")
        
        response = client.post(
            "/image-search",
            files={"file": ("test.txt", text_file, "text/plain")},
            data={"confidence_threshold": 0.7}
        )
        
        assert response.status_code == 400
        data = response.json()
        assert "Unsupported file type" in data["detail"]
    
    def test_image_search_large_file(self):
        """Test image search with file too large"""
        # Create a large dummy file (simulate large image)
        large_file = io.BytesIO(b"x" * (11 * 1024 * 1024))  # 11MB
        
        response = client.post(
            "/image-search",
            files={"file": ("large.jpg", large_file, "image/jpeg")},
            data={"confidence_threshold": 0.7}
        )
        
        assert response.status_code == 413
        data = response.json()
        assert "File too large" in data["detail"]
    
    def test_keyword_test_endpoint(self):
        """Test keyword extraction test endpoint"""
        response = client.get(
            "/keywords/test",
            params={"text": "stainless steel hex head bolt threaded"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "extracted_keywords" in data
        assert "enhanced_keywords" in data
        assert isinstance(data["extracted_keywords"], list)
    
    def test_mock_search_endpoint(self):
        """Test mock search endpoint"""
        response = client.get(
            "/search/mock",
            params={"keywords": "steel,bolt,hex"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert "results" in data
        assert "total_results" in data
        assert isinstance(data["results"], list)

class TestImageProcessor:
    
    def test_image_validation(self):
        """Test image validation"""
        from app.utils.image_processor import ImageProcessor
        
        processor = ImageProcessor()
        
        # Valid image
        image = Image.new('RGB', (200, 200), color='blue')
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        
        assert processor.validate_image(img_bytes.getvalue()) is True
        
        # Invalid data
        assert processor.validate_image(b"not an image") is False
        
        # Too small image
        small_image = Image.new('RGB', (50, 50), color='red')
        small_bytes = io.BytesIO()
        small_image.save(small_bytes, format='JPEG')
        
        assert processor.validate_image(small_bytes.getvalue()) is False
    
    def test_image_preprocessing(self):
        """Test image preprocessing"""
        from app.utils.image_processor import ImageProcessor
        
        processor = ImageProcessor(max_size=(512, 512))
        
        # Create test image
        image = Image.new('RGB', (1000, 1000), color='green')
        img_bytes = io.BytesIO()
        image.save(img_bytes, format='JPEG')
        
        processed_bytes, metadata = processor.preprocess_image(img_bytes.getvalue())
        
        assert processed_bytes is not None
        assert metadata["processed_size"][0] <= 512
        assert metadata["processed_size"][1] <= 512
        assert metadata["original_size"] == (1000, 1000)

class TestKeywordExtractor:
    
    def test_keyword_extraction(self):
        """Test keyword extraction from text"""
        from app.utils.keyword_extractor import KeywordExtractor
        
        extractor = KeywordExtractor()
        
        text = "This is a stainless steel hex head machine screw with fine threads"
        keywords = extractor.extract_keywords(text, max_keywords=10)
        
        assert isinstance(keywords, list)
        assert len(keywords) <= 10
        assert any("steel" in kw.lower() for kw in keywords)
        assert any("screw" in kw.lower() for kw in keywords)
    
    def test_industrial_term_detection(self):
        """Test detection of industrial terms"""
        from app.utils.keyword_extractor import KeywordExtractor
        
        extractor = KeywordExtractor()
        
        # Test materials
        text = "aluminum bracket with stainless steel bolts"
        keywords = extractor.extract_keywords(text)
        
        assert any("aluminum" in kw.lower() for kw in keywords)
        assert any("steel" in kw.lower() for kw in keywords)
        assert any("bolt" in kw.lower() for kw in keywords)
    
    def test_keyword_scoring(self):
        """Test keyword scoring system"""
        from app.utils.keyword_extractor import KeywordExtractor
        
        extractor = KeywordExtractor()
        
        # Product-related terms should score higher
        product_score = extractor._score_keyword("hex head screw", "hex head screw")
        generic_score = extractor._score_keyword("the quick brown", "the quick brown")
        
        assert product_score > generic_score

# Async test for LLaVA service
class TestLLaVAService:
    
    @pytest.mark.asyncio
    async def test_llava_service_initialization(self):
        """Test LLaVA service initialization"""
        from app.services.llava_service import LLaVAService
        
        service = LLaVAService()
        assert service.ollama_host == "http://localhost:11434"
        assert service.model == "llava:13b"
    
    @pytest.mark.asyncio
    @patch('httpx.AsyncClient.post')
    async def test_analyze_image_success(self, mock_post):
        """Test successful image analysis"""
        from app.services.llava_service import LLaVAService
        
        # Mock response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "response": "This image shows a stainless steel hex head machine screw"
        }
        mock_post.return_value = mock_response
        
        service = LLaVAService()
        result = await service.analyze_image("fake_base64_image")
        
        assert result is not None
        assert result.raw_description is not None
        assert isinstance(result.keywords, list)
        assert isinstance(result.attributes, list)

class TestB2BSearchService:
    
    @pytest.mark.asyncio
    async def test_mock_search(self):
        """Test mock search functionality"""
        from app.services.search_service import B2BSearchService
        
        service = B2BSearchService()  # No API URL = mock mode
        
        keywords = ["steel", "hex", "screw"]
        results = await service.search_products(keywords, max_results=10)
        
        assert results.query == "steel hex screw"
        assert len(results.results) <= 10
        assert results.total_results >= 0
        
        # Check if results contain relevant items
        if results.results:
            first_result = results.results[0]
            assert hasattr(first_result, 'product_id')
            assert hasattr(first_result, 'title')
            assert hasattr(first_result, 'supplier')
    
    @pytest.mark.asyncio
    async def test_search_with_empty_keywords(self):
        """Test search with empty keywords"""
        from app.services.search_service import B2BSearchService
        
        service = B2BSearchService()
        results = await service.search_products([], max_results=5)
        
        assert isinstance(results.results, list)
        assert results.query == ""

if __name__ == "__main__":
    pytest.main([__file__, "-v"])