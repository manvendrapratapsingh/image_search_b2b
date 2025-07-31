# B2B Image Search System

AI-powered image recognition system for non-branded B2B product search using LLaVA vision-language model.

## 🎯 Project Overview

This system enables B2B users (inventory managers, procurement specialists) to upload images of generic or unbranded products and automatically search for similar items in a B2B marketplace. The system uses computer vision and natural language processing to extract product attributes and generate relevant search queries.

### Key Features

- **Image Upload & Processing**: Support for JPG, JPEG, PNG images up to 10MB
- **LLaVA Integration**: Uses local LLaVA model via Ollama for image analysis
- **Smart Keyword Extraction**: Advanced NLP for extracting B2B-relevant keywords
- **Mock B2B Search**: Simulated B2B product search with realistic results
- **Web Demo Interface**: User-friendly web interface for testing
- **REST API**: Complete API for integration with existing systems
- **Docker Support**: Easy deployment with Docker Compose

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Interface │    │   FastAPI       │    │   LLaVA Model   │
│   (HTML/JS)     │◄──►│   Backend       │◄──►│   (via Ollama)  │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │
                              ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   Keyword       │    │   B2B Search    │
                       │   Extractor     │◄──►│   Service       │
                       └─────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running
- LLaVA model downloaded in Ollama

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd image_search_b2b
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Ollama and LLaVA**
   ```bash
   # Install Ollama (if not already installed)
   curl -fsSL https://ollama.ai/install.sh | sh
   
   # Pull LLaVA model
   ollama pull llava:13b
   
   # Start Ollama service
   ollama serve
   ```

4. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Run the application**
   ```bash
   # Development mode
   uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
   
   # Or using Python
   python -m app.main
   ```

6. **Access the application**
   - Web Interface: http://localhost:8000
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 📡 API Usage

### Upload Image for Search

**Endpoint:** `POST /image-search`

**Parameters:**
- `file`: Image file (JPG, JPEG, PNG)
- `confidence_threshold`: Minimum confidence (0.0-1.0, default: 0.7)
- `max_keywords`: Maximum keywords to extract (1-20, default: 10)
- `max_results`: Maximum search results (1-50, default: 20)

**Example with curl:**

```bash
curl -X POST "http://localhost:8000/image-search" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/product/image.jpg" \
  -F "confidence_threshold=0.7" \
  -F "max_keywords=10" \
  -F "max_results=20"
```

**Example Response:**

```json
{
  "success": true,
  "message": "Image processed and search completed successfully",
  "extracted_keywords": {
    "keywords": ["hex head", "machine screw", "steel", "threaded"],
    "attributes": [
      {
        "name": "material",
        "value": "steel",
        "confidence": 0.8
      }
    ],
    "raw_description": "This image shows a hex head machine screw made of steel...",
    "confidence_score": 0.85
  },
  "search_results": {
    "query": "hex head machine screw steel threaded",
    "total_results": 15,
    "results": [
      {
        "product_id": "PROD-1001",
        "title": "Hex Head Cap Screw - Stainless Steel",
        "description": "High-grade stainless steel hex head cap screws...",
        "price": "$0.15 - $2.50 each",
        "supplier": "Industrial Supply Co.",
        "relevance_score": 0.95,
        "attributes": {
          "material": "stainless steel",
          "head_type": "hex",
          "thread": "fully threaded"
        }
      }
    ],
    "search_time_ms": 245
  },
  "processing_time_ms": 3420,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Test Endpoints

**Health Check:**
```bash
curl http://localhost:8000/health
```

**Test Keyword Extraction:**
```bash
curl "http://localhost:8000/keywords/test?text=stainless steel hex head bolt"
```

**Test Mock Search:**
```bash
curl "http://localhost:8000/search/mock?keywords=steel,bolt,hex"
```

## 🧪 Testing Examples

### Sample Images and Expected Results

1. **Industrial Screw**
   - Upload: Metal screw with hex head
   - Expected Keywords: `["hex head", "screw", "steel", "threaded", "fastener"]`
   - Expected Results: Various hex head screws and bolts

2. **Storage Container**
   - Upload: Plastic storage bin
   - Expected Keywords: `["container", "plastic", "storage", "bin", "rectangular"]`
   - Expected Results: Industrial storage containers and bins

3. **Wooden Pallet**
   - Upload: Standard wood pallet
   - Expected Keywords: `["pallet", "wood", "wooden", "shipping", "logistics"]`
   - Expected Results: Various wooden pallets and shipping materials

### Testing with Python

```python
import requests
import json

# Test image upload
def test_image_search(image_path):
    url = "http://localhost:8000/image-search"
    
    with open(image_path, 'rb') as image_file:
        files = {'file': image_file}
        data = {
            'confidence_threshold': 0.7,
            'max_keywords': 10,
            'max_results': 20
        }
        
        response = requests.post(url, files=files, data=data)
        
    return response.json()

# Example usage
result = test_image_search("sample_images/hex_screw.jpg")
print(json.dumps(result, indent=2))
```

### Testing with JavaScript

```javascript
async function testImageSearch(file) {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('confidence_threshold', '0.7');
    formData.append('max_keywords', '10');
    formData.append('max_results', '20');

    try {
        const response = await fetch('/image-search', {
            method: 'POST',
            body: formData
        });
        
        const result = await response.json();
        console.log(result);
        return result;
    } catch (error) {
        console.error('Error:', error);
    }
}
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `LLAVA_MODEL` | LLaVA model name | `llava:13b` |
| `B2B_SEARCH_API_URL` | Real B2B API URL | None (uses mock) |
| `B2B_API_KEY` | B2B API key | None |
| `MAX_IMAGE_SIZE` | Max image size in bytes | `10485760` (10MB) |
| `ALLOWED_EXTENSIONS` | Allowed file extensions | `jpg,jpeg,png` |
| `LOG_LEVEL` | Logging level | `INFO` |

### Customizing Industrial Terms

Edit `app/utils/keyword_extractor.py` to add domain-specific terms:

```python
self.industrial_terms = {
    'materials': {'steel', 'aluminum', 'plastic', ...},
    'products': {'screw', 'bolt', 'container', ...},
    'shapes': {'round', 'square', 'hexagonal', ...},
    # Add your custom terms here
}
```

## 🏢 Production Deployment

### Performance Optimization

1. **Use GPU acceleration for LLaVA:**
   ```yaml
   # In docker-compose.yml
   deploy:
     resources:
       reservations:
         devices:
           - driver: nvidia
             count: 1
             capabilities: [gpu]
   ```

2. **Scale with multiple workers:**
   ```bash
   uvicorn app.main:app --workers 4 --host 0.0.0.0 --port 8000
   ```

3. **Use Redis for caching:**
   ```python
   # Add Redis caching for frequent searches
   import redis
   cache = redis.Redis(host='localhost', port=6379, db=0)
   ```

### Monitoring

- **Health endpoint:** `/health` - Check service status
- **Metrics:** Add Prometheus metrics for production monitoring
- **Logging:** Structured JSON logs for centralized logging

### Security

- **Rate limiting:** Implement rate limiting for API endpoints
- **Authentication:** Add API key authentication for production
- **File validation:** Enhanced file type and content validation
- **CORS:** Configure CORS for production domains

## 🔍 Troubleshooting

### Common Issues

1. **Ollama connection failed**
   ```bash
   # Check if Ollama is running
   curl http://localhost:11434/api/tags
   
   # Restart Ollama
   ollama serve
   ```

2. **LLaVA model not found**
   ```bash
   # List available models
   ollama list
   
   # Pull LLaVA model
   ollama pull llava:13b
   ```

3. **Image processing errors**
   - Check file format (JPG, JPEG, PNG only)
   - Verify file size is under 10MB
   - Ensure image is not corrupted

4. **Low quality results**
   - Use higher resolution images
   - Ensure good lighting and focus
   - Adjust confidence threshold
   - Add domain-specific terms to keyword extractor

### Debug Mode

Enable debug logging:
```bash
export LOG_LEVEL=DEBUG
uvicorn app.main:app --reload
```

### Performance Issues

- **GPU Usage:** Use GPU-enabled Ollama for faster processing
- **Model Size:** Consider using smaller LLaVA models for faster inference
- **Caching:** Implement result caching for repeated queries

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📞 Support

For issues and questions:
- Open an issue on GitHub
- Check the troubleshooting section
- Review API documentation at `/docs`