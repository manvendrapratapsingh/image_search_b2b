#!/usr/bin/env python3
"""
Sample test script to demonstrate the B2B Image Search API
"""

import requests
import json
import os
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import io

# API Configuration
API_BASE_URL = "http://localhost:8000"

def create_sample_images():
    """Create sample images for testing"""
    samples_dir = Path("sample_images")
    samples_dir.mkdir(exist_ok=True)
    
    # Create a hex screw image
    img = Image.new('RGB', (400, 400), color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw a hex head screw representation
    # Hex head
    hex_points = []
    center_x, center_y = 200, 150
    radius = 60
    for i in range(6):
        angle = i * 60 * 3.14159 / 180
        x = center_x + radius * (angle ** 0.5)  # Simplified hex approximation
        y = center_y + radius * ((i % 2) * 0.5)
        hex_points.append((x, y))
    
    draw.polygon(hex_points, fill='silver', outline='black', width=3)
    
    # Screw shaft
    draw.rectangle([190, 210, 210, 350], fill='silver', outline='black', width=2)
    
    # Thread lines
    for y in range(220, 340, 10):
        draw.line([185, y, 215, y], fill='gray', width=1)
    
    # Add text label
    try:
        font = ImageFont.load_default()
        draw.text((50, 50), "Hex Head Machine Screw", fill='black', font=font)
        draw.text((50, 70), "Stainless Steel", fill='black', font=font)
    except:
        draw.text((50, 50), "Hex Head Machine Screw", fill='black')
        draw.text((50, 70), "Stainless Steel", fill='black')
    
    img.save(samples_dir / "hex_screw.jpg", "JPEG")
    print(f"✓ Created sample image: {samples_dir / 'hex_screw.jpg'}")
    
    # Create a storage container image
    img2 = Image.new('RGB', (400, 300), color='lightblue')
    draw2 = ImageDraw.Draw(img2)
    
    # Draw container
    draw2.rectangle([50, 80, 350, 220], fill='lightgray', outline='black', width=3)
    draw2.rectangle([60, 90, 340, 100], fill='darkgray', outline='black', width=2)  # Lid
    
    # Handle
    draw2.ellipse([180, 70, 220, 90], fill='silver', outline='black', width=2)
    
    # Add text
    try:
        font = ImageFont.load_default()
        draw2.text((100, 30), "Industrial Storage Container", fill='black', font=font)
        draw2.text((150, 50), "50L Capacity", fill='black', font=font)
    except:
        draw2.text((100, 30), "Industrial Storage Container", fill='black')
        draw2.text((150, 50), "50L Capacity", fill='black')
    
    img2.save(samples_dir / "storage_container.jpg", "JPEG")
    print(f"✓ Created sample image: {samples_dir / 'storage_container.jpg'}")
    
    return [samples_dir / "hex_screw.jpg", samples_dir / "storage_container.jpg"]

def test_health_check():
    """Test the health check endpoint"""
    print("\n🏥 Testing Health Check...")
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=10)
        if response.status_code == 200:
            data = response.json()
            print(f"✓ Health check passed: {data['status']}")
            print(f"  Services: {data['services']}")
            return True
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False

def test_keyword_extraction():
    """Test the keyword extraction endpoint"""
    print("\n🏷️ Testing Keyword Extraction...")
    test_texts = [
        "stainless steel hex head machine screw with fine threads",
        "industrial plastic storage container with secure lid",
        "wooden shipping pallet heat treated ISPM-15 compliant"
    ]
    
    for text in test_texts:
        try:
            response = requests.get(
                f"{API_BASE_URL}/keywords/test",
                params={"text": text},
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✓ Text: {text}")
                print(f"  Keywords: {data['extracted_keywords'][:5]}")  # Show first 5
                print(f"  Enhanced: {data['enhanced_keywords'][:5]}")
            else:
                print(f"❌ Keyword extraction failed for: {text}")
        except Exception as e:
            print(f"❌ Error testing keywords: {e}")

def test_mock_search():
    """Test the mock search endpoint"""
    print("\n🔍 Testing Mock Search...")
    test_keywords = [
        "steel,hex,screw",
        "plastic,container,storage",
        "wood,pallet,shipping"
    ]
    
    for keywords in test_keywords:
        try:
            response = requests.get(
                f"{API_BASE_URL}/search/mock",
                params={"keywords": keywords},
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"✓ Keywords: {keywords}")
                print(f"  Query: {data['query']}")
                print(f"  Results: {data['total_results']} found")
                if data['results']:
                    first_result = data['results'][0]
                    print(f"  Top result: {first_result['title']}")
            else:
                print(f"❌ Mock search failed for: {keywords}")
        except Exception as e:
            print(f"❌ Error testing mock search: {e}")

def test_image_search(image_path):
    """Test the main image search endpoint"""
    print(f"\n📷 Testing Image Search: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"❌ Image file not found: {image_path}")
        return None
    
    try:
        with open(image_path, 'rb') as image_file:
            files = {'file': (os.path.basename(image_path), image_file, 'image/jpeg')}
            data = {
                'confidence_threshold': 0.6,
                'max_keywords': 8,
                'max_results': 15
            }
            
            print("  📤 Uploading image...")
            start_time = time.time()
            
            response = requests.post(
                f"{API_BASE_URL}/image-search",
                files=files,
                data=data,
                timeout=60  # Increased timeout for image processing
            )
            
            elapsed_time = time.time() - start_time
            print(f"  ⏱️ Request completed in {elapsed_time:.2f}s")
            
            if response.status_code == 200:
                result = response.json()
                
                if result['success']:
                    print("✓ Image search successful!")
                    
                    # Display extracted keywords
                    if result.get('extracted_keywords'):
                        keywords = result['extracted_keywords']
                        print(f"  🏷️ Keywords: {keywords.get('keywords', [])}")
                        print(f"  🎯 Confidence: {keywords.get('confidence_score', 'N/A')}")
                        print(f"  📝 Description: {keywords.get('raw_description', '')[:100]}...")
                    
                    # Display search results
                    if result.get('search_results'):
                        search_results = result['search_results']
                        print(f"  🔍 Search query: {search_results.get('query', '')}")
                        print(f"  📊 Total results: {search_results.get('total_results', 0)}")
                        
                        results = search_results.get('results', [])
                        print(f"  📦 Top {min(3, len(results))} results:")
                        for i, result_item in enumerate(results[:3]):
                            print(f"    {i+1}. {result_item.get('title', 'N/A')}")
                            print(f"       Supplier: {result_item.get('supplier', 'N/A')}")
                            print(f"       Price: {result_item.get('price', 'N/A')}")
                            print(f"       Score: {result_item.get('relevance_score', 0):.2f}")
                    
                    print(f"  ⚡ Processing time: {result.get('processing_time_ms', 0)}ms")
                    return result
                else:
                    print(f"❌ Image search failed: {result['message']}")
                    if result.get('error_details'):
                        print(f"  Error details: {result['error_details']}")
                    return None
            else:
                print(f"❌ HTTP Error {response.status_code}: {response.text}")
                return None
                
    except Exception as e:
        print(f"❌ Error during image search: {e}")
        return None

def main():
    """Main test function"""
    print("🧪 B2B Image Search API Test Suite")
    print("=" * 50)
    
    # Test basic endpoints first
    if not test_health_check():
        print("\n❌ Server is not responding. Please make sure it's running:")
        print("   python run.py")
        return
    
    test_keyword_extraction()
    test_mock_search()
    
    # Create sample images
    print("\n📸 Creating sample images...")
    sample_images = create_sample_images()
    
    # Test image search with samples
    for image_path in sample_images:
        test_image_search(image_path)
        time.sleep(1)  # Brief pause between tests
    
    # Test with user's own image if provided
    if len(os.sys.argv) > 1:
        user_image = os.sys.argv[1]
        if os.path.exists(user_image):
            test_image_search(user_image)
        else:
            print(f"\n⚠️ User provided image not found: {user_image}")
    
    print("\n✅ Test suite completed!")
    print("\n💡 Tips for better results:")
    print("   • Use high-quality, well-lit images")
    print("   • Ensure the product is clearly visible")
    print("   • Try different angles and lighting conditions")
    print("   • Check that Ollama is running with LLaVA model for best results")
    
    print(f"\n🌐 Web interface: {API_BASE_URL}")
    print(f"📚 API documentation: {API_BASE_URL}/docs")

if __name__ == "__main__":
    main()