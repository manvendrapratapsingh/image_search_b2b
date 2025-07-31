#!/usr/bin/env python3
"""
Test script to demonstrate the enhanced logging features
Shows LLaVA output and final search terms in detail
"""

import requests
import json
import time
from PIL import Image
import io

def create_test_image():
    """Create a simple test image"""
    img = Image.new('RGB', (400, 300), color='lightgray')
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG', quality=85)
    img_bytes.seek(0)
    return img_bytes.getvalue()

def test_with_logging():
    """Test the API and trigger detailed logging"""
    print("🧪 Testing B2B Image Search with Enhanced Logging")
    print("=" * 60)
    
    # Create test image
    image_data = create_test_image()
    print(f"📸 Created test image ({len(image_data)} bytes)")
    
    # Prepare request
    files = {'file': ('test_product.jpg', image_data, 'image/jpeg')}
    data = {
        'confidence_threshold': 0.7,
        'max_keywords': 8,
        'max_results': 10
    }
    
    print("📤 Uploading image to API...")
    print("⏳ Processing... (check server logs for detailed output)")
    print()
    
    # Make request
    try:
        start_time = time.time()
        response = requests.post(
            'http://localhost:8000/image-search',
            files=files,
            data=data,
            timeout=30
        )
        elapsed = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            print("✅ SUCCESS! Request completed")
            print(f"⏱️  Total processing time: {elapsed:.2f}s")
            print()
            
            # Show summary (detailed logs are in server output)
            if result.get('success'):
                print("📊 SUMMARY:")
                keywords = result.get('extracted_keywords', {}).get('keywords', [])
                print(f"🏷️  Extracted {len(keywords)} keywords: {keywords}")
                
                search_results = result.get('search_results', {})
                total_results = search_results.get('total_results', 0)
                print(f"🔍 Found {total_results} matching products")
                
                print()
                print("💡 DETAILED LOGS:")
                print("   👀 Look at the server terminal for detailed logs showing:")
                print("   🤖 LLaVA raw output (full AI description)")
                print("   🔧 Keyword enhancement process")
                print("   🔍 Final search terms used")
                print("   📊 Search results summary")
            else:
                print(f"❌ Error: {result.get('message', 'Unknown error')}")
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            print(response.text)
            
    except Exception as e:
        print(f"❌ Request failed: {e}")
    
    print()
    print("🎯 TO SEE DETAILED LOGS:")
    print("   Look at your server terminal where you ran 'uvicorn app.main:app'")
    print("   You should see detailed logs with:")
    print("   • 🤖 LLaVA AI output")
    print("   • 🔧 Keyword processing")
    print("   • 🔍 Search terms")
    print("   • 📊 Results summary")

if __name__ == "__main__":
    test_with_logging()