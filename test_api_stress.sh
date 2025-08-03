#!/bin/bash

# API Stress Test Script
# Tests the optimized API with multiple concurrent requests

echo "🚀 LLaVA API Stress Test"
echo "======================="

# Check if server is running
if ! curl -s http://localhost:8000/health > /dev/null; then
    echo "❌ Server not running on localhost:8000"
    echo "   Start with: python run.py"
    exit 1
fi

echo "✅ Server is running"

# Get initial memory stats
echo "📊 Initial Memory State:"
curl -s http://localhost:8000/memory/stats | python3 -c "
import sys, json
data = json.load(sys.stdin)
mem = data['memory_stats']
print(f'   RAM: {mem[\"used_ram_gb\"]}GB/{mem[\"total_ram_gb\"]}GB ({mem[\"memory_usage_percent\"]}%)')
print(f'   Process: {mem[\"process_memory_gb\"]}GB')
print(f'   GPU: {mem[\"gpu_allocated_gb\"]}GB allocated')
"

echo ""
echo "🧪 Test 1: Sequential Requests (5 requests)"
echo "--------------------------------------------"

# Test with sample images
for i in {1..5}; do
    echo "Request $i:"
    
    # Use different images if available
    if [ $i -eq 1 ] && [ -f "sample_images/hex_screw.jpg" ]; then
        IMAGE="sample_images/hex_screw.jpg"
    elif [ $i -eq 2 ] && [ -f "sample_images/storage_container.jpg" ]; then
        IMAGE="sample_images/storage_container.jpg"
    else
        # Create a test image if samples don't exist
        python3 -c "
from PIL import Image
import io
colors = ['red', 'green', 'blue', 'yellow', 'purple']
img = Image.new('RGB', (256, 256), colors[$i % 5])
img.save('temp_test_$i.jpg')
" 2>/dev/null
        IMAGE="temp_test_$i.jpg"
    fi
    
    # Make request and capture timing
    START_TIME=$(date +%s.%N)
    RESPONSE=$(curl -s -X POST "http://localhost:8000/image-search" \
        -H "accept: application/json" \
        -H "Content-Type: multipart/form-data" \
        -F "file=@$IMAGE" \
        -F "max_keywords=5" \
        -F "max_results=10")
    END_TIME=$(date +%s.%N)
    
    # Calculate duration
    DURATION=$(echo "$END_TIME - $START_TIME" | bc -l 2>/dev/null || echo "N/A")
    
    # Parse response
    SUCCESS=$(echo "$RESPONSE" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    print('✅' if data.get('success', False) else '❌')
    if 'processing_time_ms' in data:
        print(f'   Processing: {data[\"processing_time_ms\"]}ms')
    if 'extracted_keywords' in data and data['extracted_keywords']:
        keywords = data['extracted_keywords'].get('keywords', [])
        print(f'   Keywords: {len(keywords)} extracted')
except:
    print('❌ Invalid JSON response')
" 2>/dev/null)
    
    echo "   Duration: ${DURATION}s"
    echo "$SUCCESS"
    
    # Get memory usage after request
    MEM_USAGE=$(curl -s http://localhost:8000/memory/stats | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    mem = data['memory_stats']
    print(f'   Memory: {mem[\"memory_usage_percent\"]}% ({mem[\"used_ram_gb\"]}GB)')
except:
    pass
" 2>/dev/null)
    echo "$MEM_USAGE"
    
    echo ""
    
    # Small delay between requests
    sleep 1
done

echo "🧪 Test 2: Rapid Fire Requests (3 concurrent)"
echo "----------------------------------------------"

# Create background requests
for i in {1..3}; do
    (
        echo "Concurrent request $i starting..."
        RESPONSE=$(curl -s -X POST "http://localhost:8000/image-search" \
            -H "accept: application/json" \
            -H "Content-Type: multipart/form-data" \
            -F "file=@sample_images/hex_screw.jpg" \
            -F "max_keywords=3" 2>/dev/null || echo '{"success": false}')
        
        SUCCESS=$(echo "$RESPONSE" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    print('✅' if data.get('success', False) else '❌')
except:
    print('❌')
" 2>/dev/null)
        echo "Concurrent request $i: $SUCCESS"
    ) &
done

# Wait for all background requests to complete
wait

echo ""
echo "🧪 Test 3: Memory Stress Test"
echo "-----------------------------"

# Make several requests without delays to stress memory
echo "Making 3 rapid requests..."
for i in {1..3}; do
    curl -s -X POST "http://localhost:8000/image-search" \
        -H "accept: application/json" \
        -H "Content-Type: multipart/form-data" \
        -F "file=@sample_images/hex_screw.jpg" \
        -F "max_keywords=5" > /dev/null &
done

wait
echo "Rapid requests completed"

# Check memory state
echo ""
echo "📊 Final Memory State:"
curl -s http://localhost:8000/memory/stats | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    mem = data['memory_stats']
    print(f'   RAM: {mem[\"used_ram_gb\"]}GB/{mem[\"total_ram_gb\"]}GB ({mem[\"memory_usage_percent\"]}%)')
    print(f'   Process: {mem[\"process_memory_gb\"]}GB')
    print(f'   GPU: {mem[\"gpu_allocated_gb\"]}GB allocated')
    
    if data.get('should_cleanup', False):
        print('   🧹 Memory cleanup recommended')
    else:
        print('   ✅ Memory usage healthy')
except Exception as e:
    print(f'   ❌ Error reading memory stats: {e}')
"

# Trigger cleanup
echo ""
echo "🧹 Triggering Memory Cleanup:"
CLEANUP_RESULT=$(curl -s -X POST "http://localhost:8000/memory/cleanup")
echo "$CLEANUP_RESULT" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    stats = data.get('cleanup_stats', {})
    freed = stats.get('memory_freed_gb', 0)
    objects = stats.get('objects_collected', 0)
    print(f'   Freed: {freed:.2f}GB')
    print(f'   Objects collected: {objects}')
except:
    print('   ❌ Cleanup failed')
" 2>/dev/null

# Cleanup temporary files
rm -f temp_test_*.jpg 2>/dev/null

echo ""
echo "✅ Stress Test Complete!"
echo ""
echo "📋 Results Summary:"
echo "   - Sequential requests test completed"
echo "   - Concurrent requests test completed"  
echo "   - Memory stress test completed"
echo "   - Memory cleanup tested"
echo ""
echo "💡 Tips:"
echo "   - Monitor memory usage: curl http://localhost:8000/memory/stats"
echo "   - Manual cleanup: curl -X POST http://localhost:8000/memory/cleanup"
echo "   - Health check: curl http://localhost:8000/health"