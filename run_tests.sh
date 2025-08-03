#!/bin/bash

# LLaVA Memory Optimization Test Suite
# Run this script to validate all optimizations

echo "🧪 LLaVA Memory Optimization Test Suite"
echo "======================================="

# Check if virtual environment is activated
if [[ "$VIRTUAL_ENV" == "" ]]; then
    echo "⚠️  Warning: Virtual environment not detected"
    echo "   Consider running: source venv/bin/activate"
fi

# Install test dependencies if needed
echo "📦 Installing test dependencies..."
pip install pytest pytest-asyncio pytest-mock > /dev/null 2>&1

# Check system memory
echo "💾 System Memory Check:"
python3 -c "
import psutil
mem = psutil.virtual_memory()
print(f'   Total RAM: {mem.total / 1024**3:.1f}GB')
print(f'   Available: {mem.available / 1024**3:.1f}GB ({mem.available/mem.total*100:.1f}%)')
if mem.total < 16 * 1024**3:
    print('   ⚠️  Warning: Less than 16GB RAM detected')
"

# Check PyTorch availability
echo "🔧 PyTorch Device Check:"
python3 -c "
try:
    import torch
    print(f'   PyTorch version: {torch.__version__}')
    print(f'   MPS available: {torch.backends.mps.is_available()}')
    print(f'   CUDA available: {torch.cuda.is_available()}')
except ImportError:
    print('   ⚠️  PyTorch not installed - quantized model tests will be skipped')
"

echo ""
echo "🚀 Running Memory Optimization Tests..."
echo "--------------------------------------"

# Run basic memory optimization tests
echo "1️⃣  Basic Memory Management Tests:"
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_memory_manager_stats -v
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_memory_cleanup -v
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_memory_threshold_check -v

echo ""
echo "2️⃣  Image Processing Optimization Tests:"
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_image_processor_memory_optimization -v
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_memory_usage_estimation -v
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_image_validation_memory_safe -v

echo ""
echo "3️⃣  Model Memory Tests (may take longer):"
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_quantized_model_memory_efficiency -v
python -m pytest tests/test_memory_optimization.py::TestMemoryOptimization::test_multiple_requests_memory_stability -v

echo ""
echo "4️⃣  Stress Tests (comprehensive):"
python -m pytest tests/test_stress.py::TestStressScenarios::test_sequential_requests_memory_stability -v -s
python -m pytest tests/test_stress.py::TestStressScenarios::test_large_file_handling -v
python -m pytest tests/test_stress.py::TestStressScenarios::test_memory_pressure_simulation -v

echo ""
echo "📊 Final Memory State:"
python3 -c "
from app.services.memory_manager import memory_manager
stats = memory_manager.get_memory_stats()
print(f'   RAM Usage: {stats.used_ram_gb:.1f}/{stats.total_ram_gb:.1f}GB ({stats.used_ram_gb/stats.total_ram_gb*100:.1f}%)')
print(f'   Process Memory: {stats.process_memory_gb:.1f}GB')
print(f'   GPU Allocated: {stats.gpu_allocated_gb:.1f}GB')
"

echo ""
echo "✅ Test Suite Complete!"
echo ""
echo "📋 Next Steps:"
echo "   1. Start the server: python run.py"
echo "   2. Test API endpoint: curl -X POST http://localhost:8000/image-search -F 'file=@sample_images/hex_screw.jpg'"
echo "   3. Monitor memory: curl http://localhost:8000/memory/stats"
echo "   4. Run stress test: bash test_api_stress.sh"
echo ""
echo "📚 For detailed information, see: OPTIMIZATION_REPORT.md"