#!/bin/bash

# B2B Image Search Server Startup Script

echo "🚀 Starting B2B Image Search Server..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found. Creating one..."
    python3 -m venv venv
    echo "✅ Virtual environment created"
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source venv/bin/activate

# Check if dependencies are installed
echo "🔍 Checking dependencies..."
python -c "import fastapi" 2>/dev/null || {
    echo "📥 Installing dependencies..."
    pip install -r requirements.txt
}

# Kill any existing server
echo "🔄 Stopping any existing server..."
pkill -f uvicorn 2>/dev/null || true

# Wait a moment
sleep 2

# Start the server
echo "🌟 Starting server on http://localhost:8000"
echo "📖 API docs available at http://localhost:8000/docs"
echo "❤️  Health check at http://localhost:8000/health"
echo ""
echo "Press Ctrl+C to stop the server"
echo "=================================="

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload