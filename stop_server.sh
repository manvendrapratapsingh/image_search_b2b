#!/bin/bash

# B2B Image Search Server Stop Script

echo "🛑 Stopping B2B Image Search Server..."

# Kill uvicorn processes
pkill -f uvicorn

# Wait a moment
sleep 2

# Check if any processes are still running
if pgrep -f uvicorn > /dev/null; then
    echo "⚠️  Force killing remaining processes..."
    pkill -9 -f uvicorn
else
    echo "✅ Server stopped successfully"
fi