#!/usr/bin/env python3
"""
Simple script to run the B2B Image Search application
"""

import os
import sys
import subprocess
import signal
from pathlib import Path

def check_ollama():
    """Check if Ollama is running and has LLaVA model"""
    try:
        import requests
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            llava_models = [m for m in models if "llava" in m.get("name", "").lower()]
            if llava_models:
                print(f"✓ Ollama is running with LLaVA models: {[m['name'] for m in llava_models]}")
                return True
            else:
                print("⚠️  Ollama is running but no LLaVA models found")
                print("Please run: ollama pull llava:13b")
                return False
        else:
            print("❌ Ollama is not responding")
            return False
    except Exception as e:
        print(f"❌ Cannot connect to Ollama: {e}")
        print("Please make sure Ollama is installed and running:")
        print("  1. Install: curl -fsSL https://ollama.ai/install.sh | sh")
        print("  2. Start: ollama serve")
        print("  3. Pull model: ollama pull llava:13b")
        return False

def install_dependencies():
    """Install Python dependencies"""
    print("📦 Installing dependencies...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True, capture_output=True)
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def run_server(host="0.0.0.0", port=8000, reload=True):
    """Run the FastAPI server"""
    print(f"🚀 Starting server on http://{host}:{port}")
    print("📱 Web interface: http://localhost:8000")
    print("📚 API docs: http://localhost:8000/docs")
    print("🔍 Health check: http://localhost:8000/health")
    print("\nPress Ctrl+C to stop the server")
    
    try:
        # Try to import uvicorn
        import uvicorn
        
        # Run the server
        uvicorn.run(
            "app.main:app",
            host=host,
            port=port,
            reload=reload,
            log_level="info",
            access_log=True
        )
    except ImportError:
        print("❌ uvicorn not found. Installing...")
        subprocess.run([sys.executable, "-m", "pip", "install", "uvicorn[standard]"], check=True)
        import uvicorn
        uvicorn.run("app.main:app", host=host, port=port, reload=reload)
    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except Exception as e:
        print(f"❌ Server error: {e}")

def main():
    """Main function"""
    print("🔍 B2B Image Search System")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not Path("app").exists() or not Path("requirements.txt").exists():
        print("❌ Please run this script from the project root directory")
        sys.exit(1)
    
    # Check dependencies
    try:
        import fastapi
        import uvicorn
        print("✓ FastAPI and Uvicorn found")
    except ImportError:
        if not install_dependencies():
            sys.exit(1)
    
    # Check Ollama
    if not check_ollama():
        print("\n⚠️  Ollama/LLaVA not available. The system will use mock responses.")
        response = input("Continue anyway? (y/N): ").lower().strip()
        if response != 'y':
            sys.exit(1)
    
    # Parse command line arguments
    host = "0.0.0.0"
    port = 8000
    reload = True
    
    if len(sys.argv) > 1:
        if "--help" in sys.argv or "-h" in sys.argv:
            print("\nUsage:")
            print("  python run.py [--host HOST] [--port PORT] [--no-reload]")
            print("\nOptions:")
            print("  --host HOST     Host to bind to (default: 0.0.0.0)")
            print("  --port PORT     Port to bind to (default: 8000)")
            print("  --no-reload     Disable auto-reload")
            sys.exit(0)
        
        for i, arg in enumerate(sys.argv):
            if arg == "--host" and i + 1 < len(sys.argv):
                host = sys.argv[i + 1]
            elif arg == "--port" and i + 1 < len(sys.argv):
                port = int(sys.argv[i + 1])
            elif arg == "--no-reload":
                reload = False
    
    # Run the server
    run_server(host, port, reload)

if __name__ == "__main__":
    main()