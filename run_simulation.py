"""
STRATOS Earth-Satellite 3D Visualization - Runner
==================================================
Run this script to start the complete simulation.

Prerequisites:
    1. Run: python setup_visualization.py (creates all files)
    2. Run: cd visualization/frontend && npm install

Usage:
    python run_simulation.py
"""

import os
import sys
import subprocess
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).parent
VIZ_DIR = BASE_DIR / "visualization"
FRONTEND_DIR = VIZ_DIR / "frontend"
BACKEND_DIR = VIZ_DIR / "backend"


def check_setup():
    """Check if setup has been run."""
    if not BACKEND_DIR.exists():
        print("✗ Visualization not set up. Run first:")
        print("    python setup_visualization.py")
        return False
    if not (FRONTEND_DIR / "node_modules").exists():
        print("✗ Frontend dependencies not installed. Run first:")
        print("    cd visualization/frontend && npm install")
        return False
    return True


def check_node():
    """Check if Node.js is installed."""
    try:
        result = subprocess.run(["node", "--version"], capture_output=True, text=True)
        print(f"✓ Node.js {result.stdout.strip()}")
        return True
    except FileNotFoundError:
        print("✗ Node.js not found. Please install from https://nodejs.org/")
        return False


def start_backend():
    """Start the FastAPI backend server."""
    print("Starting backend server...")
    backend_process = subprocess.Popen(
        [sys.executable, "server.py"],
        cwd=BACKEND_DIR,
    )
    time.sleep(2)  # Wait for server to start
    print("✓ Backend running on http://localhost:8000")
    return backend_process


def start_frontend():
    """Start the Vite development server."""
    print("Starting frontend server...")
    frontend_process = subprocess.Popen(
        ["npm", "run", "dev"],
        cwd=FRONTEND_DIR,
        shell=True,
    )
    time.sleep(3)  # Wait for Vite to start
    print("✓ Frontend running on http://localhost:5173")
    return frontend_process


def main():
    print("=" * 60)
    print("🛰️  STRATOS Earth-Satellite 3D Visualization")
    print("=" * 60)
    print()

    # Check prerequisites
    if not check_setup():
        return
    
    if not check_node():
        return

    # Start servers
    backend = start_backend()
    frontend = start_frontend()

    # Open browser
    print("\nOpening browser...")
    time.sleep(1)
    webbrowser.open("http://localhost:5173")

    print()
    print("=" * 60)
    print("🚀 Simulation running!")
    print("=" * 60)
    print()
    print("  Frontend: http://localhost:5173")
    print("  Backend:  http://localhost:8000")
    print()
    print("Press Ctrl+C to stop both servers.")
    print()

    try:
        frontend.wait()
    except KeyboardInterrupt:
        print("\n\nShutting down...")
        backend.terminate()
        frontend.terminate()
        print("Goodbye! 👋")


if __name__ == "__main__":
    main()
