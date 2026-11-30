#!/usr/bin/env python3
"""run_app.py - Master launcher for the Face Recognition System.
Configures environment variables, ensures database is initialized,
and launches the Streamlit Web Application at http://localhost:8501.
"""
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_BIN = os.path.join(BASE_DIR, ".venv", "bin")
STREAMLIT_PATH = os.path.join(VENV_BIN, "streamlit")
PYTHON_PATH = os.path.join(VENV_BIN, "python")

def setup_env():
    os.chdir(BASE_DIR)
    os.environ["HOME"] = "/tmp"
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

    os.makedirs("/tmp/matplotlib_cache", exist_ok=True)
    os.makedirs("/tmp/.streamlit", exist_ok=True)
    with open("/tmp/.streamlit/credentials.toml", "w") as f:
        f.write('[general]\nemail = ""\n')

def main():
    setup_env()

    # Check for CLI or Tkinter arguments
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        if mode in ("--cli", "-c"):
            print("Launching Terminal CLI Menu...")
            os.system(f'"{PYTHON_PATH}" cli_app.py')
            return
        elif mode in ("--gui", "--tk", "-g"):
            print("Launching Native Tkinter GUI...")
            os.system(f'"{PYTHON_PATH}" tkinter_gui.py')
            return

    print("=" * 65)
    print("  SIAMESE NEURAL NETWORK FACE RECOGNITION SYSTEM (LAB 06)")
    print("=" * 65)
    print("  🚀 Launching Streamlit Web Application...")
    print("  🌐 Access URL : http://localhost:8501")
    print("  📂 Project Dir: " + BASE_DIR)
    print("=" * 65)
    print("Press Ctrl+C to terminate the application server.\n")

    cmd = [
        STREAMLIT_PATH if os.path.exists(STREAMLIT_PATH) else "streamlit",
        "run",
        os.path.join(BASE_DIR, "app.py"),
        "--server.port=8501",
        "--server.address=localhost",
        "--browser.gatherUsageStats=false"
    ]
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n[Application stopped by user]")

if __name__ == "__main__":
    main()
