#!/usr/bin/env python3
"""
setup_and_run.py
One-shot script: installs deps, generates dataset, starts Flask.
"""
import subprocess, sys, os
from pathlib import Path

BASE = Path(__file__).parent

def run(cmd, **kw):
    print(f"\n$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kw)

print("=" * 60)
print("  VisionIQ Setup")
print("=" * 60)

# 1. Install requirements
run([sys.executable, "-m", "pip", "install", "-r", str(BASE / "requirements.txt")])

# 2. Generate dataset
run([sys.executable, str(BASE / "create_dataset.py")])

# 3. Start app
print("\n🚀  Starting Flask server…")
run([sys.executable, str(BASE / "app.py")])
