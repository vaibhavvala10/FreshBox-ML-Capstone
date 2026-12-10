import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

scripts = [
    "src/rebuild_cleaning.py",
    "src/rebuild_segments.py",
    "src/rebuild_churn.py",
    "src/rebuild_forecast.py",
    "src/rebuild_vouchers.py",
]

for script in scripts:
    print(f"\n{'=' * 60}")
    print(f"RUNNING: {script}")
    print("=" * 60)
    subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=ROOT,
        check=True
    )

print("\nALL FIVE PHASES REBUILT SUCCESSFULLY.")
