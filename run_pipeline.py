import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

stages = [
    ("Phase 1: cleaning and daily audit", "src/data_cleaning.py"),
    ("Phase 2: segmentation and personas", "src/segmentation.py"),
    ("Phase 3: churn predictions", "src/churn_prediction.py"),
    ("Phase 4: city order forecast", "src/forecasting.py"),
    ("Phase 5: voucher selection", "src/rebuild_vouchers.py"),
]

for stage, script in stages:
    print(f"\n{'=' * 60}")
    print(f"{stage}\nRUNNING: {script}")
    print("=" * 60)
    subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=ROOT,
        check=True
    )

print("\nALL PIPELINE STAGES COMPLETED SUCCESSFULLY.")
