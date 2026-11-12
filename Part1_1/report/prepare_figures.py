"""Copy verified experiment figures into a stable report-relative asset directory."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "adirondack_sgbm.png": ROOT / "outputs/baseline/Adirondack/sgbm/comparison.png",
    "sensitivity.png": ROOT / "outputs/baseline/sensitivity/sensitivity.png",
    "failure_crops.png": ROOT / "outputs/baseline/diagnostics/failure_crops.png",
}

def main():
    target = ROOT / "report/figures"
    target.mkdir(parents=True, exist_ok=True)
    for name, source in SOURCES.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copyfile(source, target / name)
        print(f"{name}: {source.stat().st_size} bytes")

if __name__ == "__main__":
    main()
