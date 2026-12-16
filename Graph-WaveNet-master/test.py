"""Run Graph-WaveNet with the repository STF data pipeline."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_baseline import main

    main("Graph-WaveNet", test_only=True)
