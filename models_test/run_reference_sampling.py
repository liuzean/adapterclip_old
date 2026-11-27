"""Test A, K dual and Q sequentially with fixed seed10 weights and shared references.

From the project root run python .\\models_test\\run_reference_sampling.py.
Each method completes reference seeds20/30, six datasets, and 1/2/4 shots.
Every dataset/shot owns a subprocess and releases its CUDA state on exit.
Use --status SESSION to inspect progress or --resume_from SESSION to continue.
Results are saved below results/run_reference_sampling/model10_ref20_30.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference_sampling_workflow import main

if __name__ == '__main__':
    main(None, Path(__file__).stem)
