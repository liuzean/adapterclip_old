"""Original A seed10 epoch15; reference seeds20/30, six datasets and 1/2/4 shots."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference_sampling_workflow import main

if __name__ == '__main__':
    main('original_A', Path(__file__).stem)
