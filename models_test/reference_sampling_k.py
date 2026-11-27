"""Fixed seed10 K9 score + H14 localization; only normal references change."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference_sampling_workflow import main

if __name__ == '__main__':
    main('K_dual', Path(__file__).stem)
