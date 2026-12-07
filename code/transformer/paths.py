import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("FEDSLOP_TRANSFORMER_ASSETS", ROOT.parents[1] / "data" / "transformer_assets")).expanduser()
