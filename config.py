import os
import sys
from pathlib import Path

# Los mapas y sus archivos temporales comparten unidad para el reemplazo atómico.
_EXTERNO = Path("E:/Cache_RG")
CACHE_DIR = _EXTERNO if _EXTERNO.is_dir() else Path(__file__).resolve().parent / "cache"

if CACHE_DIR == _EXTERNO:
    os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE_DIR / "numba"))
    if "numba" in sys.modules:
        sys.modules["numba"].config.reload_config()
