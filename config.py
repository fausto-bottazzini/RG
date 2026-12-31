"""Ubicación de la caché del proyecto y configuración opcional de cada equipo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"

if (ROOT / "config_local.py").is_file():  # La configuración local tiene prioridad.
    from config_local import CACHE_DIR
