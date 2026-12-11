"""
Utilidades para escribir y verificar los artefactos de cada notebook (`artifacts/<notebook>/`):
rutas legibles, sha256 de archivos y commit actual del repositorio.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from comun.rutas import RAIZ


def ruta_legible(ruta: Path) -> str:
    """Ruta relativa a la raíz del proyecto (absoluta si está fuera de él)."""
    try:
        return Path(ruta).resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        return Path(ruta).as_posix()


def sha256(ruta: Path) -> str:
    """sha256 del archivo, leído en trozos de 16 MB."""
    h = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for trozo in iter(lambda: archivo.read(1 << 24), b""):
            h.update(trozo)
    return h.hexdigest()


def commit_actual() -> Optional[str]:
    """Commit corto de HEAD, o None si la copia no tiene `.git` (por ejemplo, en el servidor)."""
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def redondear(d: dict, decimales: int = 6) -> dict:
    """Redondea los valores float de un dict (para JSON legibles)."""
    return {k: round(float(v), decimales) if isinstance(v, (float, np.floating)) else v for k, v in d.items()}
