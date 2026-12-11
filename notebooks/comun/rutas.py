"""
Rutas del proyecto, resueltas desde la raíz del repositorio.

Todos los notebooks importan las rutas desde aquí en lugar de escribir rutas
relativas al directorio de trabajo o rutas absolutas de una sola máquina
(hallazgo D-02 de docs/deuda_tecnica_notebooks.md).

La raíz se localiza subiendo desde el directorio actual hasta encontrar `.git`.
En una máquina donde eso no sea posible (por ejemplo, una copia sin `.git`),
basta con definir la variable de entorno IDS_IOT_ROOT:

    export IDS_IOT_ROOT=/mnt/Datos/Julian_Alvarez-TFG/IDS-IOT
"""
from __future__ import annotations

import os
from pathlib import Path


def raiz_proyecto() -> Path:
    """Devuelve la raíz del repositorio: IDS_IOT_ROOT si está definida, si no la carpeta con `.git`."""
    desde_entorno = os.environ.get("IDS_IOT_ROOT")
    if desde_entorno:
        return Path(desde_entorno).resolve()

    actual = Path.cwd().resolve()
    for candidata in (actual, *actual.parents):
        if (candidata / ".git").exists():
            return candidata
    raise RuntimeError(
        "No se encontró la raíz del proyecto (no hay `.git` en ningún directorio padre). "
        "Definir la variable de entorno IDS_IOT_ROOT."
    )


RAIZ: Path = raiz_proyecto()

DATOS: Path = RAIZ / "data"
MODELOS: Path = RAIZ / "models"
FIGURAS: Path = RAIZ / "figuras"
ARTEFACTOS: Path = RAIZ / "artifacts"

# Dataset completo: los 169 CSV consolidados por E2_01
DATASET_COMPLETO: Path = DATOS / "cic_iot2023_completo.feather"

# Particiones que genera E2_02: holdout (10 % del dataset, distribución natural) y
# train / validacion / test del conjunto balanceado. Cada archivo tiene las 32
# features de E2_01 en float32 y la columna label; las rutas exactas y los conteos
# quedan en artifacts/E2_02/seleccion_features.json.
DIR_PARTICIONES: Path = DATOS / "particiones"
