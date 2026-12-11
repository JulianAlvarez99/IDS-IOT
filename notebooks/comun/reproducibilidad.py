"""
Fijación de semillas para que cada notebook reproduzca los mismos resultados.

Uso al inicio de cada notebook:

    from comun.reproducibilidad import fijar_semillas
    fijar_semillas()                    # análisis / muestreo
    fijar_semillas(tensorflow=True)     # notebooks que entrenan con Keras

En código nuevo conviene además pasar la semilla de forma explícita
(`random_state=SEED`, `np.random.default_rng(SEED)`) en lugar de depender
solo del estado global: así el resultado no cambia si se reordenan celdas.
"""
from __future__ import annotations

import os
import random

import numpy as np

from comun.config import SEED


def fijar_semillas(seed: int = SEED, tensorflow: bool = False) -> None:
    """
    Fija las semillas de `random`, NumPy y, opcionalmente, TensorFlow.

    Args:
        seed:       Semilla a usar (por defecto la del proyecto).
        tensorflow: Si es True, también fija la semilla de TensorFlow y activa
                    las operaciones deterministas. Se deja opcional para que los
                    notebooks que no entrenan no paguen el coste de importar TF.

    Nota:
        PYTHONHASHSEED solo afecta a los procesos que se lancen después
        (por ejemplo, workers de multiprocessing). El intérprete del kernel ya
        arrancó con su propia semilla de hash; eso solo cambia el orden de
        iteración de conjuntos de cadenas, no los cálculos de NumPy o pandas.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if tensorflow:
        import tensorflow as tf

        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        tf.random.set_seed(seed)
        # Disponible desde TF 2.8; en versiones anteriores basta TF_DETERMINISTIC_OPS
        if hasattr(tf.config.experimental, "enable_op_determinism"):
            tf.config.experimental.enable_op_determinism()

    print(f"✓ Semillas fijadas (seed={seed}{', TensorFlow incluido' if tensorflow else ''}).")
