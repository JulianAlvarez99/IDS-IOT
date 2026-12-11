"""
Métricas de la clasificación binaria benigno / ataque, con el desglose por familia.

La clase positiva es el ataque. El acierto por familia es la especificidad (1 − FPR) en
Benign y la tasa de detección en cada familia de ataque. `recall_macro_familias` es la
media de las tasas de detección de las familias de ataque: pesa igual a todas, mientras
que el recall global lo dominan las familias con más filas (hallazgo D-15).

El acierto por clase es el mismo cálculo con las 34 clases (`CLASES`, en el orden de
`comun/config.py`: el benigno primero y después las clases de cada familia).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from comun.config import CLASE_BENIGNA, FAMILIA_DE_CLASE, FAMILIAS

FAMILIA_BENIGNA: int = FAMILIAS.index(FAMILIA_DE_CLASE[CLASE_BENIGNA])
CLASES: list[str] = list(FAMILIA_DE_CLASE)
CLASE_BENIGNA_COD: int = CLASES.index(CLASE_BENIGNA)


def _clases_conocidas(etiquetas: pd.Series) -> pd.Series:
    clases = pd.Series(np.asarray(etiquetas, dtype=object))
    desconocidas = set(clases.unique()) - set(FAMILIA_DE_CLASE)
    if desconocidas:
        raise ValueError(f"Clases sin familia asignada en comun/config.py: {desconocidas}")
    return clases


def codigos_familia(etiquetas: pd.Series) -> np.ndarray:
    """Índice en FAMILIAS de la familia de cada fila, a partir de la etiqueta multiclase."""
    return pd.Index(FAMILIAS).get_indexer(_clases_conocidas(etiquetas).map(FAMILIA_DE_CLASE)).astype(np.int8)


def codigos_clase(etiquetas: pd.Series) -> np.ndarray:
    """Índice en CLASES de la clase de cada fila."""
    return pd.Index(CLASES).get_indexer(_clases_conocidas(etiquetas)).astype(np.int8)


def _acierto(pred: np.ndarray, grupo: np.ndarray, nombres: list[str], benigno: int) -> pd.Series:
    """% de filas bien clasificadas en cada grupo: especificidad en el benigno, detección en los ataques."""
    pred = np.asarray(pred, dtype=bool)
    correcto = (pred == (grupo != benigno)).astype(np.float64)
    filas = np.bincount(grupo, minlength=len(nombres))
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(100 * np.bincount(grupo, weights=correcto, minlength=len(nombres)) / filas, index=nombres)


def acierto_por_familia(pred: np.ndarray, familia: np.ndarray) -> pd.Series:
    """% de filas bien clasificadas en cada familia (especificidad en Benign, detección en los ataques)."""
    return _acierto(pred, familia, FAMILIAS, FAMILIA_BENIGNA)


def acierto_por_clase(pred: np.ndarray, clase: np.ndarray) -> pd.Series:
    """% de filas bien clasificadas en cada clase (especificidad en BenignTraffic, detección en los ataques)."""
    return _acierto(pred, clase, CLASES, CLASE_BENIGNA_COD)


def logloss(y_true: np.ndarray, prob: np.ndarray, eps: float = 1e-7) -> float:
    """Entropía cruzada binaria media, con el mismo recorte de probabilidades que Keras."""
    p = np.clip(np.asarray(prob, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def metricas_binarias(y_true: np.ndarray, prob: np.ndarray, familia: np.ndarray, umbral: float = 0.5) -> dict:
    """Métricas con umbral fijo; el ataque es la clase positiva."""
    pred = prob >= umbral
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    deteccion = acierto_por_familia(pred, familia).drop(FAMILIAS[FAMILIA_BENIGNA])
    return {
        "logloss": logloss(y_true, prob),
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "recall_macro_familias": float(deteccion.mean()) / 100,
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "fp": int(fp),
        "fn": int(fn),
    }
