"""
Transformación y normalización de las features de entrada, tal como las define E2_01 §7.5.

Cada feature pasa por

    z = (T(recorte(x, lo, hi)) − centro) / escala

| Transformación | T      | Recorte [lo, hi]   |
|----------------|--------|--------------------|
| A              | x      | [mín, máx]         |
| B              | x      | [mín, p99.9]       |
| C              | log1p  | [mín, máx]         |
| D              | log1p  | [p0.1, p99.9]      |

| Normalización | centro       | escala                                          |
|---------------|--------------|-------------------------------------------------|
| estándar      | media de t   | desviación de t                                 |
| robusta       | T(mediana x) | dispersión de referencia de t (ver abajo)       |

La dispersión de referencia es la de E2_01: el IQR de t; el IQR de los valores > 0 si la
feature tiene ≥ 50 % de ceros; T(1) − T(0) en una binaria; el rango p1–p99 si el IQR es 0.

Todos los parámetros se ajustan **solo sobre train** y se guardan como un dict JSON
(`a_dict` / `desde_dict`), para que cualquier notebook o el emisor del PC apliquen
exactamente la misma transformación sin volver a ajustarla (hallazgo D-09).

Como el recorte se aplica siempre, z queda acotado a [z(lo), z(hi)] para cualquier entrada:
el formato de punto fijo de la entrada se deduce de los parámetros (`formato_punto_fijo`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TRANSFORMACIONES: dict[str, str] = {
    "A": "Sin transformar",
    "B": "Recorte p99.9",
    "C": "log1p",
    "D": "log1p + recorte p0.1–p99.9",
}
NORMALIZACIONES: dict[str, str] = {
    "estándar": "z = (t − μ) / σ",
    "robusta": "z = (t − mediana) / IQR",
}
_CON_LOG = {"C", "D"}


def separar_opcion(opcion: str) -> tuple[str, str]:
    """'D_robusta' → ('D', 'robusta'), el formato de las claves de E2_01."""
    transformacion, normalizacion = opcion.split("_", 1)
    if transformacion not in TRANSFORMACIONES:
        raise ValueError(f"Transformación desconocida: {transformacion!r} (opciones: {list(TRANSFORMACIONES)})")
    if normalizacion not in NORMALIZACIONES:
        raise ValueError(f"Normalización desconocida: {normalizacion!r} (opciones: {list(NORMALIZACIONES)})")
    return transformacion, normalizacion


def _T(x: np.ndarray, transformacion: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(x) if transformacion in _CON_LOG else x


@dataclass
class Preprocesamiento:
    """Parámetros de z = (T(recorte(x)) − centro) / escala, uno por feature, en el orden de `features`."""

    transformacion: str
    normalizacion: str
    features: list[str]
    lo: np.ndarray
    hi: np.ndarray
    centro: np.ndarray
    escala: np.ndarray
    referencia: np.ndarray          # dispersión de referencia de t (fija la resolución en E2_01)
    binaria: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    @property
    def opcion(self) -> str:
        return f"{self.transformacion}_{self.normalizacion}"

    @classmethod
    def ajustar(cls, X: pd.DataFrame, features: list[str], opcion: str) -> "Preprocesamiento":
        """Ajusta los parámetros sobre `X` (que tiene que ser train) para las columnas `features`."""
        transformacion, normalizacion = separar_opcion(opcion)
        n = len(features)
        lo, hi, centro, escala, referencia = (np.empty(n) for _ in range(5))
        binaria = np.zeros(n, dtype=bool)
        for j, f in enumerate(features):
            x = X[f].to_numpy(dtype=np.float64)
            p0, p01, p50, p999, p100 = np.quantile(x, [0.0, 0.001, 0.5, 0.999, 1.0])
            lo[j], hi[j] = {"A": (p0, p100), "B": (p0, p999), "C": (p0, p100), "D": (p01, p999)}[transformacion]

            binaria[j] = bool(np.isin(np.unique(x), [0.0, 1.0]).all())
            if binaria[j]:
                ref = float(_T(1.0, transformacion) - _T(0.0, transformacion))
            else:
                base = x[x > 0] if (x == 0).mean() >= 0.5 else x
                q01, q25, q75, q99 = np.quantile(base, [0.01, 0.25, 0.75, 0.99])
                ref = float(_T(q75, transformacion) - _T(q25, transformacion))
                if not ref > 0:
                    ref = float(_T(q99, transformacion) - _T(q01, transformacion))
            referencia[j] = ref if ref > 0 else 1.0

            if normalizacion == "estándar":
                t = _T(np.clip(x, lo[j], hi[j]), transformacion)
                centro[j], desv = float(t.mean()), float(t.std())
                escala[j] = desv if desv > 0 else 1.0
            else:
                centro[j] = float(_T(p50, transformacion))     # el recorte no mueve la mediana
                escala[j] = referencia[j]
        return cls(transformacion, normalizacion, list(features), lo, hi, centro, escala, referencia, binaria)

    def transformar(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """z en float32, con las columnas en el orden de `features`."""
        x = X[self.features].to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if x.shape[1] != len(self.features):
            raise ValueError(f"Se esperaban {len(self.features)} columnas y llegaron {x.shape[1]}")
        t = _T(np.clip(x, self.lo, self.hi), self.transformacion)
        return ((t - self.centro) / self.escala).astype(np.float32)

    def rango_z(self) -> tuple[np.ndarray, np.ndarray]:
        """z mínimo y máximo de cada feature: el recorte garantiza que ninguna entrada sale de ahí."""
        z_lo = (_T(self.lo, self.transformacion) - self.centro) / self.escala
        z_hi = (_T(self.hi, self.transformacion) - self.centro) / self.escala
        return z_lo, z_hi

    def formato_punto_fijo(self, niveles_por_iqr: int = 100) -> pd.DataFrame:
        """
        Bits de `ap_fixed<W, I>` que necesita cada feature con el criterio de E2_01 §7.5:
        I cubre el mayor |z| posible (con signo); F da al menos `niveles_por_iqr` pasos dentro
        de la dispersión de referencia.
        """
        z_lo, z_hi = self.rango_z()
        z_abs = np.maximum(np.abs(z_lo), np.abs(z_hi))
        I = np.where(z_abs > 0, np.floor(np.log2(np.where(z_abs > 0, z_abs, 1.0))) + 2, 1).astype(int)
        paso_max = self.referencia / (niveles_por_iqr * self.escala)
        F = np.maximum(0, np.ceil(-np.log2(paso_max))).astype(int)
        return pd.DataFrame({"z_min": z_lo, "z_max": z_hi, "z_max_abs": z_abs, "I": I, "F": F, "W": I + F},
                            index=pd.Index(self.features, name="feature"))

    def a_dict(self) -> dict:
        """Parámetros como dict serializable en JSON."""
        return {
            "opcion": self.opcion,
            "transformacion": self.transformacion,
            "descripcion_transformacion": TRANSFORMACIONES[self.transformacion],
            "normalizacion": self.normalizacion,
            "formula": "z = (T(clip(x, lo, hi)) − centro) / escala, con T = "
                       + ("log1p" if self.transformacion in _CON_LOG else "identidad"),
            "features": self.features,
            "parametros": {
                f: {"lo": float(self.lo[j]), "hi": float(self.hi[j]), "centro": float(self.centro[j]),
                    "escala": float(self.escala[j]), "referencia": float(self.referencia[j]),
                    "binaria": bool(self.binaria[j])}
                for j, f in enumerate(self.features)
            },
        }

    @classmethod
    def desde_dict(cls, d: dict) -> "Preprocesamiento":
        """Reconstruye el preprocesamiento guardado con `a_dict`, sin reajustar nada."""
        features = list(d["features"])
        p = d["parametros"]
        col = lambda clave, tipo=float: np.array([p[f][clave] for f in features], dtype=tipo)
        return cls(d["transformacion"], d["normalizacion"], features, col("lo"), col("hi"), col("centro"),
                   col("escala"), col("referencia"), col("binaria", bool))
