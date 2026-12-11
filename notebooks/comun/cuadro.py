"""
El cuadro de resultados de la memoria: una fila por preprocesamiento y, en las columnas, el % de
error de cada modelo (coma flotante, punto fijo, FPGA) y los recursos y el tiempo de cada
implementación.

Cada notebook escribe las celdas que mide con `registrar_medicion` (% de error) o `registrar`
(recursos y tiempo) y nunca toca las demás. El cuadro vive en `artifacts/cuadro_resultados.json`, y
`tabla()` lo devuelve con los mismos encabezados que en la memoria. Todas las celdas de % de error se
miden con el protocolo de `comun/evaluacion.py`: media ± desviación estándar sobre las mismas
repeticiones. Por eso, dos celdas de la misma partición son comparables entre sí, sea cual sea el
modelo o la etapa.

«Testeo en train» es la partición test del conjunto balanceado de E2_02 (el conjunto con el que se
entrena), que el entrenamiento nunca usa; «Testeo con holdout» es el holdout de E2_02, con la
distribución natural del tráfico. Las dos columnas no se comparan entre sí: el mismo modelo da un %
de error muy distinto en cada una porque la mezcla de tráfico es otra (50 % de benigno en test,
2,35 % en el holdout, donde casi todo el ataque es DDoS, DoS o Mirai).

**FPR y detección por familia.** Junto a cada celda de % de error se guardan, del mismo modelo y la
misma partición, la FPR (tasa de falsas alarmas: fracción del benigno marcada como ataque) y la
detección de cada familia de ataque, medidas con los 10 bloques del protocolo (si la celda se
registró sin bloques, esas dos quedan sin medir). A diferencia del % de
error, no dependen de cuánto pesa cada familia en la partición: muestran lo que el % de error del
holdout, dominado por DDoS, DoS y Mirai, esconde. `tabla_fpr()`, `tabla_deteccion()` y
`tabla_familias()` las devuelven con las mismas filas que el cuadro.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import pandas as pd

from comun.config import FAMILIAS
from comun.metricas import FAMILIA_BENIGNA
from comun.rutas import ARTEFACTOS

RUTA_CUADRO: Path = ARTEFACTOS / "cuadro_resultados.json"

FILAS: dict[str, str] = {
    "A_estándar": "Sin transformar + Normalización estándar",
    "A_robusta": "Sin transformar + Normalización robusta",
    "D_estándar": "Escala logarítmica, recortando el 0,1 % de cada extremo + Normalización estándar",
    "D_robusta": "Escala logarítmica, recortando el 0,1 % de cada extremo + Normalización robusta",
}

COLUMNAS: dict[str, tuple[str, str]] = {
    "test_flotante": ("Testeo en train", "% de error de modelo en punto flotante"),
    "test_punto_fijo": ("Testeo en train", "% de error de modelo en punto fijo"),
    "holdout_flotante": ("Testeo con holdout", "% de error de modelo en punto flotante"),
    "holdout_punto_fijo": ("Testeo con holdout", "% de error de modelo en punto fijo"),
    "holdout_fpga": ("Testeo con holdout", "% de error de modelo embebido en FPGA"),
    "recursos_vitis": ("Recursos", "Teórico Vitis"),
    "recursos_vivado": ("Recursos", "Teórico Vivado"),
    "recursos_fpga": ("Recursos", "Real FPGA"),
    "tiempo_vitis": ("Tiempo", "Teórico Vitis"),
    "tiempo_vivado": ("Tiempo", "Teórico Vivado"),
    "tiempo_fpga": ("Tiempo", "Real FPGA"),
}

# Las columnas de % de error, con su partición y su modelo, para las tablas de FPR y de detección
COLUMNAS_ERROR: dict[str, tuple[str, str]] = {
    "test_flotante": ("Testeo en train", "Modelo en punto flotante"),
    "test_punto_fijo": ("Testeo en train", "Modelo en punto fijo"),
    "holdout_flotante": ("Testeo con holdout", "Modelo en punto flotante"),
    "holdout_punto_fijo": ("Testeo con holdout", "Modelo en punto fijo"),
    "holdout_fpga": ("Testeo con holdout", "Modelo embebido en FPGA"),
}

FAMILIAS_ATAQUE: list[str] = [f for i, f in enumerate(FAMILIAS) if i != FAMILIA_BENIGNA]


def leer(ruta: Path = RUTA_CUADRO) -> dict:
    """El cuadro guardado (o uno vacío), con la descripción, las filas y las columnas de este módulo."""
    celdas = {}
    if Path(ruta).exists():
        celdas = json.loads(Path(ruta).read_text(encoding="utf-8")).get("celdas", {})
    return {"descripcion": __doc__.strip(), "filas": FILAS, "columnas": {k: list(v) for k, v in COLUMNAS.items()},
            "familias_de_ataque": FAMILIAS_ATAQUE, "celdas": celdas}


def _guardar(opcion: str, columna: str, celda: dict, ruta: Path) -> None:
    if opcion not in FILAS:
        raise ValueError(f"Preprocesamiento desconocido {opcion!r}; filas: {list(FILAS)}")
    if columna not in COLUMNAS:
        raise ValueError(f"Columna desconocida {columna!r}; columnas: {list(COLUMNAS)}")
    cuadro = leer(ruta)
    cuadro["celdas"].setdefault(opcion, {})[columna] = celda
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(json.dumps(cuadro, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _numero(v) -> Optional[float]:
    """Float, o None si falta (NaN: un grupo sin filas en la repetición)."""
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def registrar(opcion: str, columna: str, *, fuente: str, media: Optional[float] = None, desv: Optional[float] = None,
              repeticiones: Optional[int] = None, texto: Optional[str] = None, unidad: str = "%",
              detalle: Optional[dict] = None, ruta: Path = RUTA_CUADRO) -> None:
    """
    Escribe una celda: `media` ± `desv` sobre `repeticiones`, o un `texto` libre (p. ej. recursos).
    `fuente` es el notebook que la mide; `detalle`, cualquier dato que ayude a rastrearla.
    Las celdas de % de error se escriben con `registrar_medicion`.
    """
    if media is None and texto is None:
        raise ValueError("Hace falta `media` o `texto`")
    _guardar(opcion, columna, {
        "media": _numero(media), "desv": _numero(desv), "repeticiones": repeticiones, "unidad": unidad,
        "texto": texto, "fuente": fuente, "fecha": pd.Timestamp.now().isoformat(timespec="seconds"),
        "detalle": detalle or {},
    }, ruta)


def _media_desv(valores: pd.Series) -> dict:
    """Media y desviación estándar muestral (ddof = 1) entre repeticiones."""
    return {"media": _numero(valores.mean()), "desv": _numero(valores.std(ddof=1))}


def registrar_medicion(opcion: str, columna: str, *, fuente: str, muestras: dict, bloques: Optional[dict],
                       detalle: Optional[dict] = None, ruta: Path = RUTA_CUADRO) -> None:
    """
    Escribe una celda de % de error a partir de dos salidas de `comun.evaluacion.medir` sobre la misma
    partición y el mismo modelo: `muestras` (las 10 muestras de 20.000 filas) da el % de error, y
    `bloques` (los 10 bloques de la partición) da la FPR y la detección de cada familia de ataque.

    Con `bloques=None` la celda guarda solo el % de error, y la FPR y la detección por familia de ese
    modelo quedan en «—» en `tabla_fpr()`, `tabla_deteccion()` y `tabla_familias()`.
    """
    if columna not in COLUMNAS_ERROR:
        raise ValueError(f"{columna!r} no es una columna de % de error: {list(COLUMNAS_ERROR)}")
    error = muestras["global"]["error_pct"]
    celda = {**_media_desv(error), "repeticiones": len(error), "unidad": "%", "texto": None, "fuente": fuente,
             "fecha": pd.Timestamp.now().isoformat(timespec="seconds"), "bloques": None}
    if bloques is not None:
        glob, familias = bloques["global"], bloques["familias"]
        celda.update({
            "bloques": len(glob),
            "fpr_pct": _media_desv(glob["fpr_pct"]),
            "deteccion_media_familias_pct": _media_desv(glob["deteccion_media_familias_pct"]),
            "deteccion_por_familia_pct": {f: _media_desv(familias[f]) for f in FAMILIAS_ATAQUE},
        })
    celda["detalle"] = detalle or {}
    _guardar(opcion, columna, celda, ruta)


def _celda(c: Optional[dict], decimales: int) -> str:
    if not c:
        return "—"
    if c.get("texto"):
        return c["texto"]
    if c.get("media") is None:
        return "—"
    if c.get("desv") is None:
        return f"{c['media']:.{decimales}f}"
    return f"{c['media']:.{decimales}f} ± {c['desv']:.{decimales}f}"


def _indice() -> pd.Index:
    return pd.Index(list(FILAS.values()), name="Preprocesamiento de datos")


def tabla(ruta: Path = RUTA_CUADRO, decimales: int = 3) -> pd.DataFrame:
    """El cuadro con los encabezados de la memoria; las celdas sin medir quedan en «—»."""
    celdas = leer(ruta)["celdas"]
    datos = {COLUMNAS[col]: [_celda(celdas.get(op, {}).get(col), decimales) for op in FILAS] for col in COLUMNAS}
    df = pd.DataFrame(datos, index=_indice())
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def _tabla_por_modelo(clave: str, ruta: Path, decimales: int) -> pd.DataFrame:
    celdas = leer(ruta)["celdas"]
    datos = {COLUMNAS_ERROR[col]: [_celda((celdas.get(op, {}).get(col) or {}).get(clave), decimales) for op in FILAS]
             for col in COLUMNAS_ERROR}
    df = pd.DataFrame(datos, index=_indice())
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def tabla_fpr(ruta: Path = RUTA_CUADRO, decimales: int = 3) -> pd.DataFrame:
    """FPR (%) de cada modelo del cuadro, media ± desviación en los bloques; las celdas sin medir quedan en «—»."""
    return _tabla_por_modelo("fpr_pct", ruta, decimales)


def tabla_deteccion(ruta: Path = RUTA_CUADRO, decimales: int = 2) -> pd.DataFrame:
    """Detección media por familia de ataque (%) de cada modelo del cuadro, media ± desviación en los bloques."""
    return _tabla_por_modelo("deteccion_media_familias_pct", ruta, decimales)


def tabla_familias(columna: str, ruta: Path = RUTA_CUADRO, decimales: int = 2) -> pd.DataFrame:
    """
    Detección (%) de cada familia de ataque, y su media, del modelo de una columna de % de error del
    cuadro (p. ej. "holdout_flotante"): media ± desviación en los bloques, una fila por preprocesamiento.
    """
    if columna not in COLUMNAS_ERROR:
        raise ValueError(f"{columna!r} no es una columna de % de error: {list(COLUMNAS_ERROR)}")
    celdas = leer(ruta)["celdas"]
    filas = []
    for op in FILAS:
        c = celdas.get(op, {}).get(columna) or {}
        familias = c.get("deteccion_por_familia_pct", {})
        filas.append([_celda(familias.get(f), decimales) for f in FAMILIAS_ATAQUE]
                     + [_celda(c.get("deteccion_media_familias_pct"), decimales)])
    return pd.DataFrame(filas, index=_indice(), columns=FAMILIAS_ATAQUE + ["media"])
