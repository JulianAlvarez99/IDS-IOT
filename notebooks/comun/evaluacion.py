"""
Protocolo único para medir el % de error de un modelo, el mismo en todas las etapas.

Cada medición se repite `N_REPETICIONES` = 10 veces, cada vez sobre una muestra aleatoria de
`FILAS_POR_REPETICION` = 20.000 filas de la partición. Se informa la media y la desviación estándar
entre las repeticiones.

- **Las 10 muestras no comparten filas.** Cada fila de la partición está, como mucho, en una de
  ellas: las 10 repeticiones usan 200.000 filas distintas.
- **La composición de la partición se conserva.** Cada muestra toma de cada clase una cuota
  proporcional a su tamaño en la partición (redondeada por el método del mayor resto, para que la
  suma dé exactamente 20.000). Así, cada muestra tiene la misma proporción de benigno que la
  partición: 50 % en test, 2,35 % en el holdout. Una clase tan chica que su cuota redondea a 0 no
  entra en las muestras.
- **Las mismas filas para todos los modelos.** Las muestras dependen solo de la semilla y de la
  partición: dos notebooks que llamen a `muestras()` sobre la misma partición, leída completa y en el
  orden del archivo, evalúan exactamente las mismas filas. Las diferencias entre modelos vienen
  entonces del modelo, no de los datos. `huella_muestras()` permite comprobarlo.

El % de error es la fracción de filas mal clasificadas (falsas alarmas + ataques no detectados)
sobre las filas de la repetición. Solo necesita el veredicto del modelo, así que se mide igual en
coma flotante, en punto fijo o con la salida de la FPGA.

**Bloques para el detalle.** En una muestra de 20.000 filas del holdout hay 470 filas benignas y una
o dos de las clases más chicas: alcanzan para el % de error, pero no para la FPR ni para el acierto
por clase. Para esas métricas, `bloques()` reparte **toda** la partición en `N_REPETICIONES` bloques
disjuntos: cada clase se divide al azar en 10 partes casi iguales, y cada bloque recibe una. Los
bloques cubren todas las filas y tienen la composición de la partición; la media de una métrica
sobre los bloques coincide con su valor sobre la partición completa, y la desviación entre bloques
indica cuánto varía. Como las muestras, los bloques dependen solo de la semilla y de la partición, y
son los mismos para todos los modelos (`huella_muestras()` sirve para los dos).
"""
from __future__ import annotations

import hashlib
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from comun.config import FAMILIAS, SEED
from comun.metricas import CLASES, FAMILIA_BENIGNA, acierto_por_clase, acierto_por_familia

N_REPETICIONES: int = 10
FILAS_POR_REPETICION: int = 20_000
SEMILLA: int = SEED


def cuotas_por_clase(clase: np.ndarray, filas: int = FILAS_POR_REPETICION) -> pd.Series:
    """Filas de cada clase en una muestra de `filas`, proporcionales a la partición (mayor resto)."""
    valores, conteos = np.unique(np.asarray(clase), return_counts=True)
    exacto = filas * conteos / conteos.sum()
    cuota = np.floor(exacto).astype(np.int64)
    orden = np.argsort(-(exacto - cuota), kind="stable")
    cuota[orden[: filas - int(cuota.sum())]] += 1
    return pd.Series(cuota, index=valores)


def muestras(clase: np.ndarray, n_repeticiones: int = N_REPETICIONES, filas: int = FILAS_POR_REPETICION,
             semilla: int = SEMILLA) -> list[np.ndarray]:
    """
    Índices (ordenados) de las filas de cada repetición: `n_repeticiones` muestras disjuntas de `filas`
    filas cada una, estratificadas por clase.

    `clase` es el código de clase de cada fila de la partición completa, en el orden del archivo
    (`comun.metricas.codigos_clase`).
    """
    clase = np.asarray(clase)
    cuota = cuotas_por_clase(clase, filas)
    disponibles = pd.Series(np.bincount(clase.astype(np.int64))[cuota.index], index=cuota.index)
    faltan = cuota[n_repeticiones * cuota > disponibles]
    if len(faltan):
        raise ValueError(f"La partición no alcanza para {n_repeticiones} muestras disjuntas de {filas:,} filas: "
                         f"faltan filas de {[CLASES[int(c)] for c in faltan.index]}")
    rng = np.random.default_rng(semilla)
    partes: list[list[np.ndarray]] = [[] for _ in range(n_repeticiones)]
    for valor, q in cuota.items():
        elegidas = rng.permutation(np.flatnonzero(clase == valor))[: n_repeticiones * q]
        for r in range(n_repeticiones):
            partes[r].append(elegidas[r * q:(r + 1) * q])
    repeticiones = [np.sort(np.concatenate(p)) for p in partes]
    todas = np.concatenate(repeticiones)
    assert len(np.unique(todas)) == len(todas) == n_repeticiones * filas, "Las muestras no son disjuntas"
    return repeticiones


def bloques(clase: np.ndarray, n_bloques: int = N_REPETICIONES, semilla: int = SEMILLA) -> list[np.ndarray]:
    """
    Índices (ordenados) de `n_bloques` bloques disjuntos que cubren toda la partición: cada clase se
    reparte al azar en `n_bloques` partes que difieren a lo sumo en una fila.

    `clase` es el código de clase de cada fila de la partición completa, en el orden del archivo.
    Las partes más grandes de cada clase rotan entre bloques, para que ningún bloque acumule todas.
    """
    clase = np.asarray(clase)
    rng = np.random.default_rng(semilla)
    partes: list[list[np.ndarray]] = [[] for _ in range(n_bloques)]
    for desplazamiento, valor in enumerate(np.unique(clase)):
        for r, parte in enumerate(np.array_split(rng.permutation(np.flatnonzero(clase == valor)), n_bloques)):
            partes[(r + desplazamiento) % n_bloques].append(parte)
    resultado = [np.sort(np.concatenate(p)) for p in partes]
    todas = np.concatenate(resultado)
    assert len(todas) == len(clase) and len(np.unique(todas)) == len(clase), "Los bloques no cubren la partición"
    return resultado


def huella_muestras(repeticiones: list[np.ndarray]) -> str:
    """16 caracteres del sha256 de los índices de todas las repeticiones."""
    h = hashlib.sha256()
    for indices in repeticiones:
        h.update(np.asarray(indices, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def medir(y: np.ndarray, pred: np.ndarray, familia: np.ndarray, clase: np.ndarray, repeticiones: list[np.ndarray],
          prob: Optional[np.ndarray] = None) -> dict[str, pd.DataFrame]:
    """
    Mide el veredicto `pred` (True = ataque) en cada repetición.

    `repeticiones` son las muestras de `muestras()` o los bloques de `bloques()`. Devuelve cuatro
    tablas con una fila por repetición:
    - `global`: % de error, FPR (%), FNR (%), detección media por familia de ataque (%) y, si se da
      `prob`, la ROC-AUC;
    - `familias`: acierto (%) en cada familia (especificidad en Benign, detección en los ataques);
    - `clases`: acierto (%) en cada clase;
    - `errores_clases`: filas mal clasificadas de cada clase (falsas alarmas en el benigno, ataques no
      detectados en las demás).
    """
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred, dtype=bool)
    filas_global, filas_familia, filas_clase, filas_errores = [], [], [], []
    for indices in repeticiones:
        yy, pp = y[indices], pred[indices]
        benigno, ataque = int((~yy).sum()), int(yy.sum())
        acierto_familia = acierto_por_familia(pp, familia[indices])
        fila = {
            "error_pct": 100 * float((pp != yy).mean()),
            "fpr_pct": 100 * float((pp & ~yy).sum()) / benigno if benigno else np.nan,
            "fnr_pct": 100 * float((~pp & yy).sum()) / ataque if ataque else np.nan,
            "deteccion_media_familias_pct": float(acierto_familia.drop(FAMILIAS[FAMILIA_BENIGNA]).mean()),
            "filas": len(indices),
        }
        if prob is not None:
            fila["roc_auc"] = float(roc_auc_score(yy, prob[indices]))
        filas_global.append(fila)
        filas_familia.append(acierto_familia)
        filas_clase.append(acierto_por_clase(pp, clase[indices]))
        filas_errores.append(np.bincount(clase[indices], weights=(pp != yy).astype(np.float64),
                                         minlength=len(CLASES)).astype(np.int64))
    indice = pd.RangeIndex(1, len(repeticiones) + 1, name="repetición")
    return {"global": pd.DataFrame(filas_global, index=indice),
            "familias": pd.DataFrame(filas_familia, index=indice),
            "clases": pd.DataFrame(filas_clase, index=indice),
            "errores_clases": pd.DataFrame(filas_errores, index=indice, columns=CLASES)}


def resumir(tabla: pd.DataFrame) -> pd.DataFrame:
    """Media y desviación estándar muestral (ddof = 1) de cada columna entre repeticiones."""
    return pd.DataFrame({"media": tabla.mean(), "desv": tabla.std(ddof=1)})


def descripcion(filas: int = FILAS_POR_REPETICION) -> dict:
    """El protocolo, para guardarlo junto a cada medición."""
    return {"muestras": {"repeticiones": N_REPETICIONES, "filas_por_repeticion": filas, "disjuntas": True,
                         "estratificacion": "cuota proporcional por clase (34 clases), mayor resto",
                         "funcion": "comun.evaluacion.muestras", "uso": "% de error del cuadro de resultados"},
            "bloques": {"bloques": N_REPETICIONES, "disjuntos": True, "cubren_la_particion": True,
                        "estratificacion": "cada clase repartida al azar en partes casi iguales",
                        "funcion": "comun.evaluacion.bloques", "uso": "FPR y acierto por familia y por clase"},
            "semilla": SEMILLA, "error": "filas mal clasificadas / filas de la repetición, en %"}
