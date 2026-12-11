"""
Lectura de los informes de Vivado 2022.2 de los overlays de la Etapa 5 (uno por modelo).

Cada overlay es un proyecto `vivado/ids_overlay/vivado_<modelo>/`: el block design con el PS, el AXI
DMA, los interconectores y el IP `ids_axi` de ese modelo. De su implementación se leen:

- `utilizacion_jerarquica_<modelo>.rpt` (en `vivado/ids_overlay/`): `report_utilization
  -hierarchical -hierarchical_depth 2` sobre el diseño implementado. Da los recursos de cada bloque,
  entre ellos el IP solo (`ids_axi_0`) y el overlay entero (`ids_overlay_wrapper`).
- `impl_1/ids_overlay_wrapper_utilization_placed.rpt`: los recursos disponibles del xc7z020.
- `impl_1/ids_overlay_wrapper_timing_summary_postroute_physopted.rpt` (o `_routed.rpt` si la
  estrategia no tiene optimización física tras el ruteo): el reloj y los márgenes WNS y WHS.
- `impl_1/ids_overlay_wrapper.bit`: el bitstream, para comprobar con su sha256 que es el mismo que
  `embebido/ids_overlay/ids_<modelo>.bit`, el que se carga en la placa.

Los recursos se cuentan como en la síntesis C de Vitis HLS: LUT, FF, DSP y BRAM_18K (un RAMB36 son
dos BRAM_18K).
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

from comun.rutas import RAIZ

DIR_OVERLAYS: Path = RAIZ / "vivado" / "ids_overlay"
DIR_EMBEBIDO: Path = RAIZ / "embebido" / "ids_overlay"
RECURSOS: list[str] = ["LUT", "FF", "DSP", "BRAM_18K"]
INSTANCIA_IP: str = "ids_axi_0"
INSTANCIA_OVERLAY: str = "ids_overlay_wrapper"
RELOJ_PL: str = "clk_fpga_0"


def modelo_ascii(opcion: str) -> str:
    """'A_estándar' -> 'A_estandar' (las claves de los JSON llevan tilde; las carpetas, no)."""
    return unicodedata.normalize("NFKD", opcion).encode("ascii", "ignore").decode("ascii")


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def rutas(modelo: str) -> dict[str, Path]:
    """Los archivos de la implementación de un overlay y los dos que van a la placa."""
    proyecto = DIR_OVERLAYS / f"vivado_{modelo}"
    impl = proyecto / f"vivado_{modelo}.runs" / "impl_1"
    temporizacion = impl / "ids_overlay_wrapper_timing_summary_postroute_physopted.rpt"
    if not temporizacion.exists():
        temporizacion = impl / "ids_overlay_wrapper_timing_summary_routed.rpt"
    return {
        "proyecto": proyecto,
        "bit": impl / "ids_overlay_wrapper.bit",
        "hwh": proyecto / f"vivado_{modelo}.gen" / "sources_1" / "bd" / "ids_overlay" / "hw_handoff" / "ids_overlay.hwh",
        "jerarquica": DIR_OVERLAYS / f"utilizacion_jerarquica_{modelo}.rpt",
        "utilizacion": impl / "ids_overlay_wrapper_utilization_placed.rpt",
        "temporizacion": temporizacion,
        "bit_placa": DIR_EMBEBIDO / f"ids_{modelo}.bit",
        "hwh_placa": DIR_EMBEBIDO / f"ids_{modelo}.hwh",
    }


def _filas_tabla(texto: str) -> list[list[str]]:
    return [[c.strip() for c in linea.strip().strip("|").split("|")]
            for linea in texto.splitlines() if linea.startswith("|") and linea.count("|") > 3]


def estado_diseno(ruta: Path) -> str:
    m = re.search(r"\|\s*Design State\s*:\s*(.+?)\s*$", ruta.read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else "?"


def utilizacion_jerarquica(ruta: Path) -> dict[str, dict[str, int]]:
    """Recursos de cada instancia del informe jerárquico: LUT, FF, DSP y BRAM_18K, más el detalle."""
    filas = _filas_tabla(ruta.read_text(encoding="utf-8"))
    cabecera = next(f for f in filas if f and f[0] == "Instance")
    instancias = {}
    for fila in filas:
        if fila is cabecera or len(fila) != len(cabecera) or fila[0].startswith("("):
            continue
        valores = dict(zip(cabecera, fila))
        try:
            n = {k: int(v) for k, v in valores.items() if k not in ("Instance", "Module")}
        except ValueError:
            continue
        instancias[valores["Instance"]] = {
            "LUT": n["Total LUTs"], "FF": n["FFs"], "DSP": n["DSP Blocks"],
            "BRAM_18K": 2 * n["RAMB36"] + n["RAMB18"],
            "LUT_logica": n["Logic LUTs"], "LUTRAM": n["LUTRAMs"], "SRL": n["SRLs"],
            "RAMB36": n["RAMB36"], "RAMB18": n["RAMB18"], "modulo": valores["Module"]}
    if INSTANCIA_OVERLAY not in instancias:
        raise ValueError(f"{ruta}: no hay una fila {INSTANCIA_OVERLAY} en el informe jerárquico")
    return instancias


def disponibles(ruta: Path) -> dict[str, int]:
    """Recursos del dispositivo, de la columna Available del informe de utilización."""
    disponible = {}
    for fila in _filas_tabla(ruta.read_text(encoding="utf-8")):
        if len(fila) != 6:
            continue
        nombre = {"Slice LUTs": "LUT", "Slice Registers": "FF", "DSPs": "DSP", "Block RAM Tile": "BRAM_18K"}.get(fila[0])
        if nombre and nombre not in disponible:
            disponible[nombre] = int(fila[4]) * (2 if nombre == "BRAM_18K" else 1)
    faltan = set(RECURSOS) - set(disponible)
    if faltan:
        raise ValueError(f"{ruta}: no se encontró la capacidad de {sorted(faltan)}")
    return disponible


def temporizacion(ruta: Path) -> dict:
    """Período del reloj del PL y márgenes de la implementación (ns)."""
    texto = ruta.read_text(encoding="utf-8")
    m = re.search(r"WNS\(ns\).*\n\s*-+.*\n\s*([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)\s+([-\d.]+)\s+([-\d.]+)\s+(\d+)\s+(\d+)", texto)
    if m is None:
        raise ValueError(f"{ruta}: no se encontró el Design Timing Summary")
    reloj = re.search(rf"^{RELOJ_PL}\s+\{{[^}}]*\}}\s+([\d.]+)\s+([\d.]+)", texto, re.MULTILINE)
    if reloj is None:
        raise ValueError(f"{ruta}: no se encontró el reloj {RELOJ_PL} en el Clock Summary")
    wns, tns, whs, ths = float(m.group(1)), float(m.group(2)), float(m.group(5)), float(m.group(6))
    periodo = float(reloj.group(1))
    return {"reloj": RELOJ_PL, "periodo_ns": periodo, "frecuencia_mhz": float(reloj.group(2)),
            "wns_ns": wns, "tns_ns": tns, "whs_ns": whs, "ths_ns": ths,
            "cumple": "All user specified timing constraints are met." in texto and wns >= 0 and whs >= 0,
            "frecuencia_maxima_mhz": 1000.0 / (periodo - wns),
            "estado": estado_diseno(ruta) if "Design State" in texto else "implementado"}


def fraccion(recursos: dict[str, int], disponible: dict[str, int]) -> dict[str, float]:
    return {r: recursos[r] / disponible[r] for r in RECURSOS}


def texto_recursos(recursos: dict[str, int], disponible: dict[str, int]) -> str:
    """'LUT 9840 (18.5 %), FF 10666 (10.0 %), DSP 160 (72.7 %), BRAM_18K 48 (17.1 %)'."""
    f = fraccion(recursos, disponible)
    return ", ".join(f"{r} {recursos[r]} ({100 * f[r]:.1f} %)" for r in RECURSOS)


def overlay(modelo: str) -> dict:
    """
    Todo lo que se lee de la implementación de un overlay: recursos del IP y del overlay entero,
    temporización, y si el bitstream implementado es el que va a la placa.
    """
    r = rutas(modelo)
    faltan = [k for k in ("bit", "jerarquica", "utilizacion", "temporizacion", "bit_placa", "hwh_placa") if not r[k].exists()]
    if faltan:
        raise FileNotFoundError(f"{modelo}: faltan " + ", ".join(str(r[k].relative_to(RAIZ)) for k in faltan))
    instancias = utilizacion_jerarquica(r["jerarquica"])
    disponible = disponibles(r["utilizacion"])
    sha_bit, sha_placa = sha256(r["bit"]), sha256(r["bit_placa"])
    sha_hwh_placa = sha256(r["hwh_placa"])
    return {
        "modelo": modelo,
        "ip": instancias[INSTANCIA_IP],
        "overlay": instancias[INSTANCIA_OVERLAY],
        "instancias": instancias,
        "disponibles": disponible,
        "temporizacion": temporizacion(r["temporizacion"]),
        "estado_informe_jerarquico": estado_diseno(r["jerarquica"]),
        "sha256_bit": sha_bit,
        "sha256_bit_placa": sha_placa,
        "sha256_hwh_placa": sha_hwh_placa,
        "bit_placa_igual_al_implementado": sha_bit == sha_placa,
        "hwh_placa_igual_al_generado": r["hwh"].exists() and sha256(r["hwh"]) == sha_hwh_placa,
        "informe_jerarquico_posterior_al_bit": r["jerarquica"].stat().st_mtime >= r["bit"].stat().st_mtime,
        "archivos": {k: v.relative_to(RAIZ).as_posix() for k, v in r.items()},
    }
