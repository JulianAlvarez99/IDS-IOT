"""
Celdas «Recursos · Teórico Vivado» y «Tiempo · Teórico Vivado» del cuadro de resultados, a partir de la
implementación en Vivado 2022.2 del overlay de cada modelo.

Uso, desde cualquier carpeta del repositorio (o con IDS_IOT_ROOT definida):

    python notebooks/Etapa_5/registrar_overlay_vivado.py

Para cada preprocesamiento de `artifacts/E5_01/sintesis_hls4ml.json`, lee los informes del proyecto
`vivado/ids_overlay/vivado_<modelo>/` (ver `comun/informes_vivado.py`) y escribe las celdas
`recursos_vivado` y `tiempo_vivado` de `artifacts/cuadro_resultados.json`. Antes comprueba que la
implementación cumple temporización y que su bitstream es el mismo que `embebido/ids_overlay/ids_<modelo>.bit`,
el que se carga en la placa.

Cómo salen los recursos
-----------------------
Son los LUT, FF, DSP y BRAM_18K del IP solo (`ids_axi_0`: el envoltorio `ids_axi` más el núcleo de hls4ml)
en el diseño ya implementado (colocado, ruteado y con la optimización física posterior), del informe
jerárquico `utilizacion_jerarquica_<modelo>.rpt`, con su porcentaje del xc7z020. Es el mismo IP que estima
la celda «Teórico Vitis», después de que Vivado lo sintetiza y lo optimiza: por ejemplo, Vivado lleva a
DSP48 multiplicaciones que Vitis HLS había estimado en LUT. El resto del overlay (AXI DMA,
interconectores, reset) entra en la celda «Real FPGA».

Cómo sale el tiempo
-------------------
Vivado no cambia los ciclos que tarda el IP: eso lo fija el RTL de Vitis HLS. Lo que decide es si el
diseño implementado funciona al reloj pedido. La celda toma los ciclos que midió la cosimulación (celda
«Teórico Vitis») y los multiplica por el período del reloj del PL que la implementación cumple (`clk_fpga_0`,
con WNS ≥ 0 y WHS ≥ 0). El detalle guarda también la frecuencia máxima que permitiría el margen,
1 / (período − WNS), y el tiempo a esa frecuencia, que no es el de la placa: el overlay corre a 100 MHz.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # notebooks/, para importar comun

from comun import cuadro  # noqa: E402
from comun import informes_vivado as iv  # noqa: E402
from comun.rutas import ARTEFACTOS  # noqa: E402

FUENTE = "notebooks/Etapa_5/registrar_overlay_vivado.py"
RUTA_E5_01 = ARTEFACTOS / "E5_01" / "sintesis_hls4ml.json"
ESTRATEGIA = "Performance_ExplorePostRoutePhysOpt"


def medir(opcion: str, celdas: dict) -> dict:
    modelo = iv.modelo_ascii(opcion)
    o = iv.overlay(modelo)
    t = o["temporizacion"]
    if not t["cumple"]:
        raise SystemExit(f"{modelo}: la implementación no cumple temporización (WNS {t['wns_ns']} ns, WHS {t['whs_ns']} ns)")
    if not o["bit_placa_igual_al_implementado"]:
        raise SystemExit(f"{modelo}: {o['archivos']['bit_placa']} no es el bitstream de {o['archivos']['bit']}: "
                         "volver a copiarlo (guía de la Etapa 5, C.1)")
    if not o["informe_jerarquico_posterior_al_bit"]:
        raise SystemExit(f"{modelo}: {o['archivos']['jerarquica']} es anterior al bitstream: volver a generarlo "
                         "sobre la implementación actual (guía de la Etapa 5, B.12)")

    vitis = celdas.get(opcion, {}).get("tiempo_vitis")
    if not vitis or "ciclos" not in vitis.get("detalle", {}):
        raise SystemExit(f"{modelo}: falta la celda tiempo_vitis (notebooks/Etapa_5/registrar_ip_vitis.py)")
    ciclos = vitis["detalle"]["ciclos"]
    periodo = t["periodo_ns"]
    us = lambda c, p=periodo: c * p / 1000  # noqa: E731
    un_paquete, lote, filas = ciclos["un_paquete"], ciclos["por_paquete_en_lote"], ciclos["filas_lote"]

    comun = {
        "proyecto": o["archivos"]["proyecto"],
        "estrategia_implementacion": ESTRATEGIA,
        "temporizacion": t,
        "bitstream": o["archivos"]["bit"],
        "sha256_bit": o["sha256_bit"],
        "bit_placa": o["archivos"]["bit_placa"],
        "bit_placa_igual_al_implementado": True,
        "vivado": "2022.2",
    }
    recursos = {
        "texto": iv.texto_recursos(o["ip"], o["disponibles"]),
        "detalle": {
            "medicion": "Vivado: report_utilization -hierarchical sobre el diseño implementado; fila ids_axi_0 (el IP solo)",
            "informe": o["archivos"]["jerarquica"],
            "estado_del_diseno": o["estado_informe_jerarquico"],
            "recursos": {r: o["ip"][r] for r in iv.RECURSOS},
            "disponibles": o["disponibles"],
            "fraccion": iv.fraccion(o["ip"], o["disponibles"]),
            "detalle_ip": o["ip"],
            "overlay_completo": {r: o["overlay"][r] for r in iv.RECURSOS},
            **comun,
        },
    }
    fmax = t["frecuencia_maxima_mhz"]
    tiempo = {
        "media": us(max(un_paquete)),
        "texto": (f"{us(min(un_paquete)):.2f}–{us(max(un_paquete)):.2f} µs por paquete a {t['frecuencia_mhz']:.0f} MHz, "
                  f"reloj cumplido tras la implementación (WNS {t['wns_ns']:+.3f} ns, WHS {t['whs_ns']:+.3f} ns); "
                  f"en lotes de {filas}, {us(lote):.2f} µs por paquete"),
        "detalle": {
            "medicion": ("ciclos de la cosimulación de Vitis HLS (celda tiempo_vitis) por el período del reloj del PL "
                         "que cumple la implementación de Vivado"),
            "informe": o["archivos"]["temporizacion"],
            "ciclos": ciclos,
            "periodo_ns": periodo,
            "tiempo_us": {"un_paquete": {"min": us(min(un_paquete)), "max": us(max(un_paquete))},
                          "por_paquete_en_lote": us(lote)},
            "frecuencia_maxima_mhz": fmax,
            "tiempo_a_frecuencia_maxima_us": {"un_paquete_max": us(max(un_paquete), 1000 / fmax),
                                              "por_paquete_en_lote": us(lote, 1000 / fmax)},
            "nota": "el overlay corre a la frecuencia del reloj del PL, no a la máxima",
            **comun,
        },
    }
    return {"recursos": recursos, "tiempo": tiempo}


def main() -> None:
    e5_01 = json.loads(RUTA_E5_01.read_text(encoding="utf-8"))
    celdas = cuadro.leer()["celdas"]
    for opcion in e5_01["por_preprocesamiento"]:
        m = medir(opcion, celdas)
        cuadro.registrar(opcion, "recursos_vivado", fuente=FUENTE, texto=m["recursos"]["texto"], unidad="recursos",
                         detalle=m["recursos"]["detalle"])
        cuadro.registrar(opcion, "tiempo_vivado", fuente=FUENTE, media=m["tiempo"]["media"], unidad="µs",
                         texto=m["tiempo"]["texto"], detalle=m["tiempo"]["detalle"])
        print(f"✓ {opcion:11s} {m['recursos']['texto']}\n  {'':11s} {m['tiempo']['texto']}")
    print(f"Celdas recursos_vivado y tiempo_vivado registradas en {cuadro.RUTA_CUADRO.relative_to(cuadro.RUTA_CUADRO.parents[1])}")


if __name__ == "__main__":
    main()
