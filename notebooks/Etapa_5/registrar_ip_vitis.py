"""
Celdas «Recursos · Teórico Vitis» y «Tiempo · Teórico Vitis» del cuadro de resultados, a partir del IP
`ids_axi` de cada modelo en Vitis HLS 2022.2.

Uso, desde cualquier carpeta del repositorio (o con IDS_IOT_ROOT definida):

    python notebooks/Etapa_5/registrar_ip_vitis.py

Para cada preprocesamiento de `artifacts/E5_01/sintesis_hls4ml.json`, lee el proyecto de Vitis HLS
`vitis/ids_axi/ids_axi_prj_<modelo>/`, donde ya corrieron la simulación C, la síntesis C, la cosimulación y
la exportación, y escribe las celdas `recursos_vitis` y `tiempo_vitis` de `artifacts/cuadro_resultados.json`.
Antes comprueba que el proyecto compila el firmware que escribió E5_01 (sha256 de cada archivo), que la
simulación C y la cosimulación pasaron y que la síntesis C cumple el reloj.

Las dos celdas son del IP completo: el envoltorio `ids_axi` (AXI-Stream de entrada y de salida, AXI-Lite,
LED) más el núcleo `myproject` que generó hls4ml. Es el mismo RTL que se exporta a `vitis/ids_axi/ip/<modelo>`
y que usa Vivado.

Cómo salen los recursos
-----------------------
Son los LUT, FF, DSP y BRAM_18K que estima la síntesis C de Vitis HLS para la función top `ids_axi`
(`solution1/syn/report/ids_axi_csynth.xml`), con su porcentaje del xc7z020. Vitis HLS los estima a partir
del RTL que genera, antes de que Vivado lo sintetice y lo optimice.

Cómo sale el tiempo
-------------------
La cosimulación ejecuta ciclo a ciclo el RTL Verilog del IP con el banco de pruebas
`vitis/ids_axi/src/ids_axi_tb.cpp`, que llama al IP cuatro veces con las filas de validación de `tb_data/`
(E5_01):

    1. un lote con todas las filas del banco (1.000),
    2. una fila sola,
    3. otra fila sola,
    4. una transferencia sin paquetes.

En cada llamada, Vitis HLS cuenta los ciclos de reloj entre `ap_start` y `ap_done`, y los deja en
`solution1/sim/report/verilog/result.transaction.rpt`. Con el período del reloj de la síntesis (10 ns,
100 MHz):

- **Por paquete:** los ciclos de las llamadas de una sola fila (2 y 3), por el período. Es lo que tarda el
  IP en devolver el veredicto de un paquete que llega solo. La media de la celda es el peor de los dos.
- **En lote:** los ciclos de la llamada 1, divididos por la cantidad de filas, por el período. El IP
  procesa los paquetes de un lote uno detrás de otro, sin solaparlos, así que es lo que agrega cada
  paquete más a una transferencia.

En cada paquete, el IP lee las 16 features del AXI-Stream, pasa el vector por las capas de la red y escribe
una palabra con el logit y el veredicto. Con `io_stream`, cada capa recibe el vector entero de la anterior,
así que, para una misma muestra, las capas trabajan una detrás de otra: el tiempo por paquete en lote es la
suma de las latencias de las capas (los informes de síntesis C de cada capa) más los ciclos de leer las
features, comparar con el umbral y escribir el resultado. La celda guarda las dos partes.

Es un tiempo teórico: supone que el DMA entrega una palabra por ciclo, sin pausas, y no incluye lo que hace
el procesador (preprocesar y cuantizar las features, programar el DMA, Python). Eso entra en la columna
«Real FPGA».
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # notebooks/, para importar comun

from comun import cuadro  # noqa: E402
from comun.rutas import ARTEFACTOS, RAIZ  # noqa: E402

FUENTE = "notebooks/Etapa_5/registrar_ip_vitis.py"
RUTA_E5_01 = ARTEFACTOS / "E5_01" / "sintesis_hls4ml.json"
DIR_IDS_AXI = RAIZ / "vitis" / "ids_axi"
BANCO = "vitis/ids_axi/src/ids_axi_tb.cpp"
RECURSOS = ["LUT", "FF", "DSP", "BRAM_18K"]


def legible(ruta: Path) -> str:
    return ruta.resolve().relative_to(RAIZ).as_posix()


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def proyecto_de(modelo: str) -> Path:
    """vitis/ids_axi/ids_axi_prj_<modelo>, sin distinguir mayúsculas (la interfaz gráfica no las respeta)."""
    nombre = f"ids_axi_prj_{modelo}".lower()
    hallados = [p for p in DIR_IDS_AXI.iterdir() if p.is_dir() and p.name.lower() == nombre]
    if len(hallados) != 1:
        raise SystemExit(f"{modelo}: se esperaba una carpeta {nombre} en {legible(DIR_IDS_AXI)}, hay {len(hallados)}")
    return hallados[0]


def numero(raiz: ET.Element, camino: str, tipo=float):
    return tipo(raiz.find(camino).text)


def recursos(raiz: ET.Element, camino: str) -> dict[str, int]:
    """Recursos de un informe de síntesis C, con DSP48E renombrado a DSP."""
    return {("DSP" if n.tag == "DSP48E" else n.tag): int(n.text) for n in raiz.find(camino)}


def transacciones(informe: Path) -> list[int]:
    """Latencia (ciclos) de cada llamada al IP, en orden, de result.transaction.rpt."""
    return [int(m.group(1)) for m in re.finditer(r"transaction\s+\d+:\s+(\d+)", informe.read_text(encoding="utf-8"))]


def latencias_capas(dir_informes: Path) -> dict[str, int]:
    """Latencia de peor caso de cada capa de la red, de su informe de síntesis C (dense, relu, normalize...)."""
    capas = {}
    for xml in sorted(dir_informes.glob("*_csynth.xml")):
        nombre = xml.name[: -len("_csynth.xml")]
        m = re.search(r"config(\d+)", nombre)
        if m is None or nombre.startswith(("ids_axi", "myproject")):
            continue
        capas[f"{nombre.split('_')[0]}_{m.group(1)}"] = numero(
            ET.parse(xml).getroot(), "./PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency", int)
    return dict(sorted(capas.items(), key=lambda kv: int(kv[0].rsplit("_", 1)[1])))


def medir(opcion: str, info: dict) -> dict:
    modelo = Path(info["proyecto"]).name.removesuffix("_prj")
    hls4ml_prj = RAIZ / info["proyecto"]
    firmware = hls4ml_prj / "firmware"
    proyecto = proyecto_de(modelo)
    solucion = proyecto / "solution1"
    informes = solucion / "syn" / "report"
    ip = DIR_IDS_AXI / "ip" / modelo

    # El proyecto compila el firmware de E5_01
    distintos = [rel for rel, h in info["firmware"].items() if sha256(firmware / rel) != h]
    if distintos:
        raise SystemExit(f"{modelo}: el firmware de {legible(firmware)} no es el de E5_01: {distintos}")
    script = (solucion / "script.tcl").read_text(encoding="utf-8")
    if f"../hls4ml/{modelo}_prj/firmware/myproject.cpp" not in script:
        raise SystemExit(f"{modelo}: {legible(solucion / 'script.tcl')} no compila {legible(firmware)}/myproject.cpp")

    # La simulación C y la cosimulación pasaron
    csim = (solucion / "csim" / "report" / "ids_axi_csim.log").read_text(encoding="utf-8")
    linea_csim = next((l.strip() for l in csim.splitlines() if l.strip().startswith("PASA")), None)
    if linea_csim is None or "CSim done with 0 errors" not in csim:
        raise SystemExit(f"{modelo}: la simulación C no pasó ({legible(solucion / 'csim')})")
    cosim = (solucion / "sim" / "report" / "ids_axi_cosim.rpt").read_text(encoding="utf-8")
    if not re.search(r"\|\s*Verilog\|\s*Pass\|", cosim):
        raise SystemExit(f"{modelo}: la cosimulación Verilog no pasó ({legible(solucion / 'sim')})")

    # Síntesis C del IP: reloj y recursos
    sintesis = ET.parse(informes / "ids_axi_csynth.xml").getroot()
    nucleo = ET.parse(informes / "myproject_csynth.xml").getroot()
    periodo = numero(sintesis, "./UserAssignments/TargetClockPeriod")
    incertidumbre = numero(sintesis, "./UserAssignments/ClockUncertainty")
    estimado = numero(sintesis, "./PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod")
    cumple_reloj = estimado <= periodo - incertidumbre + 1e-9
    if not cumple_reloj:
        raise SystemExit(f"{modelo}: la síntesis C no cumple el reloj ({estimado} ns > {periodo - incertidumbre} ns)")
    usados = recursos(sintesis, "./AreaEstimates/Resources")
    disponibles = recursos(sintesis, "./AreaEstimates/AvailableResources")
    fraccion = {r: usados[r] / disponibles[r] for r in RECURSOS}

    # Ciclos de cada llamada del banco de pruebas
    informe = solucion / "sim" / "report" / "verilog" / "result.transaction.rpt"
    t = transacciones(informe)
    filas = sum(1 for l in (hls4ml_prj / "tb_data" / "tb_input_features.dat").read_text().splitlines() if l.strip())
    if len(t) != 4 or not (t[0] > 100 * max(t[1], t[2]) and t[3] < min(t[1], t[2])):
        raise SystemExit(f"{modelo}: {legible(informe)} no tiene las cuatro llamadas del banco de pruebas: {t}")
    lote, un_paquete, vacia = t[0], [t[1], t[2]], t[3]
    capas = latencias_capas(informes)
    por_paquete_lote = lote / filas
    us = lambda ciclos: ciclos * periodo / 1000  # noqa: E731

    comun = {
        "ip": "ids_axi (envoltorio AXI-Stream / AXI-Lite / LED) + myproject (hls4ml)",
        "proyecto": legible(proyecto),
        "ip_exportado": legible(ip),
        "ip_con_component_xml": (ip / "component.xml").exists(),
        "firmware": legible(firmware),
        "firmware_igual_a_e5_01": True,
        "parte": sintesis.find("./UserAssignments/Part").text,
        "periodo_ns": periodo,
        "incertidumbre_ns": incertidumbre,
        "reloj_estimado_ns": estimado,
        "cumple_reloj": cumple_reloj,
        "simulacion_c": linea_csim,
        "cosimulacion": "Pass",
        "vitis_hls": sintesis.find("./ReportVersion/Version").text,
    }
    recursos_celda = {
        "texto": ", ".join(f"{r} {usados[r]} ({100 * fraccion[r]:.1f} %)" for r in RECURSOS),
        "detalle": {
            "medicion": "síntesis C de Vitis HLS de la función top ids_axi: estimación de recursos del RTL generado",
            "informe": legible(informes / "ids_axi_csynth.xml"),
            "recursos": {r: usados[r] for r in RECURSOS},
            "disponibles": {r: disponibles[r] for r in RECURSOS},
            "fraccion": fraccion,
            "recurso_max": max(fraccion, key=fraccion.get),
            "fraccion_max": max(fraccion.values()),
            "nucleo_myproject": recursos(nucleo, "./AreaEstimates/Resources"),
            **comun,
        },
    }
    tiempo_celda = {
        "media": us(max(un_paquete)),
        "texto": (f"{us(min(un_paquete)):.2f}–{us(max(un_paquete)):.2f} µs por paquete "
                  f"({min(un_paquete)}–{max(un_paquete)} ciclos a {1000 / periodo:.0f} MHz); "
                  f"en lotes de {filas}, {us(por_paquete_lote):.2f} µs por paquete"),
        "detalle": {
            "medicion": "cosimulación RTL (Verilog, xsim) de Vitis HLS: ciclos entre ap_start y ap_done de cada llamada al IP",
            "informe": legible(informe),
            "banco_de_pruebas": f"{BANCO} con {legible(hls4ml_prj / 'tb_data')} ({filas} filas de validación)",
            "llamadas": ["lote con todas las filas", "una fila", "una fila", "sin paquetes"],
            "como_se_obtiene": (
                "Por paquete: ciclos de las llamadas de una sola fila por el período del reloj (la media es el peor). "
                f"En lote: ciclos de la llamada con {filas} filas, divididos por {filas}, por el período; el IP procesa "
                "los paquetes uno detrás de otro. Por paquete en lote = suma de las latencias de las capas (io_stream: "
                "cada capa espera el vector entero de la anterior) + lectura de las 16 features, umbral y escritura."),
            "supuestos": "el DMA entrega una palabra por ciclo, sin pausas; no incluye el procesador (preprocesamiento, "
                         "cuantización, DMA, Python)",
            "ciclos": {"un_paquete": un_paquete, "lote": lote, "filas_lote": filas,
                       "por_paquete_en_lote": por_paquete_lote, "sin_paquetes": vacia},
            "tiempo_us": {"un_paquete": {"min": us(min(un_paquete)), "max": us(max(un_paquete))},
                          "por_paquete_en_lote": us(por_paquete_lote)},
            "paquetes_por_segundo_en_lote": round(1e6 / us(por_paquete_lote)),
            "capas_ciclos": capas,
            "suma_capas_ciclos": sum(capas.values()),
            "resto_por_paquete_en_lote_ciclos": por_paquete_lote - sum(capas.values()),
            **comun,
        },
    }
    return {"recursos": recursos_celda, "tiempo": tiempo_celda}


def main() -> None:
    e5_01 = json.loads(RUTA_E5_01.read_text(encoding="utf-8"))
    for opcion, info in e5_01["por_preprocesamiento"].items():
        m = medir(opcion, info)
        cuadro.registrar(opcion, "recursos_vitis", fuente=FUENTE, texto=m["recursos"]["texto"], unidad="recursos",
                         detalle=m["recursos"]["detalle"])
        cuadro.registrar(opcion, "tiempo_vitis", fuente=FUENTE, media=m["tiempo"]["media"], unidad="µs",
                         texto=m["tiempo"]["texto"], detalle=m["tiempo"]["detalle"])
        print(f"✓ {opcion:11s} {m['recursos']['texto']}\n  {'':11s} {m['tiempo']['texto']}")
    print(f"Celdas recursos_vitis y tiempo_vitis registradas en {legible(cuadro.RUTA_CUADRO)}")


if __name__ == "__main__":
    main()
