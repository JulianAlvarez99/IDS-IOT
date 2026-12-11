# Histórico

Archivos de versiones anteriores del proyecto, reemplazados por los notebooks y los
proyectos actuales. Se conservan como registro: no se mantienen y no están pensados para
volver a ejecutarse. Usan rutas relativas a su ubicación original, y los notebooks leen
`data/df_binary_balanced.feather` y `data/test_real_traffic.feather` (otra partición,
con 18 features escritas a mano) y reajustan un `StandardScaler`. El detalle de cada
problema está en [`docs/deuda_tecnica_notebooks.md`](../docs/deuda_tecnica_notebooks.md).

La estructura de carpetas repite la del proyecto. Se movieron aquí el 2026-12-10.

## Notebooks

| Archivo | Qué era | Lo reemplaza |
|---|---|---|
| `notebooks/Etapa_3/E3_06_simulador_tiempo_real.ipynb` | Simulación de tráfico en tiempo real y latencia de inferencia en CPU, medida con `time.time()` y sin el preprocesamiento (E-03) | `notebooks/Etapa_5/E5_02_inferencia_pc_holdout.ipynb` |
| `notebooks/Etapa_4/E4_07a_compresion_Pruning-QAT.ipynb` y `E4_07a_compresion_Pruning-QAT_corregido.ipynb` | Poda + QAT con TF-MOT; la primera versión tiene una celda que falla (C-03, D-05) | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` |
| `notebooks/Etapa_4/E4_07b_compresion_Destillation.ipynb` | Destilación hacia un estudiante compacto | E4_01 |
| `notebooks/Etapa_4/E4_07c_compresion_PQAT.ipynb` | Poda + QAT con QKeras y pérdida focal | E4_01 |
| `notebooks/Etapa_4/E4_07d_eval_compressed_model.ipynb` | Comparación de los modelos comprimidos sobre `test_real_traffic.feather` | E4_01 |
| `notebooks/Etapa_5/E5_05a_HLS4ML.ipynb` y `plotting.py` | hls4ml del modelo PQAT con la precisión por defecto (D-23), y las figuras de perfilado de precisión | `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb` |
| `notebooks/Etapa_6/E6_08a_pynq_z2_primeros_pasos.ipynb` | Primeros pasos en la placa: Jupyter, overlay base, carga de bitstreams | `notebooks/Etapa_6/E6_01_prueba_holdout_fpga.ipynb` y `E6_02_preprocesamiento_c.ipynb` |

## Hardware

| Archivo | Qué era | Lo reemplaza |
|---|---|---|
| `vitis/hls4ml/pynq_modelo_estudiante_destilado_qat_prj/` (y su `.tar.gz`) | Firmware hls4ml del modelo anterior, de 18 features, con la BatchNorm y las densas en `ap_fixed<16,6>` con `AP_WRAP` (D-23) | `vitis/hls4ml/<modelo>_prj/`, escrito por E5_01 |
| `vitis/ids_axi/ids_axi_prj/` | Proyecto Vitis HLS del envoltorio AXI con ese firmware | `vitis/ids_axi/ids_axi_prj_<modelo>/` |
| `vitis/ids_axi/ip/` | IP exportado de ese proyecto (`component.xml`, `export.zip` y sus carpetas) | `vitis/ids_axi/ip/<modelo>/` |
| `vitis/ids_axi/scripts/regenerate_firmware.py` | Regeneraba el firmware hls4ml; obsoleto, sale con error (D-23) | E5_01 |
| `vivado/ids_overlay/project_ids/` | Proyecto Vivado (GUI) del overlay con ese IP, que tomaba de `vitis/ids_axi/ip` sin subcarpeta de modelo | `vivado/ids_overlay/vivado_<modelo>/` (`scripts/build_overlay.tcl` o la GUI) |

## Modelos, datos y figuras

| Archivo | Qué era | Lo reemplaza |
|---|---|---|
| `models/51epochs_128batch/`, `71epochs_64batch/` y `92epochs_32batch/` | MLPs de 18 features entrenados por E3_05 | `models/E3_02/` |
| `models/mlp_v2/` | MLP de E3_05b (class weight y focal loss), maestro de E4_07 | `models/E3_02/` |
| `models/QAT_15epochs_128batch/`, `PQAT_15epochs_128batch/` y `Destillation_15epochs_128batch/` | Estudiantes de E4_07a, E4_07c y E4_07b | `models/E4_01/` |
| `data/df_binary_balanced.feather` y `data/test_real_traffic.feather` | Partición anterior: 90 % de desarrollo balanceado y 10 % con la distribución natural | `data/particiones/`, escrita por E2_02 |
| `figuras/Etapa_3/` | Figuras de E3_05, E3_05b y E3_05c: topología del MLP fijado a mano (`arquitectura_ganadora_binario.png`), y curvas y matrices de confusión de los modelos de arriba | Figuras `e3_01_*` y `e3_02_*` |
| `figuras/Etapa_4/` | Métricas del estudiante destilado (E4_07b) y del modelo PQAT (E4_07c) | Figuras `e4_01_*` |

Las figuras de Etapa 3 y 4 se exportaron a mano: su origen se dedujo del nombre de la
carpeta del modelo y del notebook que lo entrena.

## Git

`historico/vitis/`, `historico/vivado/`, `historico/models/` y `historico/data/` quedan fuera
de git igual que en la raíz: las reglas `vitis/`, `vivado/`, `models/`, `data/` y `*.feather`
del `.gitignore` valen en
cualquier carpeta. Siguen versionados los archivos que ya lo estaban: el firmware de
`pynq_modelo_estudiante_destilado_qat_prj/` y las arquitecturas JSON de
`QAT_15epochs_128batch/` y `PQAT_15epochs_128batch/`. `historico/notebooks/` y
`historico/figuras/` están versionadas.
