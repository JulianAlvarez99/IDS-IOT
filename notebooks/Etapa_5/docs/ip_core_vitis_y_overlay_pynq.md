# Etapa 5 — IP core en Vitis HLS y overlay para PYNQ-Z2

Convierte el firmware que hls4ml genera en E5_01 para cada modelo en un **IP core de
Vivado** empaquetado, con interfaces AXI y LEDs de veredicto gobernados por hardware,
y lo despliega como overlay de PYNQ.

Hay cuatro modelos, uno por preprocesamiento: `A_estandar`, `A_robusta`, `D_estandar`
y `D_robusta`. Cada uno da **su propio IP y su propio overlay**: el envoltorio es el
mismo, pero la red, sus pesos y el tipo de punto fijo de la entrada cambian.

El trabajo está repartido en el repositorio así (rutas desde la raíz):

| Qué | Dónde |
|---|---|
| Firmware generado por hls4ml, uno por modelo (salida de E5_01) | `vitis/hls4ml/<modelo>_prj/` |
| Envoltorio `ids_axi` para Vitis HLS (fuentes, script, IP exportados) | `vitis/ids_axi/` |
| Block design de Vivado (constraints, `build_overlay.tcl`, proyectos) | `vivado/ids_overlay/` |
| Archivos que van a la placa (`.bit`/`.hwh`, driver y servidor) | `embebido/ids_overlay/` |

`vitis/ids_axi/` está **fuera** de `vitis/hls4ml/` a propósito: E5_01 borra y vuelve a
escribir `vitis/hls4ml/<modelo>_prj/` en cada ejecución, así que todo lo que se guarde
allí se destruye en la siguiente. Nada de `vitis/ids_axi/` lo toca el notebook.

> **Entorno del servidor.** Vitis HLS 2022.2 no funciona sobre Debian 13 sin las
> correcciones de [`entorno_vitis_debian13.md`](entorno_vitis_debian13.md)
> (enlazador del sistema y rutas de bibliotecas), y la exportación del IP necesita
> `zip`. El paso A.0 las resume. El repositorio está en
> `/mnt/Datos/Julian_Alvarez-TFG/IDS-IOT`.

---

## 1. Arquitectura

```
   PC (Windows)                    PYNQ-Z2  ┌─── PS (ARM / Linux) ───┐┌── PL (tejido FPGA) ──┐
┌──────────────────┐   Ethernet   │         │                        ││                      │
│ 32 features      │  TCP :9000   │  eth0   │  ids_server.py         ││   ┌──────────────┐   │
│ crudas (float32) ├─────────────►│────────►│  elige 16, preprocesa  │├──►│  AXI DMA     │   │
│ test.feather     │              │         │  cuantiza a input_t    ││   └──────┬───────┘   │
│ host_sender.py   │              │         │  pynq.allocate()       ││          │ AXIS 32b  │
└──────────────────┘              │         │  AXI-Lite: N, umbral   ││   ┌──────▼───────┐   │
        ▲                         │         │  ───────────────────────┼──►│   ids_axi    │   │
        │   veredictos de vuelta  │         │                        ││   │  (envoltorio)│   │
        └─────────────────────────┤         │                        ││   │  ┌─────────┐ │   │
                                  │         │                        ││   │  │myproject│ │   │
                                  └─────────┘                        ││   │  │ hls4ml  │ │   │
                                                                     ││   │  └─────────┘ │   │
                                                                     ││   └──┬────────┬──┘   │
                                                                     │└──────┘        │led_o │
                                                                     │  AXIS          │[5:0] │
                                                                     └────────────────┼──────┘
                                                                                      ▼
                                                                          LEDs RGB LD4/LD5
                                                                    verde=benigno  rojo=ataque
```

Tres hechos estructurales condicionan el diseño:

**El Ethernet pertenece al PS, no al PL.** El MAC Ethernet del Zynq-7020 está
cableado al Processing System, así que los paquetes *tienen* que llegar primero a
Linux. En esta placa no existe ningún camino que alimente el tejido directamente
desde el cable. El PS es, por tanto, la capa de transporte, y el PL es el motor
de inferencia.

**El veredicto nunca vuelve por la CPU.** `ids_axi` expone un puerto crudo
`led_o` de 6 bits conectado directamente a los pines de los LEDs RGB. La cadena
clasificación → iluminación ocurre íntegramente en el tejido; el ARM solo mueve
datos. Ésa es la propiedad que conviene defender en la memoria, y es la razón de
que los LEDs no cuelguen de un AXI GPIO.

**El preprocesamiento y la cuantización se hacen en la placa.** El PC manda las 16
features crudas, las mismas columnas de `data/particiones/`. `ids_driver.py` les
aplica el preprocesamiento del modelo con los parámetros de E4_01 y las cuantiza al
tipo de entrada que E5_01 fijó para ese modelo. Así el PC no necesita saber qué
modelo corre en la placa, y el mismo `host_sender.py` sirve para los cuatro.

---

## 2. Los cuatro modelos y su firmware (E5_01)

Los cuatro son el MLP 16 → 32 → 32 (+BN) → 32 → 1 de E4_01, con pesos de 10 bits.
Cambian el preprocesamiento y, por él, el tipo de la entrada:

| Modelo | Preprocesamiento | `input_t` (16 por paquete) |
|---|---|---|
| `A_estandar` | recorte [mín, máx], z = (x − media) / desvío | `ap_fixed<26,9,AP_RND_CONV,AP_SAT>` |
| `A_robusta` | recorte [mín, máx], z = (x − mediana) / dispersión | `ap_fixed<25,18,AP_RND_CONV,AP_SAT>` |
| `D_estandar` | recorte [p0.1, p99.9], log1p, z = (t − media) / desvío | `ap_fixed<13,5,AP_RND_CONV,AP_SAT>` |
| `D_robusta` | recorte [p0.1, p99.9], log1p, z = (t − mediana) / dispersión | `ap_fixed<11,4,AP_RND_CONV,AP_SAT>` |

Los parámetros (recortes, centros y escalas, ajustados solo sobre train) están en
`artifacts/E4_01/modelo_comprimido.json`; los tipos, en
`artifacts/E5_01/sintesis_hls4ml.json`. Como el recorte se aplica siempre, z nunca sale
del rango de `input_t`: no hay saturación en la entrada.

Lo común a los cuatro:

- **Salida:** `result_t = ap_fixed<16,10,AP_TRN,AP_SAT>`, el **logit** (no la
  probabilidad). El veredicto es *ataque si logit ≥ 0*, que es lo mismo que
  probabilidad ≥ 0,5. `AP_TRN` redondea hacia −∞ y no cambia el signo del acumulador,
  así que comparar el logit truncado con 0 da el mismo veredicto que E4_01.
- **Implementación:** estrategia `Resource`, reúso R = n_in (16 en la primera densa,
  32 en el resto), reloj de 10 ns.
- **Pesos en la simulación C:** E5_01 escribe la ruta absoluta de los pesos
  (`WEIGHTS_DIR`) en `firmware/nnet_utils/nnet_helpers.h`. Ver la nota de A.6.
- **Banco de pruebas:** `tb_data/tb_input_features.dat` (1.000 filas de validación, ya
  preprocesadas: z) y `tb_data/tb_output_predictions.dat` (el logit de QKeras de cada
  fila).

Resultados de la síntesis C de `myproject` y de la verificación en test (E5_01):

| Modelo | LUT | FF | DSP | BRAM_18K | Error en test | Veredictos ≠ QKeras en test |
|---|---|---|---|---|---|---|
| `A_estandar` | 62,0 % | 13,7 % | 98 | 48 | 4,65 % | 40 (0,013 %) |
| `A_robusta` | 61,2 % | 12,2 % | 98 | 48 | 4,69 % | 64 (0,022 %) |
| `D_estandar` | 58,1 % | 11,3 % | 98 | 48 | 4,21 % | 34 (0,011 %) |
| `D_robusta` | 58,1 % | 11,2 % | 98 | 48 | 4,25 % | 24 (0,008 %) |

Periodo estimado 8,702 ns en los cuatro (el límite es 10 ns menos el 12,5 % de
incertidumbre: 8,75 ns). El envoltorio agrega poca lógica a estas cifras. El tiempo
de cada paquete sale de la cosimulación del IP completo (A.5).

> El envoltorio lee `input_t::value_type` e `input_t::size` del `defines.h` de cada
> firmware, así que el mismo `ids_axi.cpp` compila con cualquiera de los cuatro. El
> driver lee el mismo tipo de `sintesis_hls4ml.json`.

---

## 3. Contenido

```
vitis/ids_axi/
├── src/
│   ├── ids_axi.h            declaración del top, códigos de LED, tipos derivados
│   ├── ids_axi.cpp          el envoltorio: interfaces, pragmas, lotes
│   └── ids_axi_tb.cpp       banco de pruebas: tb_data de E5_01 contra QKeras y myproject
├── scripts/
│   └── build_ip.tcl         Vitis HLS: csim → csynth → cosim → export, un modelo por ejecución
├── ids_axi_prj_<modelo>/    proyecto Vitis HLS de cada modelo (generado, no versionado)
└── ip/<modelo>/             IP core exportado de cada modelo (generado, no versionado)

vivado/ids_overlay/
├── constraints/
│   └── pynq_z2_ids_leds.xdc    asignación de pines de los LEDs RGB
├── rtl/
│   ├── contador_latencia.v     contador de ciclos del IP, entre el DMA y el IP (B.13)
│   └── contador_latencia_tb.v  su banco de pruebas
├── scripts/
│   └── build_overlay.tcl       Vivado: block design → bitstream, un modelo por ejecución
└── vivado_<modelo>/         proyecto Vivado de cada modelo (generado, no versionado)

embebido/ids_overlay/
├── ids_driver.py        driver de placa (preprocesamiento + cuantización + DMA)
├── ids_server.py        front-end TCP en la placa
└── host_sender.py       reproducción de tráfico desde el PC + informe de exactitud
```

---

## 4. Etapa A — Vitis HLS 2022.2

### A.0 · Preparar el entorno del servidor

Solo la primera vez. Detalle completo en
[`entorno_vitis_debian13.md`](entorno_vitis_debian13.md).

```bash
# El enlazador empaquetado (binutils 2.37) no entiende las secciones .relr.dyn
# de la glibc moderna. Se sustituye por el del sistema.
cd /home/fitba/tools/Xilinx/Vivado/2022.2/tps/lnx64/binutils-2.37/bin && mv ld ld.xilinx-backup && ln -s /usr/bin/ld ld
```

```bash
# La exportación del IP empaqueta con zip, que Debian 13 no siempre trae.
command -v zip || echo "falta zip: instalarlo antes de exportar"
```

En cada sesión, antes de lanzar Vitis:

```bash
export LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu    # rutas del enlazador (csim y cosim)
export PATH=/home/fitba/tools/Xilinx/Vitis_HLS/2022.2/bin:$PATH
```

La GUI hereda el entorno del proceso que la lanza, así que **arranca Vitis desde
ese mismo terminal**; un icono de escritorio no recoge el `export`.

### A.1 · El firmware de E5_01

El firmware de cada modelo lo escribe `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb`
**en el servidor**, junto con su banco de pruebas. No hay otro camino para generarlo y
no hay que editar nada adentro: la próxima ejecución de E5_01 lo reemplaza.

Comprobación de que están los cuatro y de que `WEIGHTS_DIR` apunta a esta máquina:

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vitis/hls4ml
grep -H "typedef nnet::array" */firmware/defines.h | grep input_t
grep -H "define WEIGHTS_DIR" */firmware/nnet_utils/nnet_helpers.h
ls */tb_data
```

`input_t` debe coincidir con la tabla del §2, y `WEIGHTS_DIR` debe ser
`/mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vitis/hls4ml/<modelo>_prj/firmware/weights`.

### A.2 · Construir los cuatro IP

**Por script (recomendado, reproducible).** Un modelo por ejecución, elegido con
`IDS_MODELO`; no hay modelo por defecto:

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vitis/ids_axi
IDS_MODELO=D_robusta vitis_hls -f scripts/build_ip.tcl -l vitis_hls_D_robusta.log
```

Los cuatro, con cosimulación, uno detrás de otro (se detiene en el primero que falle):

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vitis/ids_axi
for m in A_estandar A_robusta D_estandar D_robusta; do
  IDS_MODELO=$m IDS_COSIM=1 vitis_hls -f scripts/build_ip.tcl -l vitis_hls_$m.log || break
done
```

Cada ejecución crea el proyecto `vitis/ids_axi/ids_axi_prj_<modelo>/` (lo rehace desde
cero) y deja el IP en `vitis/ids_axi/ip/<modelo>/`. Las etapas se eligen con variables
de entorno:

| Variable | Por defecto | Etapa |
|---|---|---|
| `IDS_CSIM` | 1 | simulación C con el banco de pruebas (A.3) |
| `IDS_SYNTH` | 1 | síntesis C (A.4) |
| `IDS_COSIM` | 0 | cosimulación RTL (A.5) |
| `IDS_EXPORT` | 1 | exportación al catálogo de IP (A.6) |
| `IDS_VSYNTH` | 0 | síntesis RTL en Vivado, para ver recursos reales |

La cosimulación, la exportación y la síntesis en Vivado activan la síntesis C por sí
solas. Ejemplos:

```bash
IDS_MODELO=A_estandar IDS_SYNTH=0 IDS_EXPORT=0 vitis_hls -f scripts/build_ip.tcl              # solo csim
IDS_MODELO=A_estandar IDS_CSIM=0 IDS_SYNTH=0 IDS_EXPORT=0 vitis_hls -f scripts/build_ip.tcl   # solo crea el proyecto
```

Antes de empezar, el script imprime el modelo, el tipo de entrada, las rutas y las
etapas. Si `WEIGHTS_DIR` no existe en esta máquina, avisa y se detiene si hay csim o
cosim (ver A.6).

**Por GUI**, si prefieres explorar el planificador y los informes. Hay dos formas.

*Forma 1 (recomendada): el script crea el proyecto y la GUI lo abre.* Queda
configurado exactamente igual que por script:

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vitis/ids_axi
IDS_MODELO=D_robusta IDS_CSIM=0 IDS_SYNTH=0 IDS_EXPORT=0 vitis_hls -f scripts/build_ip.tcl
vitis_hls &
```

En la GUI: **File → Open Project** → `vitis/ids_axi/ids_axi_prj_D_robusta`. Después
sigue con A.3–A.6 desde el menú **Solution** (*Run C Simulation*, *Run C Synthesis*,
*Run C/RTL Cosimulation*, *Export RTL*).

*Forma 2: crear el proyecto a mano.* Con `<modelo>` uno de los cuatro y `<repo>` =
`/mnt/Datos/Julian_Alvarez-TFG/IDS-IOT`:

1. `vitis_hls` → **Create Project** → nombre `ids_axi_prj_<modelo>`, ubicación
   `<repo>/vitis/ids_axi`.
2. **Add design files**:
   - `<repo>/vitis/ids_axi/src/ids_axi.cpp`
   - `<repo>/vitis/hls4ml/<modelo>_prj/firmware/myproject.cpp`
3. **Top Function**: pulsa *Browse* solo después de añadir las fuentes, y elige
   `ids_axi`.
4. **Add testbench files**:
   - el archivo `<repo>/vitis/ids_axi/src/ids_axi_tb.cpp`;
   - la **carpeta** `<repo>/vitis/hls4ml/<modelo>_prj/tb_data` con *Add Folder*. Tiene
     que ser la carpeta, no los dos `.dat` sueltos: Vitis la copia entera al
     directorio donde corre la simulación y el banco de pruebas abre
     `tb_data/tb_input_features.dat` con esa ruta relativa.
5. En los **tres** `.cpp`, clic derecho → *Edit CFLAGS…* → exactamente esto:
   ```
   -std=c++14 -I<repo>/vitis/ids_axi/src -I<repo>/vitis/hls4ml/<modelo>_prj/firmware
   ```
   Las rutas de `-I` deben ser **absolutas**: la GUI resuelve las relativas contra
   `solution1/csim/build`. **No** añadas ningún `-D` (ver la nota de A.6).
6. **Solution Configuration**: parte `xc7z020clg400-1`, periodo de reloj
   **10 ns**, incertidumbre **12.5%** (la de hls4ml y E5_01; si se deja vacía,
   Vitis HLS usa el 27 % y el límite baja a 7,3 ns), *flow target* **Vivado**.
7. Opcional, para que coincida con el script: **Solution → Solution Settings →
   General** → agrega `config_compile -name_max_length 80` y
   `config_schedule -enable_dsp_full_reg=false`.

> **No copies nada dentro del proyecto hls4ml.** Los archivos se añaden desde donde
> están. Son dos árboles con dueños distintos: `vitis/ids_axi/src/` se escribe a mano;
> `vitis/hls4ml/<modelo>_prj/` lo genera E5_01 y **se borra entero** en cada
> ejecución. Una copia dentro de `firmware/` desaparece sin aviso, y el proyecto de
> Vitis se queda apuntando a archivos inexistentes.
>
> `ids_axi.cpp` y `ids_axi_tb.cpp` incluyen `"ids_axi.h"` con comillas, que resuelven
> contra el directorio del propio archivo. El único include que cruza de un árbol al
> otro es `myproject.h`, y para eso está el `-I<firmware>`. Las cabeceras no se
> añaden al proyecto: Vitis HLS solo lleva `.cpp` en *Source* y *Test Bench*.
>
> El firmware trae `myproject_test.cpp`, el banco de pruebas propio de hls4ml, con
> su propio `main()`. No lo añadas: dos `main()` producen un error de enlazado que no
> se parece en nada a su causa.

### A.3 · Simulación C

**Run C Simulation.** Compila el envoltorio y el núcleo con GCC y ejecuta el banco de
pruebas. Resultado esperado (`D_robusta`; los otros cambian en el tipo y en las
cifras):

```
 features por paquete : 16
 feature_t            : ap_fixed<11,4>  rango [-8, 7.99219]  paso 2^-7
 score_t (logit)      : ap_fixed<16,10>
 umbral               : logit >= 0

[1] Lote de 1000 filas (tb_data), umbral = logit 0
  estructura (palabras, TLAST, bits altos, bit 16)  : OK
  logit de ids_axi = logit de myproject, bit a bit  : 0 de 1000 filas distintas  OK
  filas con otro veredicto que QKeras               : 0 de 1000 (0.000 %): 0 a ataque, 0 a benigno
  |logit ids_axi - logit QKeras|                    : max 0.2168, media 0.0131
  filas marcadas como ataque                        : 501 de 1000
  LED del lote: LED = 0x24  OK

[2] Una fila sola
  fila 166, logit -9.9062 (benigno): LED = 0x12  OK
  fila 6, logit +55.9688 (ataque): LED = 0x24  OK

[3] Transferencia vacia (n_packets = 0)
  sin paquetes: LED = 0x00  OK

 PASA - 1000 filas, 0 con otro veredicto que QKeras (tolerancia 2)
```

Qué comprueba:

| Chequeo | Qué valida |
|---|---|
| una palabra de salida por paquete, `TLAST` solo en la última, bits 17–31 en 0 | el lazo de lotes consume y produce en la proporción correcta; el DMA sabrá cuándo termina |
| bit 16 = (logit ≥ umbral) | el veredicto sale de la comparación con `threshold_raw` |
| logit de `ids_axi` = logit de `myproject`, bit a bit | el envoltorio pasa las features sin alterarlas (empaquetado a palabras de 32 bits incluido) |
| veredictos ≠ QKeras ≤ 2 de 1.000 | el firmware reproduce el modelo de E4_01; E5_01 midió entre 0,008 % y 0,022 % de veredictos distintos en test, así que en 1.000 filas lo esperable es 0 |
| `led_o` = reducción OR del lote | rojo si **algún** paquete del lote fue marcado; verde con una fila benigna; apagado sin paquetes |

Cada feature se convierte a `feature_t` igual que en el `myproject_test.cpp` de
hls4ml (de `float` a `ap_fixed` con `AP_RND_CONV` y `AP_SAT`), y la discrepancia se
cuenta contra el logit de QKeras de `tb_output_predictions.dat`. Si falla, el
mensaje dice qué chequeo y lista las filas.

### A.4 · Síntesis C

**Run C Synthesis.** Traduce C++ a RTL. Al terminar se abre el *Synthesis Summary*;
hay que leer cuatro bloques.

**1 · Timing.** El *Estimated* debe quedar por debajo de los 10 ns menos la
incertidumbre (1,25 ns), es decir **≤ 8,75 ns**. E5_01 midió 8,702 ns para
`myproject` en los cuatro modelos.

**2 · Latency.** Interesa el lazo de lotes. Con `n_packets` en tiempo de ejecución,
el informe muestra un rango o `?`; es normal, y por eso `ids_axi.cpp` lleva
`LOOP_TRIPCOUNT`, que solo afecta al informe, no al hardware. El tiempo de un
paquete no se lee de este informe: lo mide la cosimulación (A.5).

**3 · Interface.** Es la tabla que hay que revisar con más cuidado, porque un
error aquí no se detecta hasta Vivado:

| Puerto | Modo esperado |
|---|---|
| `in_stream`, `out_stream` | `axis` |
| `s_axi_CTRL` | `s_axilite` |
| `led_o` | salida `ap_none` |
| `n_packets`, `threshold_raw` | dentro del bundle `CTRL` |

Si `led_o` aparece como `ap_vld` o `ap_hs`, falta el pragma correspondiente y en
Vivado saldrán pines de handshake que nadie conecta.

**4 · Utilization Estimates.** Los recursos que estima la síntesis C para el IP
completo (`ids_axi` más `myproject`), sobre el presupuesto del **xc7z020**:

| Modelo | LUT (de 53.200) | FF (de 106.400) | DSP48E (de 220) | BRAM_18K (de 280) |
|---|---|---|---|---|
| `A_estandar` | 33.682 (63,3 %) | 15.380 (14,5 %) | 98 (44,5 %) | 48 (17,1 %) |
| `A_robusta` | 33.239 (62,5 %) | 13.784 (13,0 %) | 98 (44,5 %) | 48 (17,1 %) |
| `D_estandar` | 31.633 (59,5 %) | 12.615 (11,9 %) | 98 (44,5 %) | 48 (17,1 %) |
| `D_robusta` | 31.587 (59,4 %) | 12.476 (11,7 %) | 98 (44,5 %) | 48 (17,1 %) |

Salen de `solution1/syn/report/ids_axi_csynth.xml`, y
`notebooks/Etapa_5/registrar_ip_vitis.py` los registra en la celda **Recursos ·
Teórico Vitis** del cuadro de resultados. Son una estimación de Vitis HLS sobre el
RTL que genera; Vivado da los recursos exactos al implementar (B.12). El recurso
crítico son los LUT. La precisión y el reúso son decisiones de E5_01: no
se cambian acá.

### A.5 · Cosimulación (recomendada)

**Run C/RTL Cosimulation** → *Verilog*, *Dump trace: none* (por script:
`IDS_COSIM=1`).

Ejecuta el mismo banco de pruebas contra el RTL generado en lugar del C++. Es **la
única etapa que confirma que el hardware calcula lo mismo que el C++**: el `PASA`
de la cosimulación quiere decir que el RTL de `ids_axi` da, en las 1.000 filas, el
mismo logit que `myproject` en C y los mismos veredictos que QKeras dentro de la
tolerancia. Tarda bastante más que la síntesis.

Necesita enlazar un ejecutable, así que exige las correcciones de A.0.

**El tiempo por paquete.** La cosimulación cuenta los ciclos entre `ap_start` y
`ap_done` de cada llamada al IP (`solution1/sim/report/verilog/result.transaction.rpt`).
El banco de pruebas llama cuatro veces: un lote con las 1.000 filas, dos filas solas y
una transferencia vacía. A 100 MHz, en los cuatro modelos:

| Modelo | Un paquete solo | Por paquete, en el lote de 1.000 | Suma de las capas |
|---|---|---|---|
| `A_estandar` | 223–227 ciclos (2,23–2,27 µs) | 193 ciclos (1,93 µs) | 161 ciclos |
| `A_robusta` | 223–227 ciclos (2,23–2,27 µs) | 193 ciclos (1,93 µs) | 161 ciclos |
| `D_estandar` | 223–227 ciclos (2,23–2,27 µs) | 189 ciclos (1,89 µs) | 157 ciclos |
| `D_robusta` | 223–227 ciclos (2,23–2,27 µs) | 191 ciclos (1,91 µs) | 159 ciclos |

El IP procesa los paquetes de un lote uno detrás de otro, así que el tiempo por
paquete en el lote es el de la llamada dividido por 1.000. Con `io_stream`, cada
capa de la red recibe el vector entero de la anterior, y para una misma muestra las
capas trabajan una detrás de otra: por paquete, el lote tarda la suma de las
latencias de las capas (de los informes de síntesis C de cada una) más 32 ciclos de
leer las 16 features, comparar con el umbral y escribir el resultado. Es un tiempo
teórico: supone que el DMA entrega una palabra por ciclo, sin pausas, y no incluye
el trabajo del procesador. `notebooks/Etapa_5/registrar_ip_vitis.py` lee estos
informes y registra la celda **Tiempo · Teórico Vitis** del cuadro de resultados.

Si se queda colgada, casi siempre es `TLAST`: el banco de pruebas envía un número
de palabras distinto del que dice `n_packets`.

### A.6 · Exportar el IP

Por script, la exportación es la última etapa (`IDS_EXPORT=1`, por defecto). En la
GUI, **Export RTL** con estos valores:

| Campo | Valor |
|---|---|
| Format | *Vivado IP (.zip)* / *IP Catalog* |
| RTL | *Verilog* |
| Vendor | `utn` |
| Library | `ids` |
| Version | `1.0` |
| Display name | `IDS-IoT NN Accelerator (<modelo>)` |
| Output location | `<repo>/vitis/ids_axi/ip/<modelo>` |

El VLNV queda `utn:ids:ids_axi:1.0` **en los cuatro**; es lo que buscarás en el
catálogo de Vivado. Por eso cada proyecto de Vivado usa el IP de un solo modelo.

Vivado encuentra el IP por su `component.xml`, no dentro del `.zip`. El script deja
el IP desempaquetado en `ip/<modelo>/` (si la exportación dejó solo el `.zip`, copia
al lado el contenido de `solution1/impl/ip/`). Si exportaste desde la GUI y en
`ip/<modelo>/` solo hay un `.zip`, haz lo mismo a mano:

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vitis/ids_axi
cp -r ids_axi_prj_<modelo>/solution1/impl/ip/. ip/<modelo>/
```

> **`WEIGHTS_DIR` y la GUI.** Este macro solo importa en la simulación C y la
> cosimulación. Fuera de `__SYNTHESIS__`, hls4ml deja los arreglos de pesos sin
> inicializar y los carga de `firmware/weights/*.txt` al ejecutar; bajo síntesis los
> valores están empotrados en las cabeceras y el macro se ignora. **No afecta al
> hardware.**
>
> Tiene que expandirse a un *literal de cadena*, comillas incluidas, y **la GUI de
> Vitis 2022.2 estropea un `-DWEIGHTS_DIR=\"...\"`**: su diálogo *Edit CFLAGS* vuelve
> a dividir el campo, elimina las comillas escapadas y deja una ruta desnuda, con un
> error de compilación dentro de `nnet_helpers.h`:
>
> ```
> error: expected primary-expression before '/' token
> note: in expansion of macro 'WEIGHTS_DIR'
> ```
>
> Por eso E5_01 escribe la ruta absoluta directamente en el valor por defecto
> `#ifndef WEIGHTS_DIR` de `firmware/nnet_utils/nnet_helpers.h`, y ni el script ni la
> GUI pasan ningún `-D`. La ruta es la de la máquina donde corrió E5_01: si el
> firmware viene de otra máquina, o el repositorio cambió de lugar, la simulación
> termina con un `ERROR: file ... does not exist` sobre los pesos. `build_ip.tcl` lo
> detecta antes de empezar. La solución es volver a ejecutar E5_01 donde corre Vitis.

---

## 5. Etapa B — Vivado 2022.2

Un overlay por modelo. **Por script** (desde `vivado/ids_overlay/`, con el IP del
modelo ya exportado):

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vivado/ids_overlay
export PATH=/home/fitba/tools/Xilinx/Vivado/2022.2/bin:$PATH
for m in A_estandar A_robusta D_estandar D_robusta; do
  IDS_MODELO=$m vivado -mode batch -source scripts/build_overlay.tcl -log vivado_$m.log -nojournal || break
done
```

Cada ejecución arma el proyecto `vivado/ids_overlay/vivado_<modelo>/vivado_<modelo>.xpr`,
el mismo que sale de la GUI, y lo implementa con la estrategia de B.12. Si el diseño
cumple temporización, deja `ids_<modelo>.bit` + `ids_<modelo>.hwh` en
`embebido/ids_overlay/`; si el WNS o el WHS sale negativo, se detiene sin copiar nada.
Las órdenes del block design son las que Vivado registró en `vivado.jou` al construir
`A_estandar` por GUI; el script entero todavía no se ha ejecutado.

Si `vivado_<modelo>/` ya existe (por ejemplo, el proyecto hecho por GUI), el script se
detiene sin tocarlo. `IDS_SOBRESCRIBIR=1` lo borra y lo rehace:

```bash
IDS_MODELO=A_estandar IDS_SOBRESCRIBIR=1 vivado -mode batch -source scripts/build_overlay.tcl -log vivado_A_estandar.log -nojournal
```

**Por GUI**, los pasos B.1–B.12, una vez por modelo.

### B.1 · Crear el proyecto

*Create Project* → nombre **`vivado_<modelo>`**, ubicación `vivado/ids_overlay/`, con
*Create project subdirectory* → **RTL Project**, marcar *Do not specify sources at
this time* → en la selección de destino, pestaña **Boards** → **PYNQ-Z2**.

Si el PYNQ-Z2 no aparece en la lista, los ficheros de placa no están instalados.
No es bloqueante: ve a la pestaña **Parts** y elige `xc7z020clg400-1`
directamente. Se pierde el preajuste del PS. La DDR no importa, porque Linux ya la
configuró al arrancar, pero los relojes sí: sin el preajuste, Vivado supone un
cristal de 33,333 MHz en la entrada del PS, y la PYNQ-Z2 tiene uno de 50 MHz. Hay
que corregirlo en B.4.

### B.2 · Añadir el repositorio de IP

*Settings* → **IP → Repository** → `+` → selecciona `vitis/ids_axi/ip/<modelo>`,
**la carpeta de un solo modelo**. Los cuatro IP tienen el mismo VLNV; si agregas
`vitis/ids_axi/ip` entero, Vivado ve varios IP iguales y elige uno.

Debe aparecer «1 repository, 1 IP». Si no:

```tcl
update_ip_catalog -rebuild
get_ipdefs *ids*
```

### B.3 · Crear el block design

*IP Integrator* → **Create Block Design** → nombre `ids_overlay`.

### B.4 · Processing System

1. `+` → **ZYNQ7 Processing System**.
2. Pulsa **Run Block Automation** → deja los valores por defecto → OK.
3. Doble clic en el bloque del PS:
   - **PS-PL Configuration → HP Slave AXI Interface** → activa **S AXI HP0**.
     Es el camino que el DMA necesita hacia la DDR; sin él, *Connection
     Automation* no tendrá dónde enganchar los maestros.
   - **Clock Configuration** → **Input Frequency (MHz)** en **50**, el cristal
     del PS de la PYNQ-Z2. Con el preajuste de la placa ya viene así. Por Tcl:
     `set_property CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {50} [get_bd_cells processing_system7_0]`.
   - **Clock Configuration → PL Fabric Clocks** → confirma que **FCLK_CLK0** está
     a **100 MHz**. Es el reloj con el que se alimentará el acelerador, y tiene
     que corresponderse con los 10 ns con los que se sintetizó en A.4.

   Al cargar el overlay, PYNQ no programa la frecuencia de FCLK_CLK0, sino los
   dos divisores que calculó Vivado. Vivado los calcula para el PLL de E/S que
   deduce del cristal configurado, y en la placa se aplican sobre el PLL de E/S
   real, que está a 1000 MHz. Si el proyecto supone un cristal de 33,333 MHz,
   Vivado pone ese PLL en 1600 MHz y los divisores en 4 × 4, y en la placa el PL
   queda a 1000 / 16 = 62,5 MHz. Para comprobarlo en el `.hwh` (C.1):
   `PCW_CRYSTAL_PERIPHERAL_FREQMHZ` × `PCW_IOPLL_CTRL_FBDIV` tiene que dar 1000,
   y `PCW_FCLK0_PERIPHERAL_DIVISOR0` × `PCW_FCLK0_PERIPHERAL_DIVISOR1`, 10.
   `ids_driver.py` igual vuelve a fijar FCLK_CLK0 en la frecuencia del `.hwh`
   (`PCW_ACT_FPGA0_PERIPHERAL_FREQMHZ`) después de cargar el overlay, y se niega a
   seguir si no queda en ese valor.

### B.5 · AXI DMA

1. `+` → **AXI Direct Memory Access**.
2. Doble clic:
   - desmarca **Enable Scatter Gather Engine** — el driver usa transferencias simples;
   - **Width of Buffer Length Register**: súbelo a **23** bits;
   - anchura de ambos streams: **32** bits;
   - deja activados los dos canales (MM2S y S2MM).

> **Por qué 23 bits.** Por defecto son 14, es decir 16.383 bytes por
> transferencia. Cada paquete son 16 palabras de 32 bits = 64 bytes, así que el
> valor por defecto topa en **255 paquetes por transferencia**. El registro
> `n_packets` admite hasta 65.535, que son 4 MB: con 23 bits (8 MB) entra holgado.
> El driver parte los lotes según el `buffer_max_size` que PYNQ lee del `.hwh`, así
> que funciona con cualquiera de los dos anchos; con 23 bits hace menos
> transferencias.

### B.6 · Añadir el acelerador

`+` → busca `ids_axi` → añade **ids_axi_0** (el nombre que espera el driver).

### B.7 · Conectar los streams a mano

*Connection Automation* no adivina la dirección de los streams. Traza estas dos
conexiones arrastrando pin a pin:

```
axi_dma_0/M_AXIS_MM2S   →   ids_axi_0/in_stream
ids_axi_0/out_stream    →   axi_dma_0/S_AXIS_S2MM
```

Si los nombres no coinciden, lístalos:

```tcl
get_bd_intf_pins ids_axi_0/*
```

### B.8 · Automatizar el resto

**Run Connection Automation** → *Select All* → OK.

Construye el interconexionado AXI-Lite (`ps7_0_axi_periph`) hacia los dos esclavos
(`ids_axi_0/s_axi_CTRL` y `axi_dma_0/S_AXI_LITE`), crea `axi_mem_intercon` sobre
`S_AXI_HP0` y reparte relojes y resets (`rst_ps7_0_100M`).

Esa primera pasada conecta `S_AXI_HP0` con **uno solo** de los maestros del DMA,
`M_AXI_MM2S`. Pulsa **Run Connection Automation** otra vez: ahora la lista ofrece
`axi_dma_0/M_AXI_S2MM`. Márcalo, con *Slave* `S_AXI_HP0` e *Interconnect IP*
`/axi_mem_intercon` (el que creó la primera pasada). Al terminar, los dos maestros
del DMA llegan a `axi_mem_intercon` y no queda ningún pin AXI suelto.

### B.9 · Sacar `led_o` al exterior

1. Clic derecho sobre el pin `led_o` de `ids_axi_0` → **Make External**.
2. Selecciona el puerto recién creado y, en *External Port Properties*,
   renómbralo a exactamente **`led_o`**.

Vivado lo llama `led_o_0` por defecto, y el XDC suministrado no lo encontraría.

### B.10 · Restricciones

*Add Sources* → **Add or create constraints** → `constraints/pynq_z2_ids_leds.xdc`.

Asigna los seis pines de LD4/LD5 y añade un `set_false_path` sobre `led_o[*]`:
son salidas visuales, no tiene sentido que participen en el análisis temporal.

### B.11 · Validar y envolver

1. **Validate Design** (`F6`). Debe terminar sin errores; los avisos sobre
   direcciones sin asignar se resuelven con *Assign Address*. Salen además unos
   *critical warnings* `[BD 41-237] ... TUSER_WIDTH` (y `TID_WIDTH`, `TDEST_WIDTH`)
   `does not match`: el IP usa `ap_axiu<32,1,1,1>`, con esas señales de 1 bit, y el
   DMA en modo simple no las tiene. Son inocuos: las entradas quedan en 0 y el IP no
   las usa. Las salidas `interrupt` de `ids_axi_0` y las del DMA quedan sin conectar
   a propósito: el driver espera con `wait()`, que consulta el estado del DMA.
2. En la pestaña *Sources*, clic derecho sobre `ids_overlay` → **Create HDL Wrapper**
   → *Let Vivado manage wrapper and auto-update*.

### B.12 · Estrategia de implementación y bitstream

**Antes** del primer *Generate Bitstream*, en la pestaña *Design Runs*: clic derecho
en `impl_1` → **Change Run Settings…** → *Strategy* =
**`Performance_ExplorePostRoutePhysOpt`**. Desde la consola Tcl es lo mismo:

```tcl
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
```

Los cuatro modelos se implementan con esta estrategia. Con la de por defecto,
`A_estandar` no cumple por 14 ps (WNS −0,014 ns) en un solo camino, dentro de la
BatchNorm de `myproject`: un registro de estado de su máquina de control, con 85
destinos, atraviesa 4 LUT hasta la entrada A de un DSP48E1 que no tiene registro de
entrada, y el 83 % del retardo es rutado. Los nueve caminos siguientes tienen la
misma forma y quedan a menos de 0,07 ns: es la capa entera la que está en el límite.
La estrategia aplica las directivas *Explore* al placement, a la optimización física
y al rutado, y añade una optimización física después del rutado. No cambia el RTL:
el IP sigue siendo el que pasó la cosimulación.

**Generate Bitstream** encadena síntesis, implementación y bitstream. Si ya se
implementó con otra estrategia, cámbiala, haz *Reset Runs* sobre `impl_1` y vuelve a
generar: la síntesis no se repite.

Al terminar, revisa:

- **WNS ≥ 0 y WHS ≥ 0** en *Design Runs → impl_1*, o en
  `impl_1/ids_overlay_wrapper_timing_summary_postroute_physopted.rpt`. Con un WNS
  negativo el bitstream se genera igual, pero el comportamiento en placa no está
  garantizado.
- **Recursos.** `impl_1/ids_overlay_wrapper_utilization_placed.rpt` da el total del
  overlay, con el DMA y los interconnects. Los del IP solo salen del informe
  jerárquico, con la implementación abierta (*Open Implemented Design*):
  ```tcl
  report_utilization -hierarchical -hierarchical_depth 2 -file utilizacion_jerarquica_<modelo>.rpt
  ```

**El reloj se queda en 100 MHz.** Es el reloj con el que se sintetizó y cosimuló el
IP, y los tiempos por paquete de A.5 y la celda **Tiempo · Teórico Vitis** lo
suponen. Si un modelo no cumple con esta estrategia, ver §8.

Resultados, a 100 MHz con `Performance_ExplorePostRoutePhysOpt`:

| Modelo | Qué | WNS | WHS | LUT (de 53.200) | FF (de 106.400) | DSP48E1 (de 220) | BRAM_18K (de 280) |
|---|---|---|---|---|---|---|---|
| `A_estandar` | IP (`ids_axi_0`) | +0,059 ns | +0,050 ns | 13.890 (26,1 %) | 13.668 (12,8 %) | 130 (59,1 %) | 48 (17,1 %) |
| `A_estandar` | overlay completo | | | 16.672 (31,3 %) | 17.356 (16,3 %) | 130 (59,1 %) | 52 (18,6 %) |

Frente a la estimación de Vitis HLS para el mismo IP (A.4), Vivado usa menos de la
mitad de los LUT (13.890 frente a 33.682) y 32 DSP más (130 frente a 98). La
diferencia en DSP está en la BatchNorm: Vitis estimó esa capa con 1 DSP y 5.847 LUT,
y Vivado implementa sus multiplicaciones en DSP48E1, los mismos en los que termina el
camino crítico. El DMA y los interconnects suman 2.782 LUT, 3.688 FF y 4 BRAM_18K, y
ningún DSP.

### B.13 · Contador de ciclos del IP

Desde el ARM no se puede saber cuánto tarda el IP en un paquete. El ARM solo ve
cuándo termina cada canal del DMA, y lo consulta desde Python, con un costo de
cientos de µs por transferencia; el IP tarda unos 2 µs. El contador mide esa
latencia dentro del PL, en ciclos del reloj del IP:

```
AXI DMA, MM2S ──▶ contador_latencia_0 ──▶ ids_axi_0 ──▶ contador_latencia_0 ──▶ AXI DMA, S2MM
                          │
                          └── ciclos ──▶ axi_gpio_0 ◀── AXI-Lite ── PS
```

- `vivado/ids_overlay/rtl/contador_latencia.v` deja pasar los dos AXI-Stream por
  cables, sin registros: el IP y el DMA ven las mismas señales que conectados
  directo, y la inferencia no cambia ni en un ciclo.
- Cuenta desde el ciclo en que el IP acepta la primera palabra de una transferencia
  hasta el ciclo en que entrega el último resultado. Con un solo paquete, es la
  latencia del IP para ese paquete. En un lote, es el tiempo de los n paquetes, y
  aparte guarda los ciclos hasta el primer resultado.
- Un AXI GPIO de dos canales, configurado como entradas, deja esos valores en
  registros que el driver lee al terminar cada transferencia. Cada lectura trae un
  contador de transferencias, para comprobar que corresponde a la que acaba de
  terminar.
- `contador_latencia_tb.v`, en la misma carpeta, es su banco de pruebas.

El driver usa el contador si el overlay tiene un bloque `axi_gpio_0`. Los pasos que
siguen agregan el contador a un overlay ya implementado (B.1–B.12), una vez por
modelo.

**1. Abrir el proyecto.** *File → Project → Open* →
`vivado/ids_overlay/vivado_<modelo>/vivado_<modelo>.xpr`.

**2. Agregar el archivo del contador.** *Flow Navigator → PROJECT MANAGER → Add
Sources* → **Add or create design sources** → *Next* → **Add Files** →
`vivado/ids_overlay/rtl/contador_latencia.v` → **desmarcar** *Copy sources into
project* → *Finish*. Sin copiarlo, los cuatro proyectos usan el mismo archivo.

**3. (Una sola vez, opcional) Simular el contador.**

1. *Add Sources* → **Add or create simulation sources** → *Add Files* →
   `vivado/ids_overlay/rtl/contador_latencia_tb.v`, también sin copiar.
2. En *Sources → Simulation Sources*, clic derecho sobre `contador_latencia_tb` →
   **Set as Top**.
3. *Flow Navigator → SIMULATION → Run Simulation → Run Behavioral Simulation*.
4. En la consola Tcl, `run all`. Hace falta: el banco simula unos 150.000 ciclos (1,5 ms) y la
   simulación se detiene por defecto a los 1.000 ns.
5. La consola tiene que terminar en `contador_latencia_tb: TODO OK (8
   transferencias)`. Cierra la simulación.

**4. Abrir el block design.** *IP INTEGRATOR → Open Block Design*
(`ids_overlay.bd`).

**5. Reloj del PS.** Doble clic en `processing_system7_0` → *Clock Configuration*:
**Input Frequency (MHz)** en **50**, y en *PL Fabric Clocks*, **FCLK_CLK0** en **100
MHz** (B.4). Con el cristal en 33,333 MHz, el `.hwh` lleva divisores que en la placa
dejan el PL a 62,5 MHz; el driver lo corrige al cargar el overlay, pero con 50 MHz el
`.hwh` ya trae los divisores correctos (10 × 1).

**6. Quitar las dos conexiones de los streams.** Clic sobre la línea que va de
`axi_dma_0/M_AXIS_MM2S` a `ids_axi_0/in_stream` → **Delete**. Lo mismo con la que va
de `ids_axi_0/out_stream` a `axi_dma_0/S_AXIS_S2MM`.

**7. Agregar el contador.** Clic derecho en un lugar vacío del diagrama → **Add
Module…** → `contador_latencia` → OK. Aparece como `contador_latencia_0`, con la
marca *RTL*. Si no figura en la lista, el archivo no quedó en *Design Sources*
(paso 2).

**8. Pasar los streams por el contador.** Arrastrando de pin a pin:

| Desde | Hasta |
|---|---|
| `axi_dma_0/M_AXIS_MM2S` | `contador_latencia_0/s_axis_ent` |
| `contador_latencia_0/m_axis_ent` | `ids_axi_0/in_stream` |
| `ids_axi_0/out_stream` | `contador_latencia_0/s_axis_sal` |
| `contador_latencia_0/m_axis_sal` | `axi_dma_0/S_AXIS_S2MM` |

**9. Reloj y reset del contador.**

| Desde | Hasta |
|---|---|
| `processing_system7_0/FCLK_CLK0` | `contador_latencia_0/aclk` |
| `rst_ps7_0_100M/peripheral_aresetn` | `contador_latencia_0/aresetn` |

Tienen que ser las mismas redes que alimentan a `ids_axi_0` y al DMA.

**10. Agregar el AXI GPIO.** `+` → **AXI GPIO**: aparece como `axi_gpio_0`. **Deja
ese nombre**: es el que busca el driver. Doble clic → pestaña *IP Configuration*:

- *GPIO*: marcar **All Inputs**, *GPIO Width* = **32**.
- Marcar **Enable Dual Channel**.
- *GPIO 2*: marcar **All Inputs**, *GPIO Width* = **32**.
- OK.

**11. Conectar el contador al GPIO.** Despliega las interfaces `GPIO` y `GPIO2` de
`axi_gpio_0` con el `+` que tienen al lado, para ver los pines `gpio_io_i[31:0]` y
`gpio2_io_i[31:0]`:

| Desde | Hasta |
|---|---|
| `contador_latencia_0/ciclos` | `axi_gpio_0/gpio_io_i` |
| `contador_latencia_0/primero_medidas` | `axi_gpio_0/gpio2_io_i` |

**12. AXI-Lite del GPIO.** En el aviso *Designer Assistance available* → **Run
Connection Automation** → marca **solo** `axi_gpio_0/S_AXI`. Si la lista ofrece
`GPIO` o `GPIO2`, déjalos sin marcar: ya están conectados al contador y no tienen
que salir a pines. Para `S_AXI`:

- *Master* = `/processing_system7_0/M_AXI_GP0`;
- *Clock source* = `/processing_system7_0/FCLK_CLK0 (100 MHz)`;
- *Bridge IP* = `/ps7_0_axi_periph`.

`ps7_0_axi_periph` gana un tercer puerto maestro, `M02_AXI`, hacia el GPIO.

**13. Direcciones.** Pestaña *Address Editor*: `axi_gpio_0` tiene que tener una
dirección (por ejemplo `0x4120_0000`, 64K). Si figura como *Unassigned*, clic
derecho → **Assign All**. No cambies las del DMA ni las de `ids_axi_0`.

**14. Validar y guardar.** **Validate Design** (`F6`). Salen los mismos *critical
warnings* `[BD 41-237]` de B.11 sobre TUSER, TID y TDEST, y ningún error. *Ctrl+S*.
No hace falta rehacer el wrapper: el diagrama no tiene puertos externos nuevos.

**15. Bitstream.** Comprueba que `impl_1` sigue con la estrategia
`Performance_ExplorePostRoutePhysOpt` (B.12) → **Generate Bitstream**. Vivado avisa
que la síntesis está desactualizada: *Yes*.

**16. Revisar.** **WNS ≥ 0 y WHS ≥ 0** en *Design Runs → impl_1*. Si alguno es
negativo, ese bitstream no sirve: anota los valores antes de seguir.

**17. Informe jerárquico.** *Open Implemented Design* y, en la consola Tcl:

```tcl
report_utilization -hierarchical -hierarchical_depth 2 -file /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/vivado/ids_overlay/utilizacion_jerarquica_<modelo>.rpt
```

Tiene que tener las filas `contador_latencia_0` y `axi_gpio_0`.

**18. Copiar el `.bit` y el `.hwh`** a `embebido/ids_overlay/`, como en C.1.

Repite del paso 1 al 18 (salvo el 3) con los otros tres modelos. Con los cuatro:

1. En el PC, cuando Syncthing haya traído los informes, vuelve a registrar las
   celdas de Vivado: `python notebooks/Etapa_5/registrar_overlay_vivado.py`, con el
   entorno `ids-iot-dev`. La nueva implementación puede mover un poco los recursos
   del IP; su tiempo no cambia, porque sale de la cosimulación.
2. Copia a la placa los cuatro pares `.bit` + `.hwh`, `ids_driver.py` e
   `ids_server.py` (C.2), y reinicia el servidor. Al cargar cada overlay, la consola
   tiene que decir `contador de ciclos en el PL`.
3. Corre E6_01.

---

## 6. Etapa C — Exportación a la FPGA

### C.1 · Localizar los dos archivos

PYNQ resuelve un overlay a partir de un `.bit` y un `.hwh` **que compartan el
nombre base**. El `.hwh` es la descripción del hardware: de ahí saca PYNQ el mapa
de registros y los nombres de los bloques.

`build_overlay.tcl` ya los deja como `embebido/ids_overlay/ids_<modelo>.bit` y
`ids_<modelo>.hwh`, que es el nombre que el driver busca por defecto. Desde la GUI
salen en árboles distintos (`.runs` y `.gen`) y con otro nombre, así que hay que
copiarlos y renombrarlos:

```bash
cd /mnt/Datos/Julian_Alvarez-TFG/IDS-IOT
m=A_estandar
cp vivado/ids_overlay/vivado_$m/vivado_$m.runs/impl_1/ids_overlay_wrapper.bit                       embebido/ids_overlay/ids_$m.bit
cp vivado/ids_overlay/vivado_$m/vivado_$m.gen/sources_1/bd/ids_overlay/hw_handoff/ids_overlay.hwh   embebido/ids_overlay/ids_$m.hwh
```

Si se vuelve a implementar (otra estrategia, otro *Reset Runs*), hay que volver a
copiar los dos.

### C.2 · Copiar a la placa

Usuario por defecto `xilinx` / `xilinx`, IP estática `192.168.2.99`. Además del
overlay, el driver necesita tres JSON: de `seleccion_features.json` (E2_02) lee las
32 columnas que llegan en cada paquete y su orden, de `modelo_comprimido.json`
(E4_01) el preprocesamiento, y de `sintesis_hls4ml.json` (E5_01) las 16 features
del modelo y el tipo de entrada. El banco de pruebas es opcional (para la prueba de C.3):

```bash
cd embebido/ids_overlay
m=D_robusta
ssh xilinx@192.168.2.99 mkdir -p ids
scp ids_$m.bit ids_$m.hwh ids_driver.py ids_server.py ../../artifacts/E2_02/seleccion_features.json \
    ../../artifacts/E4_01/modelo_comprimido.json ../../artifacts/E5_01/sintesis_hls4ml.json \
    xilinx@192.168.2.99:~/ids/
scp -r ../../vitis/hls4ml/${m}_prj/tb_data xilinx@192.168.2.99:~/ids/tb_data_$m
```

Para tener los cuatro modelos en la placa, copia los cuatro pares `.bit`/`.hwh`; los
JSON y los `.py` son los mismos. La prueba del holdout de C.5 (E6_01) los necesita
a los cuatro:

```bash
cd embebido/ids_overlay
scp ids_*.bit ids_*.hwh ids_driver.py ids_server.py ../../artifacts/E2_02/seleccion_features.json \
    ../../artifacts/E4_01/modelo_comprimido.json ../../artifacts/E5_01/sintesis_hls4ml.json \
    xilinx@192.168.2.99:~/ids/
```

El driver comprueba que `modelo_comprimido.json` es el que E5_01 usó para sintetizar
(por su sha256) y que `seleccion_features.json` es la selección que registra E5_01
(por su commit y su fecha): copia los tres JSON del mismo commit. Cada vez que
cambien `ids_driver.py` o `ids_server.py` en el repositorio, vuelve a copiarlos:
E6_01 habla el protocolo 4 (§7) y se detiene si la placa no lo tiene; `host_sender.py`
solo necesita que `INFO` traiga `columnas_entrada`.

### C.3 · Probar el driver y arrancar el servidor

Descargar el bitstream reprograma el PL y necesita root, pero **no vale `sudo
python3` a secas, ni tampoco basta con dar la ruta absoluta del intérprete**. La
invocación correcta preserva el entorno.

Primero, la prueba del driver con el banco de pruebas de E5_01 (mismas 1.000 filas
que la simulación C):

```bash
ssh xilinx@192.168.2.99
cd ids && sudo -E env PATH=$PATH python3 ids_driver.py --modelo D_robusta
```

Imprime el tipo de entrada, cuántas filas dan otro veredicto que QKeras (lo esperable
es 0, como en A.3), la diferencia de logit y los µs por paquete, en lotes de 1.000
y de a un paquete, repartidos en las cinco etapas del DMA (`carga`, `control`,
`ps_a_pl`, `pl_a_ps`, `descarga`; su significado está en C.5).

Después, el servidor. `--modelo` elige el overlay que se carga al arrancar y, con
él, el preprocesamiento y el tipo de entrada (salvo que se pase `--bitfile`, el
overlay es `ids_<modelo>.bit`; tienen que ser del mismo modelo). Un cliente puede
cambiar de modelo sin reiniciar el servidor (operación `MODELO`, §7), que es lo que
hace E6_01 para medir los cuatro:

```bash
cd ids && sudo -E env PATH=$PATH python3 ids_server.py --modelo D_robusta
```

> **Por qué así y no de otra forma.** `sudo` hace dos cosas que rompen PYNQ, y
> hay que deshacer las dos.
>
> 1. **Reescribe el `PATH`** desde su propio `secure_path`. Desde PYNQ 2.7 el
>    paquete `pynq` no está en los `dist-packages` del sistema, sino en un
>    virtualenv en `/usr/local/share/pynq-venv` que
>    `/etc/profile.d/pynq_venv.sh` activa para el usuario `xilinx`. Así que
>    `sudo python3` resuelve a `/usr/bin/python3`, que no tiene `pynq`. Síntoma:
>    `ModuleNotFoundError: No module named 'pynq'` **ejecutando ya en la placa**.
>
> 2. **Descarta el resto del entorno**, del que depende el sondeo de
>    dispositivos de PYNQ. Si solo arreglas lo primero —llamando al intérprete
>    del venv por ruta absoluta— el `import` pasa, pero la lista de dispositivos
>    sale vacía. Síntoma: `UserWarning: No devices found, is the XRT environment
>    sourced?` seguido de `No Devices Found`. El aviso engaña: es el mensaje
>    genérico de PYNQ para lista vacía, y en una Zynq-7020 XRT no interviene.
>
> `-E` conserva el entorno y `PATH=$PATH` reinyecta el `PATH` que `-E` no llega
> a salvar del `secure_path`. Comprobación de que el problema es el entorno y no
> el hardware:
>
> ```bash
> python3 -c 'import pynq; print(pynq.__file__)'                        # ruta del venv
> sudo python3 -c 'import pynq'                                         # ModuleNotFoundError
> sudo /usr/local/share/pynq-venv/bin/python3 -c 'from pynq import Device; print(Device.devices)'   # []
> sudo -E env PATH=$PATH python3 -c 'from pynq import Device; print(Device.devices)'                # [<EmbeddedDevice>]
> ```
>
> La alternativa limpia es tomar una shell de login de root, que ejecuta los
> scripts de `/etc/profile.d/` por sí misma:
>
> ```bash
> sudo -i
> cd /home/xilinx/ids
> python3 ids_server.py --modelo D_robusta
> ```

La carga del overlay reprograma el PL. Si `Overlay()` lanza una excepción sobre
el `.hwh`, es que el par no comparte nombre base o el `.hwh` es de otra
compilación.

### C.4 · Lanzar tráfico desde el PC

```bash
cd embebido/ids_overlay        # las rutas por defecto a data/ y artifacts/ son relativas a esta carpeta
python host_sender.py --host 192.168.2.99 --n 2000 --batch 64
```

`host_sender.py` manda cada paquete de `data/particiones/test.feather` como lo
entregaría el sensor: las 32 features de la partición, crudas. Al conectarse le pide
a la placa el orden de las columnas (`INFO`, `columnas_entrada`); la placa elige las
16 features del modelo y las preprocesa. Por eso el mismo comando sirve para
cualquiera de los cuatro modelos.

Cada lote imprime su veredicto y los LEDs cambian de color al mismo ritmo. Si la
captura trae etiquetas, el script cierra con una matriz de confusión calculada
sobre inferencias **de la FPGA** — ése es el número que va al capítulo de
resultados, no el de la simulación.

Eso envía la mezcla natural de la captura. Para la **demostración en vivo** hay
un segundo modo que construye un flujo casi todo benigno e inyecta un ataque
cada N paquetes:

```bash
python host_sender.py --host 192.168.2.99 --n 500 --batch 1 --attack-every 50 --interval 0.02
```

| Opción | Para qué |
|---|---|
| `--attack-every N` | Un ataque cada N paquetes. `0` (defecto) desactiva el modo y vuelve al muestreo aleatorio. El periodo incluye la ráfaga, así que la densidad es exactamente `burst/N`. |
| `--attack-burst K` | K paquetes de ataque consecutivos por inyección. Debe ser menor que `--attack-every`. |
| `--attack-class SUBSTR` | Restringe los ataques inyectados a las etiquetas que contengan `SUBSTR`, p. ej. `SlowLoris`. Útil para mostrar en hardware las clases con más falsos negativos. |
| `--jitter F` | Aleatoriza el hueco con desviación `F × attack-every`. `0` = periodo exacto. |
| `--interval SEC` | Pausa entre lotes, para que el flujo se pueda seguir a ojo. |

> **`--batch` manda sobre lo que se ve en los LEDs.** El fabric los enclava por
> transferencia DMA, así que un lote está en rojo si **algún** paquete suyo fue
> marcado. Con `--batch 1` cada paquete tiene su propio estado y los LEDs
> alternan paquete a paquete — es lo que quieres para grabar la demo. Si
> `--batch` supera a `--attack-every`, todos los lotes contienen un ataque y los
> LEDs se quedan en rojo; el script lo avisa al arrancar.

El resumen del modo inyección puntúa la FPGA contra **lo que realmente se
envió**, no contra las etiquetas de la captura, y desglosa los fallos por clase:

```
 injected attacks : 30
   caught         : 27 (90.0% recall on what was injected)
   missed         : 3
     positions    : [79, 159, 239]
     Mirai-greeth_flood           1
 benign packets   : 270
   false alarms   : 0 (0.00%)
```

> Con `--interval` el throughput se calcula **solo sobre el tiempo en el cable**,
> excluyendo las pausas, y el script lo indica. Aun así, un `--batch 1` paga el
> coste de una transferencia DMA por paquete: las cifras de rendimiento del
> capítulo de resultados salen del modo sin pausas y con lotes grandes, no de la
> demo.

### C.5 · Prueba del holdout desde el PC (E6_01)

`notebooks/Etapa_6/E6_01_prueba_holdout_fpga.ipynb` mide el acelerador en la placa
con el mismo protocolo que las etapas anteriores (`comun/evaluacion.py`): las 10
muestras disjuntas de 20.000 filas del holdout (200.000 filas), estratificadas por
clase y con la misma huella que E3_02 y E4_01. Cada paquete va como lo entregaría el
sensor: las 32 features de la partición, crudas, en `float32` (128 bytes); la placa
elige las 16 del modelo. Para cada uno de los cuatro modelos:

1. Carga su overlay en la placa y comprueba que el sha256 del `.bit` cargado es el
   de `embebido/ids_overlay/` y el que implementó Vivado, que la placa tiene los
   mismos tres JSON que el PC y que espera las 32 columnas en el orden de la partición.
2. **Modo lote**: manda cada muestra en una sola petición, que el driver pasa en una
   sola transferencia DMA. De ahí salen el **% de error** de la FPGA, que se compara
   repetición por repetición con el punto fijo de E4_01 (la diferencia esperada,
   firmware contra QKeras, es menos de una fila cada 20.000), y el **tiempo por
   paquete** con el pipeline lleno.
3. **Modo paquete a paquete**: las primeras 1.000 filas de cada muestra, una por
   petición. Da la **latencia** de un paquete solo. Sus veredictos tienen que ser
   idénticos a los del modo lote.

Cada respuesta trae las marcas de tiempo del servidor (`LOTE_MEDIDO`, §7), y el
notebook reparte el tiempo entre el envío y la respuesta en seis tramos que suman
exactamente el total medido en el PC:

| Tramo | Qué es | Se mide |
|---|---|---|
| Red: PC → PS | desde que el PC empieza a enviar hasta que llega el último byte a la placa | con los relojes del PC y de la placa sincronizados |
| PS: seleccionar, preprocesar y cuantizar | el driver se queda con las 16 features del modelo de las 32 que llegaron (`seleccionar()`, que el notebook informa aparte) y las codifica (`codificar_seleccion()`) | reloj de la placa |
| PS → PL (DMA) | `carga` + `control` + `ps_a_pl`: copiar al búfer contiguo, AXI-Lite, y el canal MM2S hasta que el IP aceptó la última palabra | reloj de la placa |
| PL → PS (DMA) | `pl_a_ps` + `descarga`: hasta que el S2MM escribió el último resultado en la DDR, y copiarlo | reloj de la placa |
| PS: driver y respuesta | el resto del servidor hasta tener la respuesta lista | reloj de la placa |
| Red: PS → PC | desde ahí hasta que el PC recibió el último byte | relojes sincronizados |

Los relojes se sincronizan como en NTP: el PC manda `PING`, la placa responde su
`perf_counter_ns`, y el ping de menor ida y vuelta fija el desfase con una
incertidumbre de la mitad de ese RTT. Se repite después de cada lote y cada 50
paquetes sueltos, interpolando entre sincronizaciones. Solo el reparto entre los dos
tramos de red depende de esto: su suma no.

> **Lo que se ve desde el ARM.** El IP consume el stream a medida que infiere (AXI-Stream
> con contrapresión), así que el tramo PS → PL **incluye la inferencia**: en un lote, la
> de todos los paquetes menos el último; en un paquete solo, casi toda. El tiempo de
> inferencia del PL por sí solo no se puede aislar con software en el ARM. Para eso cada
> overlay tiene el contador de ciclos de B.13: el driver lo lee al terminar cada
> transferencia, y E6_01 compara sus ciclos con los de la cosimulación de A.5
> (223–227 por paquete) y registra en `tiempo_fpga` los de un paquete solo, pasados a µs.

Para correrlo:

```bash
# en la placa (con los archivos de C.2)
cd ids && sudo -E env PATH=$PATH python3 ids_server.py --modelo A_estandar --quiet
```

y después el notebook en el PC, en el entorno `ids-iot-dev` (`HOST_PLACA` y
`PUERTO_PLACA` en su celda de parámetros). Si las comprobaciones pasan, registra en
`artifacts/cuadro_resultados.json` las celdas `holdout_fpga`, `tiempo_fpga` y
`recursos_fpga`, y guarda las mediciones crudas en `artifacts/E6_01/`. La FPR y la
detección por familia necesitan los 10 bloques que cubren el holdout entero, y por
ahora no se miden.

### C.6 · Comprobación de extremo a extremo

| Qué mirar | Resultado correcto |
|---|---|
| `ids_driver.py --modelo <modelo>` | 0 (o casi 0) filas con otro veredicto que QKeras de 1.000 |
| E6_01, % de error de la FPGA | a lo sumo unas pocas filas por repetición distinto del punto fijo de E4_01; paquete a paquete = lote |
| LEDs en reposo | apagados (`0x00`) tras una transferencia sin paquetes |
| lote solo benigno | verde (`0x12`) |
| lote con algún ataque | rojo (`0x24`) |
| exactitud del `host_sender` | ≈ 0,95: el error en test del firmware es 4,2–4,7 % según el modelo (§2) |
| exactitud muy por debajo | el overlay no es del modelo de `--modelo` (se pasó `--bitfile` de otro), o los JSON no son los del firmware |

### C.7 · El camino de cada paquete en C (E6_02)

`ids_server.py` hace en Python todo lo que pasa con cada paquete. Recibe las
features por el socket, las selecciona, preprocesa, cuantiza y empaqueta con NumPy,
y maneja el DMA, los registros del IP y el contador del PL con PYNQ.
`ids_server_c.py` hace todo eso en C, con `ids_c.c` compilado en la placa como
biblioteca compartida (`libids_c.so`). Python queda para lo que pasa una vez por
overlay y por conexión: cargar el overlay con PYNQ, fijar FCLK0, leer los JSON,
reservar los búferes contiguos, aceptar la conexión y atender `INFO` y `MODELO`.
El C usa los registros que mapeó PYNQ, por sus direcciones en el proceso, y los
mismos búferes contiguos sin caché que `ids_driver.py`. Antes de lanzar cada
transferencia hace una barrera (`DSB`) y un Cache Sync del controlador L2 (el
L2C-310 de la Zynq, en `0xF8F02000`). Así las palabras están en la DDR antes de que
el DMA las lea.

Los dos servidores dan las mismas palabras, bit a bit, hablan el mismo protocolo 4
y toman las marcas de tiempo en los mismos puntos y con el mismo reloj. El de C
escucha en el puerto 9001, así que E6_01 (puerto 9000) no puede medirlo por error.

1. **Copiar** a `~/ids/`, junto a lo de C.2, los tres archivos del C:

   ```bash
   cd embebido/ids_overlay
   scp ids_c.c ids_driver_c.py ids_server_c.py xilinx@192.168.2.99:~/ids/
   ```

2. **Compilar y comparar el preprocesamiento con NumPy**, en la placa y sin `sudo`.
   No carga ningún overlay:

   ```bash
   ssh xilinx@192.168.2.99
   cd ids && python3 ids_driver_c.py --compilar --verificar
   ```

   `--compilar` llama a `gcc -O2 -std=c99 -Wall -Wextra -fPIC -ffp-contract=off
   -shared` y deja `libids_c.so` con el sha256 del `ids_c.c` del que se compiló.
   `--verificar` comprueba que el reloj del C es el de `time.perf_counter_ns` y
   compara, en los cuatro modelos, las palabras del C con las de NumPy sobre 20.000
   filas sintéticas. Esas filas recorren valores dentro y fuera de `[lo, hi]`,
   infinitos, ceros con signo y valores a mitad de camino entre dos niveles de
   `input_t`. También imprime cuánto tarda cada uno con un paquete y con 20.000.
   Tarda uno o dos minutos y tiene que terminar con `TODO IGUAL`. Si `ids_c.c`
   cambia, hay que volver a compilar: el driver no carga una biblioteca compilada de
   otro `.c`.

3. **Comparar el camino completo con el de `ids_driver.py`**, con un overlay
   cargado (necesita root, como el servidor):

   ```bash
   cd ids && sudo -E env PATH=$PATH python3 ids_driver_c.py --verificar --modelo A_estandar
   ```

   Repite lo del paso 2 y además, con el overlay cargado, compara las palabras que
   devuelve el IP por los dos caminos: en un lote de 20.000 paquetes, en ese lote
   partido en transferencias de 997 (que copian del búfer intermedio) y en 200
   paquetes de a uno. Comprueba que el contador del PL midió cada transferencia del
   C y muestra si se pudo mapear el controlador L2. Termina con la mediana de un
   paquete por cada camino, sin la red, y tiene que terminar con `TODO IGUAL`.

4. **Arrancar el servidor en C** (la misma invocación que C.3):

   ```bash
   cd ids && sudo -E env PATH=$PATH python3 ids_server_c.py --modelo A_estandar --quiet
   ```

   Al arrancar dice qué biblioteca cargó y si el C sincroniza el controlador L2.
   `--sin-l2` lo apaga, solo para comparar. Ctrl+C lo detiene igual que a
   `ids_server.py`.

5. **Medir desde el PC** con `notebooks/Etapa_6/E6_02_preprocesamiento_c.ipynb`, en el
   entorno `ids-iot-dev`. Repite la medición de E6_01 con sus mismos parámetros y
   comprueba que el IP devuelve, en las 210.000 filas de cada modelo, las mismas
   palabras que en E6_01. Después compara los seis tramos de E6_01 con los nuevos y
   guarda todo en `artifacts/E6_02/`. No toca el cuadro de resultados.

> **Si la placa no tiene `gcc`** (`gcc --version` falla), se puede compilar en el
> servidor con el compilador cruzado ARM de Vitis (`arm-linux-gnueabihf-gcc`, en
> `gnu/aarch32/lin/gcc-arm-linux-gnueabi/bin/` de la instalación de Vitis) y copiar el
> `.so` a `~/ids/`. Son las mismas opciones y los mismos dos `-D` que agrega
> `--compilar`:
>
> ```bash
> cd embebido/ids_overlay
> op="-O2 -std=c99 -Wall -Wextra -fPIC -ffp-contract=off -shared"
> arm-linux-gnueabihf-gcc $op -DIDS_FUENTE_SHA256="\"$(sha256sum ids_c.c | cut -c1-64)\"" \
>     -DIDS_OPCIONES="\"$op\"" -o libids_c.so ids_c.c -lm
> scp libids_c.so xilinx@192.168.2.99:~/ids/
> ```
>
> Después, en la placa, `python3 ids_driver_c.py --verificar`, sin `--compilar`.

---

## 7. Referencia de interfaces

### Mapa de registros AXI-Lite (`s_axi_CTRL`)

Los desplazamientos los asigna Vitis HLS; la lista autoritativa está en
`ids_axi_prj_<modelo>/solution1/impl/ip/drivers/ids_axi_v1_0/src/xids_axi_hw.h`.
`ids_driver.py` toma los desplazamientos por nombre del `.hwh` (el `ip_dict` de
PYNQ), y usa los de `xids_axi_hw.h` (`CTRL` 0x00, `n_packets` 0x10,
`threshold_raw` 0x18) solo si el `.hwh` no los trae.

| Registro        | Significado                                             |
|-----------------|---------------------------------------------------------|
| `CTRL`          | `AP_START` / `AP_DONE` / `AP_IDLE` / `AP_READY`          |
| `n_packets`     | paquetes de esta transferencia, 1 … 65535                |
| `threshold_raw` | umbral del logit, como bits crudos de `score_t`: `ceil(t · 2⁶)` en complemento a dos; 0 = logit ≥ 0 = probabilidad ≥ 0,5 |

El orden importa: los dos escalares se capturan en el flanco de `ap_start`, así
que hay que escribirlos **antes** de activar `AP_START`, y solo después lanzar
las transferencias del DMA.

### Formato del stream

| Sentido | Palabras | Contenido |
|---------|----------|-----------|
| entrada | 16 por paquete | `[W−1 : 0]` = bits de la feature en `input_t` (complemento a dos; W = 26, 25, 13 u 11 según el modelo), el resto en 0 |
| salida  | 1 por paquete  | `[15:0]` logit en `ap_fixed<16,10>` (entero con signo / 2⁶), `[16]` veredicto (1 = ataque), `[31:17]` en 0 |

`TLAST` se activa en la última palabra de salida de la transferencia.

### Protocolo del servidor (TCP, protocolo 4)

Little-endian. Cada petición empieza con un `uint32`; si es menor que `0xFFFFFF00`
es un lote (el de `host_sender.py`): `n` paquetes de 32 `float32` crudos, las
columnas de las particiones de E2_02 en el orden de `particiones.columnas` de
`seleccion_features.json` sin `label` (`INFO` las da en `columnas_entrada`). La
respuesta son las `n` palabras de salida del IP. Si no, es una operación:

| Operación | Código | Petición | Respuesta |
|---|---|---|---|
| `PING` | `0xFFFFFF01` | — | `int64`: `perf_counter_ns` de la placa al recibirla |
| `INFO` | `0xFFFFFF02` | — | `uint32 L` + `L` bytes de JSON: modelo cargado, sha256 del overlay y de los tres JSON, `columnas_entrada` (las 32, en orden) y `features_modelo` (las 16 que elige el driver), relojes del PS y del PL, versiones, `contador_pl` (si el overlay tiene el contador de B.13), `campos_tiempo` |
| `MODELO` | `0xFFFFFF03` | `uint32 L` + nombre del modelo | como `INFO`, con el overlay nuevo cargado (o `{"error": ...}`) |
| `LOTE_MEDIDO` | `0xFFFFFF04` | `uint32 n` + `n × 32` `float32` | las `n` palabras + `uint32 K` + `K` `int64` (`campos_tiempo`) |

Los `campos_tiempo` son `t_cabecera`, `t_recibido`, `t_seleccionado`,
`t_codificado` y `t_respuesta` (marcas del reloj de la placa), los ns de las cinco
etapas del DMA sumados sobre el lote, las transferencias DMA que usó, los valores
saturados al cuantizar y los tres del contador de B.13: `ciclos_pl` (ciclos del IP,
sumados sobre las transferencias), `ciclos_pl_primero` (hasta el primer resultado de
la primera transferencia) y `medidas_pl` (transferencias que el contador midió; tiene
que ser igual a las transferencias). Sin contador, los tres valen −1.

### Selección, preprocesamiento y cuantización (en la placa)

Los hace `ids_driver.py` en el ARM, con las columnas de `seleccion_features.json`,
los parámetros de `modelo_comprimido.json` y las features y el `input_t` de
`sintesis_hls4ml.json`:

```python
x = paquetes[:, indices]                         # de las 32 columnas, las 16 del modelo, por nombre y en el orden del firmware
z = (T(clip(x, lo, hi)) - centro) / escala       # en float64, después float32; T = log1p en D, identidad en A
F = W - I
q = rint(ldexp(z, F))                            # AP_RND_CONV: al par más cercano
q = clip(q, -2**(W-1), 2**(W-1) - 1)             # AP_SAT: saturar, nunca dar la vuelta
word = q & (2**W - 1)
```

Es la misma conversión que hace el banco de pruebas (de `float` a `ap_fixed` con
`AP_RND_CONV` y `AP_SAT`), y da los mismos bits. La vuelta:
`logit = int16(word & 0xFFFF) / 64` y `ataque = (word >> 16) & 1`.

### Codificación de los LEDs

`led_o[2:0]` → LD4, `led_o[5:3]` → LD5, cada uno `{R,G,B}` con el azul en el bit
menos significativo (el mismo convenio que la clase `RGBLED` de PYNQ).

| Código | Significado                                        |
|--------|----------------------------------------------------|
| `0x00` | reposo — ningún paquete en la última transferencia  |
| `0x12` | **verde** — todos los paquetes del lote benignos    |
| `0x24` | **rojo** — al menos un ataque en el lote            |

El LED se enclava por *transferencia*, no por paquete: rojo si **algún** paquete
del lote fue marcado. Con `n_packets = 1` degenera en un veredicto por paquete,
que es lo que usa la demostración en vivo.

---

## 8. Resolución de problemas

### Entorno (Debian 13)

| Síntoma | Causa |
|---|---|
| `extra characters after close-quote` | Comillas sin escapar en `-cflags` dentro de un script Tcl. |
| `cannot find crt1.o` / `cannot find -lpthread` | Falta `export LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu`. |
| `unknown type [0x13] section '.relr.dyn'` | El `binutils 2.37` empaquetado es anterior a `SHT_RELR`. Sustituir `ld` por el del sistema (A.0). |
| La exportación del IP falla al empaquetar | Falta `zip` en el sistema (A.0). |

### Vitis HLS

| Síntoma | Causa |
|---|---|
| `ERROR: IDS_MODELO tiene que ser uno de: ...` | Falta `IDS_MODELO=<modelo>` delante de `vitis_hls`; no hay modelo por defecto. |
| `ERROR: falta .../firmware/myproject.cpp` | E5_01 no escribió todavía ese modelo en esta máquina. |
| `AVISO: WEIGHTS_DIR ... no existe` / csim: `ERROR: file ... does not exist` | El firmware se escribió en otra máquina o el repositorio cambió de lugar. Volver a ejecutar E5_01 donde corre Vitis (A.6). |
| `expected primary-expression before '/' token` | Se añadió un `-DWEIGHTS_DIR` en los CFLAGS. Quitarlo (A.6). |
| csim: `ERROR: no se pudo abrir tb_data/...` | En la GUI se añadieron los `.dat` sueltos, o nada, en lugar de la carpeta `tb_data` (A.2, forma 2, paso 4). |
| csim: `FALLA` con más de 2 filas con otro veredicto que QKeras | `tb_data` y el firmware no son de la misma ejecución de E5_01, o el firmware se editó a mano. |
| Error de enlazado por `main()` duplicado | Se añadió `myproject_test.cpp` además del banco de pruebas propio. |
| Tras ejecutar E5_01, Vitis no encuentra `ids_axi.cpp` | Se copiaron las fuentes dentro del proyecto hls4ml, y E5_01 borró la carpeta entera. Añádelas desde `vitis/ids_axi/src/` (A.2). |
| `config_array_partition -maximum_size not supported` | Inocuo. Es una opción heredada de Vivado HLS que Vitis HLS eliminó; `build_ip.tcl` nunca la emite. |
| `led_o` aparece como `ap_vld` en el informe de interfaz | Falta el pragma `INTERFACE ap_none` sobre ese puerto. |

### Vivado

| Síntoma | Causa |
|---|---|
| `ERROR: no IP repository at .../ip/<modelo>` | Falta exportar el IP de ese modelo (A.6). |
| `create_bd_cell` no encuentra el VLNV | Repositorio de IP no añadido, falta `update_ip_catalog`, o en `ip/<modelo>/` solo hay un `.zip` (A.6). Comprueba con `get_ipdefs *ids*`. |
| Falla la conexión de `in_stream` | Vitis HLS pudo nombrar la interfaz de otra forma. Lista con `get_bd_intf_pins ids_axi_0/*`. |
| XDC: `no ports matched led_o[*]` | El puerto externo sigue llamándose `led_o_0`. Renómbralo en el BD (B.9). |
| Validate: `[BD 41-237] ... TUSER_WIDTH` / `TID_WIDTH` / `TDEST_WIDTH does not match` | Esperado e inocuo (B.11). |
| `M_AXI_S2MM` sin conectar tras *Run Connection Automation* | La primera pasada conecta `S_AXI_HP0` a un solo maestro del DMA. Hace falta una segunda pasada (B.8). |
| WNS negativo tras implementación | `impl_1` corrió con otra estrategia. Cámbiala a `Performance_ExplorePostRoutePhysOpt`, haz *Reset Runs* y vuelve a generar (B.12). Si aun así no cumple, prueba otra estrategia `Performance_*` (por ejemplo `Performance_ExtraTimingOpt`) antes que bajar el reloj, que cambia los tiempos por paquete. |
| `build_overlay.tcl`: `ERROR: ya existe .../vivado_<modelo>` | Ya hay un proyecto de ese modelo, por ejemplo el de la GUI. `IDS_SOBRESCRIBIR=1` lo borra y lo rehace (§5). |
| `build_overlay.tcl`: `el diseño no cumple temporización` | WNS o WHS negativo con la estrategia de B.12. El bitstream no se copia; los informes están en `vivado_<modelo>/vivado_<modelo>.runs/impl_1/`. |
| *Connection Automation* no ofrece destino para el DMA | `S_AXI_HP0` sin habilitar en el PS (B.4). |

### Placa

| Síntoma | Causa |
|---|---|
| `No module named 'pynq'` **ejecutando en la placa** | Lanzaste con `sudo python3`. `sudo` descarta el `PATH` del usuario y resuelve a `/usr/bin/python3`, que no ve el virtualenv de PYNQ. Usa `sudo -E env PATH=$PATH python3` (C.3). |
| `Root permissions required.` | Descargar el bitstream reprograma el PL. Hace falta root, con la invocación de C.3. |
| `No devices found, is the XRT environment sourced?` + `No Devices Found` | Engañoso: XRT no interviene en una Zynq-7020. `sudo` descartó el entorno del que depende el sondeo de dispositivos. Pasa si arreglaste solo el intérprete (ruta absoluta al venv) sin conservar el entorno. Usa `sudo -E env PATH=$PATH python3` (C.3). |
| `falta ids_<modelo>.hwh` / `Overlay()` falla al leer el `.hwh` | El `.bit` y el `.hwh` no están juntos, no comparten nombre base, o son de compilaciones distintas. |
| `no se encontró seleccion_features.json` (o `modelo_comprimido.json`, `sintesis_hls4ml.json`) | Faltan los JSON junto a `ids_driver.py` (C.2). |
| `... no es el JSON de E4_01 con el que E5_01 sintetizó los modelos` o `... no es la selección de E2_02 con la que se entrenaron los modelos` | Los JSON son de commits distintos. Cópialos del mismo (C.2). |
| `se esperaban filas de las 32 columnas de la captura` | Se llamó a `predecir()` con las 16 features ya elegidas. El driver recibe las 32 columnas de la partición; con un `DataFrame`, las toma por nombre. |
| `host_sender.py`: `does not report columnas_entrada` o `did not answer INFO` | La placa tiene un `ids_server.py` anterior al protocolo 3. Copia `ids_driver.py` e `ids_server.py` otra vez (C.2). |
| E6_01: `el overlay no tiene el contador de ciclos del PL` | El overlay de ese modelo no tiene `axi_gpio_0`: falta B.13, o la placa tiene un `.bit`/`.hwh` sin el contador. Agrégalo (B.13) y copia los dos archivos (C.1, C.2). La consola del servidor dice al cargar cada overlay si encontró el contador. |
| E6_01: `el contador del PL no midió cada transferencia DMA` | El contador no ve los streams del IP: revisa B.13, pasos 8 y 9 (los cuatro AXI-Stream, `aclk` y `aresetn`). |
| `ids_driver.py --modelo`: el contador da unos pocos ciclos, o siempre lo mismo en lote y en paquete | Los streams del contador están cruzados (entrada con salida) o conectados a otra cosa que el IP: revisa B.13, paso 8. |
| `dma.recvchannel.wait()` se cuelga | `n_packets` no coincide con las palabras enviadas, así que `TLAST` nunca llega. El búfer de entrada debe tener exactamente `n_packets × 16` palabras. |
| `[ids] aviso: ... valores saturados` | Alguna feature llegó fuera del rango de `input_t`. Con el recorte del preprocesamiento no debería pasar: revisa que las columnas sean las 16 de `sintesis_hls4ml.json`, en unidades crudas. |
| Exactitud mucho peor que 0,95, o todo del mismo lado | El overlay no es del modelo que dice `--modelo` (se pasó un `--bitfile` de otro), así que el preprocesamiento y el tipo de entrada no coinciden con la red. |
| Los LEDs nunca se encienden | `led_o` sin conectar en el BD, o el XDC no se añadió a `constrs_1`. |
| E6_01: `La placa no respondió a INFO` o `La placa habla el protocolo …` | La placa tiene un `ids_server.py` anterior, sin las operaciones de medición. Copia `ids_driver.py` e `ids_server.py` otra vez (C.2) y reinicia el servidor. |
| E6_01: el sha256 del overlay de la placa no es el de `embebido/ids_overlay/` | Se reimplementó en Vivado y no se volvió a copiar el `.bit` a la placa, o al revés (C.1, C.2). |
| E6_01: Δ de varias filas por repetición contra el punto fijo de E4_01 | Lo mismo que una exactitud mala en `host_sender`: overlay y JSON de modelos o commits distintos. Con paquete a paquete ≠ lote, sospecha del DMA (búferes o `n_packets`). |

---

## 9. Qué está verificado y qué no

**Verificado en el servidor, por E5_01.** El firmware de cada modelo: la simulación C
de `myproject` en validación, test y holdout contra QKeras, y su síntesis C (las
cifras del §2).

**Verificado en local (Windows, sin herramientas de Xilinx).** Con MSVC y las
cabeceras `ap_types` de hls4ml 0.7.1:

- `ids_axi_tb.cpp` con `ids_axi.cpp` y el firmware de cada modelo da `PASA` en los
  cuatro: 0 de 1.000 filas con otro veredicto que QKeras, y el logit de `ids_axi`
  igual al de `myproject` bit a bit. |logit − QKeras| máximo: 0,568 (`A_estandar`),
  0,217 (`A_robusta`), 0,406 (`D_estandar`), 0,217 (`D_robusta`).
- `ids_driver.py` contra el banco de pruebas, sin diferencias en ningún modelo: las
  palabras que empaqueta son las mismas que arma el banco de pruebas (16.000 por
  modelo); su preprocesamiento de las filas crudas reproduce el z de `tb_data` bit a
  bit, y el de `comun.preprocesamiento` en toda la partición de test (4.744.288
  valores), sin ninguna saturación; la decodificación y `threshold_raw` coinciden con
  el banco de pruebas.
- `ids_driver.py`, `ids_server.py` y `host_sender.py` de punta a punta por TCP, con un
  `pynq` simulado que responde las palabras del banco de pruebas: exactitud 0,951
  (`A_estandar`) y 0,953 (`D_robusta`) en esas 1.000 filas.
- `build_ip.tcl` con los comandos de Vitis HLS reemplazados por registros: la
  secuencia de comandos de cada combinación de etapas, los errores sin modelo o con
  un modelo inválido, y la detección de un `WEIGHTS_DIR` de otra máquina.
- `build_overlay.tcl` con las órdenes de Vivado reemplazadas por registros: la
  secuencia de órdenes (con y sin ficheros de placa), y que se detiene sin modelo,
  con un modelo inválido, con un proyecto ya existente sin `IDS_SOBRESCRIBIR=1` y con
  un WNS negativo, en este último caso sin copiar el bitstream.

**Verificado en el servidor, en Vitis HLS 2022.2 (2026-12-06).** La simulación C, la
síntesis C, la cosimulación y la exportación de `ids_axi` (A.3–A.6) con los cuatro
modelos. La simulación C y la cosimulación dan `PASA`: 0 de 1.000 filas con otro
veredicto que QKeras. Los cuatro cumplen el reloj (8,702 ns estimados) y usan
59,4–63,3 % de LUT, 44,5 % de DSP y 17,1 % de BRAM_18K. Los tiempos por paquete
están en A.5, y cada `ip/<modelo>` tiene su `component.xml`.

**Verificado en el servidor, en Vivado 2022.2 (2026-12-07).** Los cuatro overlays
(B.1–B.12) cumplen temporización a 100 MHz con `Performance_ExplorePostRoutePhysOpt`:
WNS +0,059 / +0,171 / +0,139 / +0,100 ns y WHS +0,050 / +0,012 / +0,023 / +0,011 ns
(`A_estandar` / `A_robusta` / `D_estandar` / `D_robusta`). Los `.bit` de
`embebido/ids_overlay/` son los que implementó Vivado (mismo sha256) y los `.hwh`
traen los registros del IP y `C_SG_LENGTH_WIDTH` = 23.
`notebooks/Etapa_5/registrar_overlay_vivado.py` registró en el cuadro de resultados
los recursos del IP solo (`recursos_vivado`, post-route) y el tiempo de cosimulación
(`tiempo_vivado`). Las órdenes del block design de `build_overlay.tcl` son las que
registró la construcción de `A_estandar` por GUI.

**Verificado en local, para E6_01 (2026-12-08).** La selección del driver: con las
32 columnas de la partición da, en todo el holdout (4.668.658 filas) y en los cuatro
modelos, las mismas palabras que tomar las 16 features por nombre, sin saturaciones.
`ids_driver.py`, `ids_server.py`, `host_sender.py` y el notebook E6_01 de punta a punta
por TCP, con un `pynq` simulado que lee los `.hwh` reales y responde con una regla
determinista: las 40 transferencias de los lotes coinciden palabra por palabra con
esa regla aplicada a las muestras del holdout, el % de error que registra el notebook
coincide con el recalculado aparte, paquete a paquete = lote, los seis tramos suman el
total, y con la tolerancia real (3 filas) un modelo que no reproduce el punto fijo no
se registra en el cuadro. Contra un servidor del protocolo anterior, `host_sender.py`
y el notebook se detienen con un mensaje que pide copiar los archivos nuevos.

**Verificado en local, para el contador (2026-12-09).** `ids_driver.py` e
`ids_server.py` con un `pynq` simulado que agrega `axi_gpio_0` y un contador: los
ciclos de una transferencia y de un lote repartido en varias, el primer resultado, una
transferencia que el contador no midió (`medidas_pl` queda por debajo) y la vuelta de
su número de medidas a 16 bits; sin contador, `contador_pl` es falso y los tres campos
valen −1. Las celdas de análisis de E6_01 con las mediciones de la placa y ciclos
simulados: la tabla contra la cosimulación, `tiempo_fpga` y `prueba_placa.json`, y una
transferencia sin medir detiene el notebook.

**Sin verificar.** `build_overlay.tcl` ejecutado entero (no agrega el contador de
B.13); `contador_latencia_tb.v`, porque en local no hay simulador de Verilog (corre en
Vivado, B.13 paso 3); y todo lo que corre en la placa: el driver con el banco de
pruebas (C.3) y E6_01 (C.5).
