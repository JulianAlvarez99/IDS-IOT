# Figuras e imágenes

Todas las imágenes del proyecto, agrupadas por la etapa que las produce. La columna
**Origen** indica el notebook que genera (o del que se exportó) cada figura.

> Cada notebook guarda sus figuras directamente en la carpeta de su etapa. Las figuras de
> los notebooks anteriores están en `historico/figuras/` (ver
> [`historico/README.md`](../historico/README.md)).

## Etapa 2 — Análisis estadístico y selección de características

| Archivo | Origen | Contenido |
|---|---|---|
| `Etapa_2/Distribucion de clases CIC-IOT2023.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§4) | Distribución de las 34 clases (escala log, color por familia) y de las 8 familias |
| `Etapa_2/Analisis de valores de features.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§10) | Calidad por característica: % de NaN, Inf, valor dominante y outliers (método corregido y anterior) |
| `Etapa_2/e2_01_valor_dominante.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§6.3) | Fracción del valor dominante por característica y decisión de cuasi-constantes |
| `Etapa_2/e2_01_campana_ejemplo.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§7.3) | Ejemplo explicado: histograma frente a campana de Gauss en escala original y en escala log |
| `Etapa_2/e2_01_campanas_gauss.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§7.3) | Histograma benigno/ataque, campana de Gauss, bandas μ ± kσ y límite IQR×3 de cada característica continua o de conteo |
| `Etapa_2/e2_01_outliers_dispersion_por_feature.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§7.4) | Dispersión por familia de cada característica, con outliers resaltados, límite anotado y % de outliers por familia |
| `Etapa_2/e2_01_outliers_por_familia.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§7.4) | % de outliers por característica y familia de ataque |
| `Etapa_2/e2_01_punto_fijo_bits.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§7.5) | Bits de parte entera y fraccionaria por característica en punto fijo, para cinco transformaciones (A–E, incluida Yeo-Johnson) y dos normalizaciones (estándar y robusta) |
| `Etapa_2/e2_01_correlacion_spearman.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§8) | Correlación de Spearman agrupada (dendrograma) |
| `Etapa_2/e2_01_boxplots_por_familia.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§9) | Boxplots de cada característica por familia |
| `Etapa_2/e2_01_ks_benigno_vs_ataque.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§9) | Separación univariante benigno/ataque (estadístico KS) |
| `Etapa_2/Percentiles/*.png` | `notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb` (§9) | Boxplots por clase (34 clases) de cada característica conservada; un archivo por feature |
| `Etapa_2/e2_02_balanceo_clases.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§3.3) | Filas por clase disponibles en desarrollo y tomadas para el conjunto balanceado (cuota de ataque repartida por igual entre clases) |
| `Etapa_2/SHAP_BarPlot_Binary.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§5) | Importancia SHAP global (media de \|φ\|) de las 32 características, con el % acumulado |
| `Etapa_2/SHAP_Beeswarm_binary.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§5) | Enjambre SHAP (100.000 filas): dirección del impacto de cada característica (binario) |
| `Etapa_2/e2_02_ganancia_features.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§5) | Ganancia total de XGBoost de las 32 características, en el orden de selección, con el % acumulado y los tamaños *k* = 3, 7, 10 y 16 marcados |
| `Etapa_2/e2_02_curva_features.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§6) | Error del proxy en validación (1 − F1, FPR y FNR) al agregar las características en orden de ganancia; tamaños comparados en test marcados |
| `Etapa_2/e2_02_error_por_familia.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§7) | % de filas mal clasificadas por familia en test para cada conjunto de características comparado |
| `Etapa_2/estructura_arbol_0.png` | `notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb` (§4, opcional) | Primer árbol del XGBoost binario. **Corresponde al modelo anterior (34 características)**: solo se regenera con `DIBUJAR_ARBOL=True` y Graphviz instalado |

`Percentiles/` está en `.gitignore`: existe solo en local.

## Etapa 3 — Entrenamiento y evaluación del MLP

| Archivo | Origen | Contenido |
|---|---|---|
| `Etapa_3/e3_01_entradas_z.png` | `notebooks/Etapa_3/E3_01_NAS_binario.ipynb` (§3) | Distribución de las entradas z de la red por feature y clase (train), un panel por preprocesamiento, con el rango posible y el formato `ap_fixed` de la entrada |
| `Etapa_3/e3_01_busqueda_pareto.png` | `notebooks/Etapa_3/E3_01_NAS_binario.ipynb` (§5.2) | Logloss de validación frente a MACs de todos los trials de Hyperband, MLP y CNN 1D, con el frente de Pareto y las finalistas; un panel por preprocesamiento |
| `Etapa_3/e3_01_finalistas.png` | `notebooks/Etapa_3/E3_01_NAS_binario.ipynb` (§6.2) | Finalistas en validación (media ± desviación sobre semillas): logloss, FPR y detección media por familia frente a MACs; una fila por preprocesamiento |
| `Etapa_3/e3_02_curvas_aprendizaje.png` | `notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb` (§4.2) | Entropía cruzada de train y validación por época, una curva por función de pérdida y un panel por preprocesamiento, con la mejor época marcada |
| `Etapa_3/e3_02_perdidas_validacion.png` | `notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb` (§5) | Detección media por familia frente a FPR en validación, al variar el umbral, una curva por función de pérdida; umbral 0,5 y FPR objetivo marcados |
| `Etapa_3/e3_02_punto_operacion.png` | `notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb` (§6) | Detección de cada familia de ataque frente a FPR en validación con la pérdida elegida; umbral 0,5 y umbral de la FPR objetivo marcados |
| `Etapa_3/e3_02_error_repeticiones.png` | `notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb` (§9.1) | % de error en coma flotante de cada una de las 10 repeticiones del protocolo de medición (muestras disjuntas de 20.000 filas), y su media ± desviación, en test y en el holdout |
| `Etapa_3/e3_02_familias_test_holdout.png` | `notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb` (§9.1) | Acierto medio por familia (especificidad en Benign) del modelo elegido de cada preprocesamiento, en los 10 bloques de test y del holdout |
| `Etapa_3/e3_02_holdout_por_clase.png` | `notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb` (§9.1) | Acierto medio por clase en los 10 bloques del holdout, del modelo elegido de cada preprocesamiento |

## Etapa 4 — Compresión

| Archivo | Origen | Contenido |
|---|---|---|
| `Etapa_4/e4_01_paso1_ancho.png` | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` (§6) | Diferencia de % de error con el maestro en validación de los estudiantes en coma flotante de 32, 16, 8 y 4 neuronas por capa, con y sin destilación, frente a sus MACs; tolerancia y estudiantes sin pérdida marcados; un panel por preprocesamiento |
| `Etapa_4/e4_01_paso2_bits.png` | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` (§7) | Ídem para el estudiante del ancho elegido cuantizado durante el entrenamiento a 12, 10, 8, 6 y 4 bits, con y sin destilación, y cuantizado sin reentrenar como referencia |
| `Etapa_4/e4_01_paso3_poda.png` | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` (§8) | Ídem para el estudiante cuantizado elegido con el 0, el 50 y el 75 % de los pesos podados |
| `Etapa_4/e4_01_costo_error.png` | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` (§9) | Todos los estudiantes medidos en validación: BOPs por inferencia frente a la diferencia de % de error con el maestro, con el maestro y el modelo comprimido marcados |
| `Etapa_4/e4_01_error_repeticiones.png` | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` (§11) | % de error del maestro, del modelo comprimido y de la alternativa (el mismo estudiante entrenado de la otra forma) en cada una de las 10 repeticiones del protocolo, y su media ± desviación, en test y en el holdout |
| `Etapa_4/e4_01_familias_test_holdout.png` | `notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb` (§11) | Acierto medio por familia del maestro y del modelo comprimido de cada preprocesamiento en los 10 bloques de test y del holdout |

## Etapa 5 — Síntesis HLS e inferencia en el PC

| Archivo | Origen | Contenido |
|---|---|---|
| `Etapa_5/e5_01_busqueda_fraccion.png` | `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb` (§6) | % de filas de validación en que la simulación C da otro veredicto que QKeras, según los bits fraccionarios de los acumuladores y de las salidas intermedias (F); tolerancia y valor elegido marcados; una curva por preprocesamiento |
| `Etapa_5/e5_01_busqueda_batchnorm.png` | `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb` (§7) | Ídem según los bits de la escala y del sesgo de la BatchNorm (W_bn), con la F elegida |
| `Etapa_5/e5_01_busqueda_implementacion.png` | `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb` (§8.1) | Síntesis C de cada implementación (estrategia y factor de reúso R): latencia de una inferencia frente al recurso más usado del xc7z020, con el requisito del 70 %, la tolerancia del 75 % y la finalista marcados; un panel por preprocesamiento |
| `Etapa_5/e5_01_recursos_finales.png` | `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb` (§9) | LUT, FF, DSP y BRAM_18K del núcleo hls4ml de cada modelo con la configuración final, en % del xc7z020, con su latencia y las líneas del 70 y del 75 % |
| `Etapa_5/e5_02_tiempo_pc_cpu_vs_fpga.png` | `notebooks/Etapa_5/E5_02_inferencia_pc_holdout.ipynb` (§7) | µs por paquete (escala logarítmica) en el PC con CPU y en la PYNQ-Z2: la red sola (`model.predict`, grafo de TensorFlow, IP en el PL) y preprocesar + red (grafo; PS + PL); un panel para un paquete solo y otro para lotes; un punto por preprocesamiento. Con GPU, el notebook la guarda como `e5_02_tiempo_pc_gpu_vs_fpga.png` |

## Etapa 6 — Prueba en la placa

| Archivo | Origen | Contenido |
|---|---|---|
| `Etapa_6/e6_01_tiempos_por_tramo.png` | `notebooks/Etapa_6/E6_01_prueba_holdout_fpga.ipynb` (§7) | Tiempo de PC a PC de cada modelo repartido en seis tramos (red PC → PS; selección, preprocesamiento y cuantización en el ARM; PS → PL; PL → PS; driver y respuesta; red PS → PC), con el valor y la parte del total de cada tramo; un panel para un paquete por petición y otro para lotes de 20.000 (tiempo por paquete) |
| `Etapa_6/e6_02_python_vs_c.png` | `notebooks/Etapa_6/E6_02_preprocesamiento_c.ipynb` (§7) | Los mismos seis tramos con el trabajo de cada paquete en el ARM en Python (E6_01) y en C, una barra de cada uno por modelo; paquete por petición y lotes |
| `Etapa_6/animacion_flujo_placa.html` | No la genera ningún notebook: se escribió aparte, con los tiempos de E6_02 | Animación 3D de un paquete de la PC al LED por el camino en C (D · robusta), en 13 pasos con los tiempos medidos; modo paso a paso para presentar y grabación de video MP4. Carga Three.js desde jsdelivr, así que necesita internet |
