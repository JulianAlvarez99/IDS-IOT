# Deuda técnica — notebooks del proyecto IDS-IoT

Auditoría de los 15 notebooks del repositorio (3.307 líneas de código en celdas,
sin contar markdown). Fecha: 27 de agosto de 2026.

El objetivo es doble: reducir el riesgo de perder trabajo o de manejar números
irreproducibles antes de la defensa, y dejar el código en un estado que un tribunal
pueda leer.

---

## 0 · Seguimiento

Estado de los hallazgos a medida que se revisa cada etapa.

| Hallazgo | Estado | Dónde / cómo |
|---|---|---|
| D-01 | ✅ Resuelto | E2_01 ya no borra ningún archivo. El dataset completo pasó a llamarse `data/cic_iot2023_completo.feather`, porque no es temporal: lo lee E2_02, que arma las particiones de `data/particiones/` que leen los demás notebooks. |
| D-02 | ✅ Resuelto (2026-12-10) | Nuevo módulo `notebooks/comun/rutas.py`, que resuelve la raíz con `.git` o con `IDS_IOT_ROOT`. Lo usan los nueve notebooks activos (E2_01, E2_02, E3_01, E3_02, E4_01, E5_01, E5_02, E6_01 y E6_02) y `comun/artefactos.py`, `cuadro.py` e `informes_vivado.py`. Ninguno tiene rutas `Z:/`. Los notebooks con rutas propias se borraron (E3_05/05b/05c/05d, D-19) o están en `historico/` (E3_06, E4_07a/a_corregido/b/c/d, E5_05a y E6_08a). |
| D-04 | ✅ Resuelto (2026-12-10) | Nuevo `notebooks/comun/reproducibilidad.py` con `fijar_semillas(seed, tensorflow=...)`. Lo usan E2_01 y E2_02 (este entrena XGBoost, que con `hist` en CPU es determinista) y E3_01, el primero que entrena redes con `tensorflow=True` (operaciones deterministas, semilla en Hyperband y `keras.utils.set_random_seed` antes de cada finalista). E3_02 hace lo mismo antes de cada entrenamiento, y al reejecutarlo reproduce las mismas redes. E4_01 (Etapa 4, escrito el 2026-11-25) también: semilla antes de cada estudiante. E5_01 también la fija. Los notebooks que entrenaban sin semilla se borraron (E3_05, E3_05b y E3_05d, reemplazados por E3_02) o están en `historico/` (E3_06 y E4_07a/b/c/d, reemplazados por E4_01). |
| D-05 | ✅ Resuelto (2026-12-10) | (2) `xgb.XGBModel.load_model(...)` se llamaba sobre la clase. Ahora E2_02 guarda el modelo en `models/xgboost/` y lo recarga con `XGBClassifier().load_model(...)`, comprobando que predice igual. (1) La celda de `05d` se borró con el notebook (D-19). (3) La de `07a` está en `historico/notebooks/Etapa_4/`. |
| E-02 | ✅ Resuelto | E2_02 calcula SHAP una sola vez, sobre 200.000 filas de train estratificadas por clase, con TreeSHAP exacto. Tarda 582 s con un proxy de 1.603 árboles, y el ranking es estable entre mitades (ρ = 0,9996). Antes había dos pasadas sobre 10⁶ filas, y la segunda tardaba 39 min. |
| E-01 | ✅ Resuelto | La ingesta de E2_01 escribe en streaming con `pyarrow.ipc.new_file`. Verificado: mismo esquema y mismos valores que el Feather original. |
| E-05 | ✅ Resuelto | Correlación de Pearson y Spearman sobre una muestra estratificada de 500 k filas con semilla, con comprobación de estabilidad. |
| D-10 (nuevo) | ✅ Resuelto | E2_01 aplicaba IQR×3 en escala lineal a features con mayoría de ceros y a binarias. Como Q1 = Q3 = 0, todo valor distinto de 0 contaba como outlier (por ejemplo, el "21 %" de `udp`). Ahora se usa IQR sobre `log1p`, solo en continuas y conteos. |
| D-11 (nuevo) | ✅ Resuelto | La tabla `stats_by_class` de E2_01 no se mostraba porque estaba dentro de un `if`. |
| D-12 (nuevo) | ✅ Resuelto | E2_02 descartaba `https` como "casi todo ceros", pero su valor no nulo aparece en el 70,8 % del benigno frente al 3,9 % del ataque. Ahora E2_02 lee las 32 features de `artifacts/E2_01/decisiones_limpieza.json`: entra `https` y salen `srate`, `ipv` y `llc`. |
| D-14 (nuevo) | ✅ Resuelto (2026-12-10) | La selección de features de E2_02 se hacía sobre las 46,7 M filas, incluido el 10 % que E3_05 aparta como holdout, así que la evaluación final sobre ese holdout quedaba sesgada a favor. **Ahora E2_02 crea la partición:** aparta el holdout (10 % de cada clase) antes de mirar ninguna feature. Arma el conjunto balanceado: todo el benigno y la misma cantidad de ataque, repartida por igual entre las 33 clases. Lo divide 70/15/15 y guarda las cuatro partes en `data/particiones/` (32 features en `float32` + `label`), con su sha256 en `artifacts/E2_02/seleccion_features.json`. **E3_01** (antes E3_04) ya lee `train` y `validacion` de `data/particiones/`, con las 16 features de `seleccion_features.json` y el sha256 verificado; no lee test ni el holdout. **E3_02** lee las cuatro particiones con su sha256: decide en validación y lee test y el holdout recién después. **E4_01** lee las cuatro particiones con su sha256 y las decisiones de E3_02 (decide en validación; test y holdout recién al final). **E5_02, E6_01 y E6_02** leen el holdout de `data/particiones/`, en el archivo que registra `seleccion_features.json`. Ningún notebook activo lee `df_binary_balanced.feather` ni `test_real_traffic.feather`, que son otra partición: los que los leían se borraron (E3_05/05b/05c/05d) o están en `historico/` (E3_06 y E4_07a/b/c/d). Los dos archivos están en `historico/data/` (2026-12-10), y `comun/rutas.py` ya no define sus rutas. |
| E-07 (nuevo, entorno) | ✅ Resuelto | `shap` 0.48 no puede leer modelos de xgboost 3.x: `TreeExplainer` falla al convertir `base_score` (`'[4.7E-1]'`). E2_02 usa el TreeSHAP nativo de XGBoost (`pred_contribs=True`), el mismo algoritmo, y deja `shap` solo para dibujar. |
| D-13 (nuevo) | 🔴 Abierto (con más evidencia) | E2_01 §10.2: `number` vale 9,5 y `weight` 141,55 en el 98 % de las filas de ataque y nunca en el benigno; `iat` es casi constante (≈ 8,3·10⁷) en DDoS, DoS y Mirai. Podrían ser artefactos de la captura. **Ablación con el proxy XGBoost** (versión anterior de E2_02, con muestreo proporcional): sin las tres, el F1 global solo bajaba 0,22 pp, pero la detección media por familia de ataque caía 14,7 pp y los ataques no detectados subían un 77 %. Recon, Spoofing, Web y BruteForce se detectaban sobre todo gracias a ellas. Esa ablación ya no está en el notebook: esta fila es el único registro. **E2_02 actual (balanceo por clase):** `iat` es la 1.ª feature del ranking SHAP (37,6 %) y la 2.ª por ganancia (22,3 %); `number` es la 4.ª por SHAP y la 7.ª por ganancia. Las dos entran en las 16 seleccionadas. `weight` (16.ª por SHAP, 21.ª por ganancia) queda fuera. El efecto de `iat` no es monótono: sus valores intermedios empujan con fuerza hacia ataque. Falta repetir la ablación con el MLP, sobre el holdout y por familia (Etapa 3). |
| D-15 (nuevo) | 🟡 Documentado | El F1 global esconde a las familias minoritarias. Con muestreo proporcional, E2_02 tenía F1 = 0,997, pero 808 de los 809 ataques no detectados eran de Recon, Spoofing, Web o BruteForce (detección del 46 % al 75 %). **Con el balanceo por clase** (E2_02 actual, test) esas familias pesan lo mismo que las demás y su detección sube al 84–89 %. A cambio, el FPR sube a 1,15 % y el F1 queda en 0,978. Siguen concentrando 4.770 de los 4.773 ataques no detectados. E2_02 mide la detección media por familia en la curva de *k* y en la comparación en test. E3_01 compara sus finalistas con la detección por familia en validación (`comun/metricas.py`, `recall_macro_familias`). E3_02 elige la pérdida por la detección media por familia con una FPR fija, y reporta el acierto por familia y por clase (`acierto_por_clase`, nuevo en `comun/metricas.py`) en validación, test y holdout. E4_01 registra la FPR y la detección por familia en sus celdas de test y del holdout, medidas con los bloques de D-20. La Etapa 5 no registra % de error en el cuadro (sus columnas son recursos y tiempo); E5_01 compara el firmware con el punto fijo fila por fila (D-03). **Falta** el desglose en la FPGA: `holdout_fpga` se registró solo con las muestras (D-25). |
| E-08 (nuevo) | ✅ Resuelto | Con `n_estimators=500` y `learning_rate=0.1`, todos los proxies de E2_02 llegaban al tope de árboles, así que el early stopping no actuaba. El proxy con 32 features necesita 1.603 árboles. Cortado en 500, perdía 1,0 pp de detección media por familia en validación (0,914 frente a 0,924). El tope pasó a 3.000 y el notebook avisa si un modelo lo alcanza. En la curva, los modelos usan de 111 a 2.423 árboles. |
| D-17 (nuevo) | ✅ Resuelto | E2_02 elegía *k* con un criterio automático de tolerancias (F1, FPR y detección por familia) sobre el orden SHAP, y fijaba de antemano una opción *k* = 15. **Ahora** las features se agregan en orden de **ganancia total** de XGBoost, la curva de validación (*k* = 1…32) muestra cómo mejora el proxy, y test compara *k* = 3, 7, 10, 16 y 32. La decisión está en §8: las **16 de mayor ganancia** (99,1 % de la ganancia), que en test rinden como las 32 (+0,044 pp de F1, +0,018 pp de FPR, +0,22 pp de detección por familia). En validación, desde *k* = 14 ya rinde como con las 32. SHAP queda para la dirección del efecto y la explicación por fila. `artifacts/E2_02/seleccion_features.json`: `k_elegido` = 16 y `features_seleccionadas`; ya no tiene `k_opcion` ni `features_k_opcion`. |
| D-16 (nuevo) | 🟡 Documentado | E2_01 §7.5 compara cinco transformaciones (sin transformar, recorte p99.9, `log1p`, `log1p` + recorte p0.1–p99.9 y Yeo-Johnson + recorte) con normalización estándar y robusta, y verifica la cuantización también en la cola alta. **Recomendación (JSON de E2_01):** `log1p` + recorte con normalización robusta → `ap_fixed<14,7>` sin `iat`, o `ap_fixed<17,10>` con `iat` sin logaritmo (estándar: `<16,5>` y `<18,5>`). Yeo-Johnson queda descartada: sus λ negativos aplastan la cola de 8–17 features. **E3_01:** `comun/preprocesamiento.py` implementa A–D × estándar/robusta con las mismas definiciones, ajustadas solo sobre train. E3_01 hace un NAS completo con cuatro opciones: A·estándar, A·robusta, D·estándar y D·robusta (decisión del usuario, 2026-11-22: `iat` no se trata aparte). **Con los parámetros de train y las 16 features de E2_02, `iat` deja de ser la feature cara.** El 50 % de benigno ensancha su IQR en escala log, y su z queda en [−0,96; 0,04] con D·robusta. Formatos de entrada con el criterio de E2_01 (≥ 100 pasos por IQR): D·robusta `<11,4>`, D·estándar `<13,5>`, A·estándar `<26,9>`, A·robusta `<25,18>` (en `rate`, \|z\| llega a 110.000). Con D, el holdout cuantizado en `<16,5>` y en `<14,7>` no satura en ninguna feature: esos formatos de E2_01 sobran 3 bits. Los anchos de bits se comparan al cuantizar (QAT / hls4ml), no en el NAS, que entrena en coma flotante. |
| D-09 | ✅ Resuelto (2026-12-10) | `comun/preprocesamiento.py` guarda los parámetros del preprocesamiento como dict JSON (`a_dict` / `desde_dict`). E3_01 los escribe en `artifacts/E3_01/arquitectura_nas.json` para cada opción y comprueba que, reconstruidos desde el JSON, transforman exactamente igual. E3_02 los carga de ese JSON con `desde_dict` (no reajusta nada) y los copia junto a cada modelo en `artifacts/E3_02/modelo_flotante.json`, donde comprueba que modelo + preprocesamiento reconstruidos predicen igual. E4_01 los carga de `modelo_flotante.json` y los copia junto a cada modelo comprimido en `artifacts/E4_01/modelo_comprimido.json`, donde también comprueba que se reconstruyen y predicen igual. En la placa, `embebido/ids_overlay/ids_driver.py` los carga de `artifacts/E4_01/modelo_comprimido.json` y comprueba que es el JSON que usó E5_01 (`ids_driver_c.py` hereda esa carga); `host_sender.py` manda las features crudas y no preprocesa nada (D-24, D-25). |
| D-18 (nuevo) | ✅ Resuelto | El NAS de E3_04 (ahora `E3_01_NAS_binario.ipynb`) tenía estos problemas: volvía a particionar y balancear el dataset completo con 18 features escritas a mano; no fijaba semillas; ponía MLP y CNN en una sola búsqueda con la topología como hiperparámetro; usaba `val_auc` como objetivo, saturado en ~0,998 y aproximado con 200 umbrales; y elegía el ganador por un único trial. **E3_01 ahora:** un Hyperband por preprocesamiento y topología, con el mismo presupuesto (90 trials, ≤ 576 épocas) y objetivo `val_loss`. Solo compara configuraciones que llegaron a 30 épocas. Reentrena 3 finalistas por búsqueda con 3 semillas y mide el costo en FPGA (pesos y MACs). Es reanudable: estado en `models/nas/E3_01/`, con la huella de la configuración en el nombre de cada carpeta. **Ejecutado completo en el servidor** (CPU, 2026-11-23, ~5,5 h: 720 trials y 72 entrenamientos de finalistas). §7.1 y §7.2 ya tienen las conclusiones y la decisión explícita (`ELECCION`, con la arquitectura esperada de cada finalista como comprobación). **Decisión (usuario, 2026-11-24):** una misma red para los cuatro preprocesamientos, D32 → D32+BN → D32 (lr 0,01; 2.689 pesos, 2.592 MACs). Es la única finalista en las cuatro búsquedas, y así la comparación entre preprocesamientos no depende de la arquitectura. Solo A · robusta pierde con ella: 0,0042 de logloss frente a su mejor finalista, sin que cambie el orden entre preprocesamientos. Al volver a ejecutar en el servidor (2026-11-24), el notebook recargó la caché sin entrenar nada. Las 8 búsquedas, los trials, los finalistas y las métricas son idénticos a los de la primera corrida; solo cambia el orden de los trials en el JSON, porque al recargar keras-tuner los recorre en el orden de las carpetas. Con la red común se volvió a ejecutar en el servidor (2026-11-24, solo caché): `artifacts/E3_01/arquitectura_nas.json` tiene D32 → D32+BN → D32 en los cuatro preprocesamientos, con `decision_provisional: false`. **Limitaciones conocidas:** (1) la huella de las carpetas incluye los parámetros del preprocesamiento en coma flotante; en otra máquina, `log1p` y los cuantiles difieren en los últimos bits, así que la caché solo se reutiliza en el servidor. Además, keras-tuner 1.4 (local) no lee el estado del oráculo que guarda la 1.3.5. En local se verificó con una copia de la caché, los parámetros del JSON del servidor y un parche de compatibilidad: 123 s, sin entrenar nada, y trials, finalistas y métricas idénticos a los del servidor; (2) la copia del servidor no tiene `.git`, y el `commit` del JSON queda en `null`. |
| D-19 (nuevo) | ✅ Resuelto | `E3_05`, `E3_05b`, `E3_05c` y `E3_05d` tenían estos problemas: entrenaban arquitecturas escritas a mano con 18 features, sobre `df_binary_balanced.feather`, reajustando un `StandardScaler`, sin semilla, eligiendo el umbral en test (D-07) y con métricas solo globales. **Ahora hay un solo notebook, `E3_02_entrenamiento_binario.ipynb`.** Para cada preprocesamiento entrena desde cero la `arquitectura_elegida` de E3_01, con su preprocesamiento del mismo JSON. Usa hasta 200 épocas, ReduceLROnPlateau, early stopping y restaura la mejor época. Compara tres pérdidas: entropía cruzada, ponderada (ataque × 2) y focal (γ = 2). Elige la pérdida en validación por la detección media por familia con FPR ≤ 0,5 % (`ELECCION_VARIANTE`), y el umbral también en validación (`UMBRAL`). Mide test y holdout con el protocolo de D-20 (muestras para el % de error; bloques para la FPR y el detalle por familia y por clase), y llena las celdas de punto flotante del cuadro de resultados. Es reanudable: cada red queda en `models/E3_02/` con la huella de su configuración. Como los parámetros del preprocesamiento se leen del JSON en lugar de reajustarse, la huella es la misma en cualquier máquina. Escribe `artifacts/E3_02/modelo_flotante.json`. **Verificado** en local (2026-11-24) con el JSON real de E3_01 y una submuestra (20.000 filas, 6 épocas), con todas las salidas fuera del repo: corre de punta a punta en 172 s. Antes, con un JSON ficticio, se comprobó que reutiliza las redes guardadas y que acepta decisiones fijadas a mano. El kernel del notebook es el del servidor (`ids-iot-train-linux`). **Ejecutado en el servidor** (2026-11-25): 12 redes en 25,8 min. **Decisiones del usuario (2026-11-25):** entropía cruzada y umbral 0,5 (logit 0) con los cuatro preprocesamientos (`ELECCION_VARIANTE`, `UMBRAL` = `"referencia"`); la focal ganaba en D · estándar por 0,19 puntos con FPR 0,5 %, pero la entropía cruzada da menor % de error y probabilidades calibradas. La tabla de §5 suma el % de error de validación con los dos umbrales. Conclusiones y decisiones escritas en §10.1 y §10.2, con números de una ejecución local que usa los modelos del servidor y reproduce sus huellas y sus mediciones. **Reejecutado en el servidor** (2026-11-25, solo carga las redes guardadas): sin errores ni decisiones provisionales; las salidas, las figuras, `modelo_flotante.json` y el cuadro tienen la entropía cruzada y el umbral 0,5 en los cuatro preprocesamientos, y sus mediciones de test y del holdout coinciden exactamente con las de la ejecución local. E3_05/05b/05c/05d ya se borraron del directorio de trabajo. |
| D-20 (nuevo) | 🟡 Parcial | **Cada notebook medía el error a su manera:** una sola pasada, sobre conjuntos distintos (test interno, holdout con o sin limpieza, D-08) y con métricas distintas. Los números de coma flotante, punto fijo y FPGA no eran comparables entre sí. **Ahora hay un protocolo único y un cuadro de resultados (prioridad del usuario, 2026-11-24).** `notebooks/comun/evaluacion.py` toma de la partición 10 muestras aleatorias de 20.000 filas, **disjuntas**: 200.000 filas distintas, ninguna en dos muestras (pedido del usuario, 2026-11-24). Cada muestra tiene una cuota de cada clase proporcional a la partición (método del mayor resto), así que conserva su composición: 10.000 filas benignas en test y 470 en el holdout. La semilla es fija. Con las muestras se miden el % de error del cuadro, la FNR y la ROC-AUC, con media ± desviación. En el holdout, cada muestra trae solo 470 filas benignas y 1 o 2 de las clases más chicas: no alcanza para la FPR ni para el acierto por clase. Para eso, `bloques()` reparte **toda** la partición en 10 bloques disjuntos: cada clase se divide al azar en 10 partes casi iguales. Los bloques tienen unas 29.650 filas en test (14.800 benignas) y 466.900 en el holdout (11.000 benignas). Con ellos se miden la FPR y el acierto por familia y por clase, también como media ± desviación; los errores por clase se suman sobre los 10 bloques (decisión del usuario, 2026-11-24). Las muestras y los bloques dependen solo de la semilla y de la partición: la repetición *k* usa las mismas filas para todos los modelos. Verificado sobre las particiones reales: 10 × 20.000 filas distintas en test y holdout, con las 34 clases, y bloques que cubren cada partición entera, con tamaños que difieren en a lo sumo 6 filas. Las muestras dependen solo de la semilla y de la partición, así que todos los modelos se miden sobre las mismas filas; `huella_muestras` lo comprueba. `notebooks/comun/cuadro.py` mantiene `artifacts/cuadro_resultados.json`, con las mismas filas (4 preprocesamientos) y columnas que el cuadro de la memoria: % de error en «Testeo en train» (la partición test) y «Testeo con holdout» (flotante, punto fijo, FPGA), recursos y tiempo (Vitis, Vivado, FPGA real). Cada notebook registra solo sus celdas, con el modelo (sha256), el umbral y las huellas de las muestras y de los bloques. **FPR y detección por familia (pedido del usuario, 2026-11-25):** el % de error del holdout casi no se mueve con las falsas alarmas ni con las familias difíciles, porque el 95,8 % de sus filas son DDoS, DoS o Mirai. Por eso, cada celda de % de error guarda también la FPR y la detección de cada familia de ataque del mismo modelo, medidas con los bloques. Se escriben con `registrar_medicion(opcion, columna, muestras=…, bloques=…)`, que toma las dos salidas de `evaluacion.medir`, y se muestran con `tabla_fpr()`, `tabla_deteccion()` y `tabla_familias(columna)`, con las mismas filas que el cuadro. E3_02 llena las 8 celdas de punto flotante, con su FPR y su detección por familia (registradas en el servidor el 2026-11-25). E4_01 registra `test_punto_fijo` y `holdout_punto_fijo` con las muestras y los bloques; `registrar_ip_vitis.py` y `registrar_overlay_vivado.py` registran los recursos y el tiempo de Vitis y de Vivado; E6_01 registra `holdout_fpga` (con las mismas muestras, huella `0e1f1ff9e1c98531`), `tiempo_fpga` y `recursos_fpga`. Las 44 celdas del cuadro están llenas. **Falta:** la FPR y la detección por familia de `holdout_fpga`, que necesitan los bloques (D-25). |
| D-21 (nuevo) | ✅ Resuelto (2026-12-02) | **La Etapa 4 (E4_07a/a_corregido/b/c/d)** tenía los problemas de la Etapa 3 anterior: 18 features escritas a mano, `df_binary_balanced.feather` repartido otra vez con `train_test_split`, un `StandardScaler` reajustado (D-09), rutas `Z:/` (D-02), sin semilla (D-04), copias de `focal_loss` (D-06), el maestro de `models/mlp_v2/` (no el de E3_02) y métricas solo globales con umbral 0,5 sobre test. **Ahora hay un solo notebook, `E4_01_compresion_destilacion.ipynb`** (2026-11-25). El maestro de cada preprocesamiento es su modelo de E3_02 (sha256 verificado), con su preprocesamiento y su umbral leídos de `modelo_flotante.json`; sus logits sobre train y validación se calculan una vez. La destilación (Hinton) se combina con QAT en QKeras y poda con `tfmot`, y cada paso se entrena también solo con las etiquetas (α = 1). Pasos: calibración de T y α (red de 8 neuronas, coma flotante), ancho (32/16/8/4), bits (12/10/8/6/4, entrada en el formato de E3_01; referencia: cuantizar sin reentrenar a 16/12/8/6/4) y poda (50/75 %). Criterio de «sin pérdida», en validación completa y frente al maestro: +0,10 puntos de % de error y −0,5 de detección media por familia como máximo (del orden de la variación entre semillas de E3_01). Ancho, bits y poda se eligen una vez para los cuatro preprocesamientos; cada decisión es explícita (`ELECCION_*`) y provisional mientras valga `None`. El costo se cuenta sobre los pesos ya cuantizados: pesos ≠ 0, MACs, memoria y BOPs. Test y holdout se miden con el protocolo de D-20 (maestro, comprimido, alternativa y maestro cuantizado sin reentrenar), y el maestro debe reproducir las repeticiones de E3_02. Llena `test_punto_fijo` y `holdout_punto_fijo` del cuadro. Es reanudable (`models/E4_01/`, huella por configuración). **Decisión de diseño (piloto local, 2026-11-25, D · robusta, 300 k filas, 20 épocas, red de 32):** los estudiantes cuantizados se entrenan **desde cero**. Cuantizar el maestro sin reentrenar a 6 bits da 21,8 % de error en validación, y ajustarlo con QAT partiendo de él, 5,43 %; desde cero con rangos fijos, 4,94 % (con destilación) frente a 4,75 % del mismo estudiante en coma flotante con el mismo presupuesto. A 4 bits, los pesos en [−1, 1) dieron 5,31 % frente a 6,25 % con [−2, 2). La destilación bajó el error en coma flotante (4,75 % frente a 5,02 %) y a 6 bits (4,94 % frente a 5,01 %). **Verificado en local** (2026-11-25, `ids-iot-dev`, TF 2.14) con una submuestra (20.000 filas, 3 épocas) y todas las salidas fuera del repo: corre de punta a punta en ~9 min (pico de 2,9 GB). Al volver a ejecutarlo reutiliza todos los estudiantes guardados (88 s), y con las decisiones fijadas a mano (`ELECCION_*`) entrena solo lo que falta. **Ejecutado en el servidor** (2026-11-26, 88 estudiantes, 3,5 h de entrenamiento), con las cinco decisiones provisionales: ancho 32 (con 16 neuronas ya se pierden entre +0,51 y +0,77 puntos de error), 8 bits (ninguna opción de 8/6/4 cumplía con los cuatro; a 8 bits solo D · estándar), sin poda (el 50 % pierde con los cuatro) y con destilación (por 0,03 puntos de Δ error medio). La destilación no mejora a los estudiantes cuantizados: frente a entrenar solo con las etiquetas, la diferencia media es +0,003 puntos de error. El maestro cuantizado a 12 bits sin reentrenar sí cumple con los cuatro, y la QAT no se había probado entre 8 y 12 bits, así que se agregaron 10 y 12 a `BITS`; los estudiantes ya entrenados conservan su huella. **Segunda ejecución** (2026-11-26): ni con 12 bits la QAT quedaba sin pérdida con los cuatro (Δ error en validación +0,135 / +0,355 / +0,034 / +0,178), y la pérdida casi no cambiaba entre 12 y 8 bits. Causa: el rango fijo de los pesos, [−2, 2): entre el 5 y el 14 % de los pesos de cada capa quedaban en el borde (los del maestro llegan a ±70). **Pilotos en el servidor** (2026-11-29 y 2026-12-01, el mismo estudiante y la misma receta, datos completos): el control con [−2, 2) reproduce el notebook; con pesos en ±16, a 12 bits el Δ error queda en −0,019 / +0,058 / −0,014 / +0,150, y a 10 bits en +0,018 / +0,102 / −0,055 / +0,122, con la detección a menos de 0,5 puntos del maestro. A 8 bits no alcanza con ampliar los pesos (A · robusta +0,88 con ±8): ahí limitan las activaciones en [0, 16). Desde entonces `ENTEROS_PESOS` = {12: 4, 10: 4, 8: 3, 6: 1, 4: 0}: hasta ±16, dejando al menos 4 bits fraccionarios. **Decisión del usuario (2026-12-01):** el modelo comprimido es el de 10 bits con pesos en ±16 (D32 → D32+BN → D32, sin poda, con destilación T = 1, α = 0,5), y se acepta que A · robusta y D · robusta queden en el borde de la tolerancia; las cinco `ELECCION_*` quedan fijadas. Es el modelo que usa E5_01 (hls4ml). **Tercera ejecución en el servidor** (JSON del 2026-12-01, 104 estudiantes, 4,3 h de entrenamiento), sin decisiones provisionales. Modelo comprimido de 10 bits en validación: Δ error −0,001 / +0,321 / +0,007 / +0,113 y Δ detección −0,70 / +1,13 / −0,42 / −0,25 (solo D · estándar cumple el criterio; A · robusta, con la FPR de 2,31 % a 3,21 %). En test: 4,652 → 4,673, 4,355 → 4,678, 4,219 → 4,221 y 4,167 → 4,287 %; en el holdout, los cuatro a menos de 0,015 puntos del maestro. Memoria de pesos 86 → 26,4–26,6 kbit (3,3×) y BOPs entre 7 y 9 veces menos. A 12 bits, el estudiante cumple con tres y A · robusta queda en el límite (detección −0,503), igual que el maestro cuantizado a 12 bits sin reentrenar, que cumple con los cuatro. La destilación da menos error en 28 de 36 pares (diferencias menores que la variación entre semillas). §12.1 y §12.2 escritos con estos números sobre el notebook ejecutado (sin volver a ejecutarlo). Celdas `test_punto_fijo` y `holdout_punto_fijo` del cuadro registradas. E4_07a/a_corregido/b/c/d están en `historico/notebooks/Etapa_4/` (2026-12-10). |
| D-22 (nuevo) | ✅ Resuelto (2026-12-02): E5_01 ejecutado en el servidor, firmware comprobado con los cuatro modelos | E5_01 (2026-11-26) fija explícitamente todos los tipos que no fija QKeras. Los bits enteros salen de la cota del peor caso de cada señal, y el notebook comprueba en `defines.h` y `parameters.h` que hls4ml emitió los tipos pedidos. **Los pesos del maestro de E3_02 no caben en la precisión por defecto de hls4ml.** Con lr 0,01 y sin regularización, los pesos de la primera densa llegan a ±44 (D · robusta) y ±69 (A · estándar), los de las demás a ±18–26, y las activaciones a cientos (capa 3 de D · robusta: hasta 194). `ap_fixed<16,6>` cubre ±32: sintetizar el modelo en coma flotante con ese valor por defecto desborda. Por eso E4_01 entrena los estudiantes cuantizados desde cero, con los rangos de cada cuantizador fijados de antemano, y los bits enteros de cada capa quedan en el modelo de QKeras. Al sintetizar, la precisión de cada capa tiene que salir de esos cuantizadores (`granularity='name'`), y la del acumulador y de BatchNormalization se tiene que comprobar comparando la simulación en C con la salida de QKeras (D-03). |
| D-03 | ✅ Resuelto (2026-12-02): E5_01 ejecutado en el servidor con las decisiones fijadas | `notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb` (2026-11-26) reemplaza a `E5_05a_HLS4ML.ipynb`, que está en `historico/notebooks/Etapa_5/`. Cada configuración candidata se compila y se simula en C sobre validación completa, y sus veredictos se comparan fila por fila con los de QKeras. Una configuración es "fiel" si a lo sumo el 0,01 % de las filas cambia de veredicto. El firmware final se verifica en test y en el holdout con el protocolo del cuadro, y con cosimulación C/RTL. Adaptado el 2026-12-02 a los modelos finales de E4_01 (10 bits, pesos `ap_fixed<10,5>` hasta ±16, ReLU `ap_ufixed<10,5>`): la cota del peor caso da 10 bits enteros al logit y de 10 a 25 a los acumuladores. Pasó la prueba de humo local completa, con test y holdout; falta la ejecución con hls4ml 0.7.1, g++ y Vitis HLS reales. **Primera ejecución en el servidor** (2026-12-02): las tres búsquedas terminaron (36 síntesis C) y la ejecución se cortó al cosimular el proyecto final, porque `run_sim.tcl` de Vitis HLS llama a `zip` y Debian 13 no lo trae (`sudo apt install zip`). La cosimulación de A · estándar sí terminó y dio los mismos logits que la simulación C. La regla de fidelidad quedó en el piso del ruido: con F exacta ya cambian de veredicto 26–39 filas. **Reestructurado** (2026-12-02, a pedido del usuario): el notebook solo arma los cuatro proyectos (firmware, banco de pruebas de 1.000 filas, `WEIGHTS_DIR`). La simulación C, la síntesis y la cosimulación se hacen en la interfaz gráfica de Vitis HLS, y de ahí se pasa a Vivado. Las celdas del cuadro salen de la síntesis C de la configuración finalista en la búsqueda 3, y el notebook comprueba que el firmware del proyecto es el mismo que se sintetizó. **Requisito funcional:** menos del 70 % de cada recurso del xc7z020, con 5 puntos de tolerancia. Se prefiere Resource; Latency se sintetiza para mostrar que no entra (699–793 % de LUT con cualquier R). Con Resource y el mismo R en todas las capas, ninguna opción cumple con los cuatro modelos: R = 16 usa 77–81 % de LUT, y con R = 32 y 64 los modelos A no cumplen el reloj (10,2 y 11,5 ns estimados), porque cuando R > n_in el acumulador de 37 bits de la primera densa pasa por un multiplexor. Se agregó el candidato R = n_in (16 en la primera densa, 32 en las demás). **Ejecución completa en el servidor** (2026-12-02): R = n_in es la única implementación que cumple el requisito, con 58–62 % de LUT, 44,5 % de DSP y 17,1 % de BRAM. Cumple el reloj (8,70 ns estimados). Con F exacta y W_bn = 18 cambian de veredicto 26–39 filas de validación, sin mover el % de error; los modelos A pasan la tolerancia del 0,01 % por 0,0005 y 0,0032 puntos. En test y en el holdout, el firmware da el mismo % de error que el punto fijo de E4_01 (diferencias de 0,005 puntos o menos). **Decisiones fijadas** (2026-12-02, a pedido del usuario): F exacta, W_bn = 18 y Resource con R = n_in. §11.1 y §11.2 se escribieron sobre el notebook ejecutado. **Segunda ejecución en el servidor** (2026-12-02), con las decisiones fijadas: los mismos números, y el cuadro y el JSON ya no las marcan como provisionales. **IP en Vitis HLS** (2026-12-06, el usuario, en la interfaz gráfica del servidor): los cuatro `vitis/ids_axi/ids_axi_prj_<modelo>` pasan la simulación C, la síntesis C, la cosimulación y la exportación (59,4–63,3 % de LUT, 8,702 ns). Las celdas `recursos_vitis` y `tiempo_vitis` salen del IP completo, `ids_axi` más `myproject`, y las registra `notebooks/Etapa_5/registrar_ip_vitis.py`. Los recursos son los de la síntesis C del IP: 59,4–63,3 % de LUT, 11,7–14,5 % de FF, 44,5 % de DSP y 17,1 % de BRAM_18K. El tiempo sale de la cosimulación: 2,23–2,27 µs por paquete solo y 1,89–1,93 µs por paquete en lotes de 1.000, a 100 MHz. En un lote, cada paquete tarda la suma de las latencias de las capas, que con `io_stream` trabajan una detrás de otra, más 32 ciclos del envoltorio. E5_01 ya no escribe en el cuadro: su §11 escribe el JSON y las conclusiones. La celda que registraba el cuadro se borró, y la salida de la que escribe el JSON se vació; se regenera con la próxima ejecución en el servidor. |
| D-23 (nuevo) | ✅ Resuelto (2026-12-02): E5_01 ejecutado en el servidor, firmware comprobado con los cuatro modelos | **El firmware de E5_05a dejaba la BatchNorm y las salidas de las densas en `ap_fixed<16,6>` con `AP_WRAP`.** En hls4ml 0.7.1, `config_from_keras_model(granularity='name')` llena cada campo de cada capa con `default_precision` (`fixed<16,6>`). Cambiar después `Model.Precision` no llega a esas entradas. Evidencia: en `historico/vitis/hls4ml/pynq_modelo_estudiante_destilado_qat_prj/firmware/defines.h`, `layer2_t`, `layer4_t`, `batch_normalization_scale_t` y los sesgos son `ap_fixed<16,6>`. `regenerate_firmware.py` (ahora en `historico/vitis/ids_axi/scripts/`) tiene el mismo problema. E5_01 hace tres cosas: pasa un `default_precision` saturante, fija cada campo de cada capa y falla si el firmware emitido no es el pedido. Entre los campos fijados están las activaciones `<densa>_linear`, que hls4ml solo elimina si su tipo coincide con el de la densa. Además, `convert_from_keras_model(board=...)` da `TypeError` en 0.7.1: la placa queda fijada por su número de parte. |
| D-24 (nuevo) | 🟡 Parcial (2026-12-07): los cuatro IP pasan csim, csynth, cosim y exportación en Vitis (2026-12-06); los cuatro overlays cumplen temporización en Vivado (2026-12-07); falta `build_overlay.tcl` ejecutado entero; la placa ya se midió (E6_01, D-25) | **El envoltorio AXI y el software de la placa suponían el modelo anterior:** `build_ip.tcl` apuntaba por defecto a `pynq_modelo_estudiante_destilado_qat_prj` (`HLS4ML_FIRMWARE`), el banco de pruebas armaba 18 features con umbral 0,5 y solo comprobaba la estructura, y `ids_driver.py` usaba 18 features con `StandardScaler`, entrada `<16,6>` y un umbral sobre una sigmoide. Los modelos de E4_01 reciben 16 features preprocesadas y devuelven el logit, con umbral en 0. **Ahora hay un IP por modelo** (decisión del usuario: el envoltorio `vitis/ids_axi`): `ids_axi.cpp` + el `firmware/` de `vitis/hls4ml/<modelo>_prj/`. **`build_ip.tcl`:** `IDS_MODELO` obligatorio (`A_estandar`, `A_robusta`, `D_estandar`, `D_robusta`, sin valor por defecto), proyecto `ids_axi_prj_<modelo>`, IP en `ip/<modelo>/` (con su `component.xml`; si la exportación deja solo el `.zip`, copia `solution1/impl/ip`), banco de pruebas con la carpeta `tb_data` de E5_01, etapas por variables (`IDS_CSIM`, `IDS_SYNTH`, `IDS_COSIM`, `IDS_EXPORT`, `IDS_VSYNTH`), sin `-D`: comprueba que el `WEIGHTS_DIR` que escribió E5_01 existe en la máquina y se detiene si falta y hay csim o cosim. **Banco de pruebas (`ids_axi_tb.cpp`):** lee las 1.000 filas de `tb_data` (z y logit de QKeras), convierte cada feature a `feature_t` como `myproject_test.cpp` de hls4ml, la empaqueta en palabras de 32 bits y llama a `ids_axi` con umbral 0. Comprueba palabras, `TLAST`, bits altos en 0, veredicto = (logit ≥ umbral), logit de `ids_axi` = logit de `myproject` bit a bit, veredictos distintos de QKeras (tolerancia 2 de 1.000; E5_01 midió 0,008–0,022 % en test) y LEDs (lote, fila benigna, fila de ataque, transferencia vacía). La ruta relativa `tb_data/` funciona también en la GUI, porque Vitis copia la carpeta al directorio de simulación. **`ids_axi.cpp/.h`:** solo comentarios (16 features, logit, `threshold_raw` = `ceil(t·2⁶)`); el código no cambia. `score >= threshold` con umbral 0 es la regla de E4_01/E5_01: `AP_TRN` redondea hacia −∞ y no cambia el signo. **Driver (`embebido/ids_overlay/ids_driver.py`, numpy + pynq):** `--modelo` elige el overlay `ids_<modelo>.bit/.hwh` (de la misma carpeta, o `--bitfile`), el preprocesamiento de `artifacts/E4_01/modelo_comprimido.json` y el `input_t` de `artifacts/E5_01/sintesis_hls4ml.json` (comprueba que el JSON de E4_01 es el que usó E5_01, por sha256). Cuantiza con `AP_RND_CONV` (`rint`) y `AP_SAT`, empaqueta W bits en complemento a dos, devuelve logit (int16 / 2⁶) y veredicto, y parte los lotes según el ancho del registro de longitud del DMA. `ids_server.py` toma `--modelo`; `host_sender.py` manda las 16 features crudas de `data/particiones/test.feather`. `build_overlay.tcl` arma un overlay por modelo (`IDS_MODELO`, `ip/<modelo>`, `ids_<modelo>.bit/.hwh`, DMA con 23 bits de longitud). `regenerate_firmware.py` queda marcado obsoleto (D-23) y sale con error (ahora en `historico/vitis/ids_axi/scripts/`). Guía actualizada: `notebooks/Etapa_5/docs/ip_core_vitis_y_overlay_pynq.md` (comandos del servidor y pasos en la GUI). **Verificado en local** (2026-12-03, MSVC con los `ap_types` de hls4ml 0.7.1, salidas fuera del repo): el banco de pruebas da `PASA` con los cuatro firmware, con 0 de 1.000 veredictos distintos de QKeras y el logit de `ids_axi` igual al de `myproject` en las 1.000 filas (|Δ logit| máx. 0,568 / 0,217 / 0,406 / 0,217). El empaquetado del driver da los mismos bits que el banco de pruebas (16.000 palabras por modelo); su preprocesamiento reproduce el z de `tb_data` bit a bit desde las filas crudas y el de `comun.preprocesamiento` en toda la partición de test (4.744.288 valores), sin saturaciones. Driver + servidor + `host_sender` por TCP con un `pynq` simulado: exactitud 0,951 (A · estándar) y 0,953 (D · robusta) en esas filas. `build_ip.tcl` probado con los comandos de Vitis reemplazados. **Vivado (2026-12-07):** el overlay de `A_estandar`, hecho por GUI, no cumple con la estrategia por defecto (WNS −0,014 ns, un camino en la BatchNorm) y cumple con `Performance_ExplorePostRoutePhysOpt` (WNS +0,059 ns, WHS +0,050 ns), a 100 MHz. Esa estrategia queda para los cuatro (guía B.12). `build_overlay.tcl` reescrito con las órdenes del journal de esa construcción: la segunda conexión a HP0 va sobre `axi_dma_0/M_AXI_S2MM` con `/axi_mem_intercon`, el proyecto es `vivado_<modelo>/vivado_<modelo>.xpr`, no pisa un proyecto existente sin `IDS_SOBRESCRIBIR=1` y no copia el bitstream si el WNS o el WHS es negativo. Probado con las órdenes de Vivado reemplazadas. **Vivado, los cuatro overlays (2026-12-07):** cumplen temporización a 100 MHz con esa estrategia (WNS +0,059 / +0,171 / +0,139 / +0,100 ns, WHS +0,050 / +0,012 / +0,023 / +0,011 ns); los `.bit` de `embebido/ids_overlay/` son los implementados (mismo sha256) y los `.hwh` traen los registros del IP y `C_SG_LENGTH_WIDTH` = 23. `notebooks/Etapa_5/registrar_overlay_vivado.py` registró en el cuadro `recursos_vivado` (el IP solo, post-route) y `tiempo_vivado` (ciclos de cosimulación × 10 ns). La medición en la placa está en D-25. `ids_axi_prj/`, los archivos sueltos de `ip/` y `vitis/hls4ml/pynq_modelo_estudiante_destilado_qat_prj/` (modelo anterior) están en `historico/vitis/` (2026-12-10). **Falta:** `build_overlay.tcl` ejecutado entero en el servidor. |
| D-25 (nuevo) | 🟡 Parcial (2026-12-09): E6_01 corrido en la placa con los cuatro overlays a 100 MHz y el contador de ciclos del PL; falta la FPR y la detección por familia | **No había forma de medir la FPGA con el protocolo de D-20:** `host_sender.py` manda filas al azar de test, mide la exactitud en una sola pasada y no reparte el tiempo. **Ahora** `notebooks/Etapa_6/E6_01_prueba_holdout_fpga.ipynb` manda a cada uno de los cuatro overlays las 10 muestras disjuntas de 20.000 filas del holdout (huella `0e1f1ff9e1c98531`, la de E3_02 y E4_01). Cada paquete va como lo entregaría el sensor: las 32 features de la partición, crudas, en float32 (pedido del usuario, 2026-12-08: escenario más realista), y el driver de la placa elige las 16 del modelo. Dos modos: **lote** (una petición y una transferencia DMA por muestra: % de error y tiempo por paquete) y **paquete a paquete** (las primeras 1.000 filas de cada muestra, una por petición: latencia; sus veredictos tienen que ser los del lote). El tiempo se reparte en seis tramos que suman el total medido en el PC: red PC → PS, selección + preprocesamiento en el ARM (la selección se informa aparte), PS → PL, PL → PS, driver y respuesta, red PS → PC, con los relojes del PC y de la placa sincronizados como en NTP (incertidumbre = RTT/2; la suma de los dos tramos de red no depende de eso). El tramo PS → PL incluye la inferencia, porque el IP consume el stream con contrapresión: el tiempo del PL solo no se separa desde el ARM (la cosimulación da 2,23–2,27 µs por paquete; desde el ARM, los canales MM2S + S2MM de un paquete solo tardan unos 700 µs). Por eso cada overlay lleva un contador de ciclos en el PL (`vivado/ids_overlay/rtl/contador_latencia.v`, con su banco de pruebas, y un AXI GPIO `axi_gpio_0`; guía de la Etapa 5, B.13): los streams lo atraviesan por cables, cuenta desde que el IP acepta la primera palabra hasta que el DMA acepta el último resultado, y el driver lo lee después de cada transferencia, con un número de medidas para comprobar que la lectura es de esa transferencia. **`ids_driver.py`:** lee de `artifacts/E2_02/seleccion_features.json` (`particiones.columnas` sin `label`) las 32 columnas que llegan y su orden, comprueba que es la selección que registra E5_01 (commit y fecha) y elige las 16 features por nombre (`seleccionar`, `codificar_seleccion`); cronometra cinco etapas del DMA (`ETAPAS_DMA`: carga, control, ps_a_pl, pl_a_ps, descarga), reserva los búferes contiguos una vez por tamaño, toma los registros y el ancho del DMA del `.hwh` y expone `info()` (sha256 del overlay y de los JSON, relojes, versiones). **`ids_server.py`, protocolo 4:** lotes de 32 `float32` por paquete, `PING`, `INFO` (con `columnas_entrada`), `MODELO` (cambia de overlay sin reiniciar) y `LOTE_MEDIDO` (palabras + marcas de tiempo, con `t_seleccionado`, y los campos del contador: `ciclos_pl`, `ciclos_pl_primero`, `medidas_pl`). `host_sender.py` pide el orden de las columnas con `INFO` y manda las 32 de su captura. **Celdas del cuadro:** `holdout_fpga` (con `registrar_medicion(..., bloques=None)`, sin FPR ni familias), `tiempo_fpga` (por paquete, como Vitis y Vivado: los ciclos del contador para un paquete solo, en µs, media ± desviación de las 10 repeticiones; el texto agrega el rango de ciclos, el lote y el DMA medido desde el ARM; una tabla los compara con los ciclos de la cosimulación) y `recursos_fpga` (el overlay entero, de `report_utilization -hierarchical`, con el sha256 del `.bit` que cargó la placa). Nuevo `notebooks/comun/informes_vivado.py`, que lee los informes de Vivado. El notebook registra un modelo solo si el sha256 del overlay de la placa es el de `embebido/` y el implementado, paquete a paquete = lote, no hay saturados y la diferencia con el punto fijo de E4_01 es de a lo sumo 3 filas por repetición. **Verificado en local** (2026-12-08, salidas fuera del repo): la selección del driver da en todo el holdout y en los cuatro modelos las mismas palabras que tomar las 16 por nombre; con un `pynq` simulado que lee los `.hwh` reales y responde con una regla determinista, las 40 transferencias coinciden palabra por palabra con la regla aplicada a las muestras, el % de error registrado coincide con el recalculado aparte, con la tolerancia real un modelo que no reproduce el punto fijo no se registra, y un servidor del protocolo anterior da un mensaje claro en 10 s; `host_sender.py` e `ids_driver.py --modelo` funcionan contra el simulado. **Medido en la placa** (2026-12-09, los cuatro overlays reconstruidos con el contador): la FPGA reproduce el punto fijo de E4_01 (a lo sumo 1 fila distinta por repetición, paquete a paquete = lote, sin saturados); el contador midió las 10.010 transferencias de cada modelo; un paquete solo tarda II − 1 ciclos (192, 192, 188 y 190) en el 99,8 % de los paquetes y 27 ciclos más en el resto; un lote de 20.000 filas tarda exactamente 20.000 · II − 1 ciclos, con el II de la cosimulación (193, 193, 189 y 191). La cosimulación de un paquete solo da 223–227 ciclos porque cuenta además lo que hace el IP entre `ap_start` y la primera palabra y entre el último resultado y `ap_done` (35 ciclos en una llamada sin paquetes). Leer el contador desde Python queda en el tramo «PS: driver y respuesta». **Conclusiones** (§11, 2026-12-09): con la regla del usuario (el más preciso, con menos recursos y más rápido; si ninguno cumple las tres, el más rápido) gana **D · estándar**, el de menor tiempo del IP en el PL (188 ciclos): D · robusta es el más preciso y el de menos LUT y FF, y A · estándar el de menos DSP. Los modelos A preprocesan en el ARM 4,6 µs más rápido por paquete y el IP de D es 2–4 ciclos más rápido, así que en lote el sistema completo da 33.000 paquetes/s con A y 28.000 con D. La figura de tramos lleva el valor y la parte del total de cada tramo. **Falta:** la FPR y la detección por familia, que necesitan los 10 bloques (el holdout entero, 4,67 M filas). |
| D-26 (nuevo) | ✅ Resuelto (2026-12-10): versión en C medida en la placa con E6_02, conclusiones escritas. Superado por D-27: el preprocesamiento de `ids_prepro.c` quedó, sin cambios, dentro de `ids_c.c` | **El preprocesamiento del ARM en Python era el tramo más largo de un paquete suelto** (E6_01: 1,31–1,33 ms de 4,1–4,2 ms de PC a PC, casi todo costo fijo de Python y NumPy). Pedido del usuario (2026-12-09): una versión nueva en C, sin modificar la de Python. **Archivos nuevos en `embebido/ids_overlay/`:** `ids_prepro.c` (selección de las 16 features, recorte, `log1p` en C y D, normalización, paso a float32, `rint` y saturación a `input_t`, empaquetado; las mismas operaciones IEEE que NumPy y en el mismo orden, con la `libm` del sistema, sin `-ffast-math` ni FMA); `ids_driver_c.py` (`CodecIDSC`/`IDSAcceleratorC` heredan de `ids_driver.py` y solo cambian `seleccionar()` y `codificar_seleccion()`, llamadas con `ctypes`; los punteros se pasan sin `x.ctypes`, que es código Python: `byref(c_char.from_buffer(...))` y el `bytes` del socket; `--compilar` graba en la biblioteca el sha256 del `.c` y el driver no carga una de otro `.c`; `--verificar` compara con NumPy en filas sintéticas y mide los dos); `ids_server_c.py` (la clase `Servidor` de `ids_server.py` con ese driver, protocolo 4, puerto 9001, `INFO` con `preprocesamiento_arm` y el sha256 de la biblioteca y del `.c`). **Notebook nuevo** `notebooks/Etapa_6/E6_02_preprocesamiento_c.ipynb`: repite la medición de E6_01 con sus parámetros (leídos de su JSON) contra `ids_server_c.py`, exige el mismo overlay, los mismos JSON, el mismo software de la placa y el `ids_prepro.c` del repo, comprueba que las 210.000 palabras del IP por modelo son las de E6_01 bit a bit, y compara los seis tramos con los de E6_01 recalculados con la misma función; escribe `artifacts/E6_02/` y `figuras/Etapa_6/e6_02_numpy_vs_c.png` (borrada el 2026-12-10: la reemplaza la figura de D-27), sin tocar el cuadro. Guía de la Etapa 5, C.7. **Verificado en el PC** (MSVC, 2026-12-09, salidas fuera del repo): el C da las mismas palabras y saturaciones que `CodecIDS` en el holdout entero (4.668.658 filas) con los cuatro modelos, y en las filas sintéticas de `--verificar`; con un `pynq` simulado que responde las palabras reales de E6_01 según las palabras de entrada, E6_02 corre entero contra `ids_server_c.py` y da 200.000/200.000 y 10.000/10.000 palabras iguales en los cuatro modelos. En el PC, el camino del servidor para un paquete tarda ~4 µs en C frente a ~19–30 µs con NumPy; lo que queda es el costo de llamar al C desde Python. **Medido en la placa** (2026-12-10, biblioteca compilada en la placa con gcc 11.2.0): con los cuatro overlays, las 200.000 palabras del lote y las 10.000 de los paquetes sueltos son las de E6_01 bit a bit, sin saturados. Un paquete suelto: el preprocesamiento baja de 1,31–1,33 ms a 270–275 µs (4,8–4,9×; la selección no cambia, 160–164 µs, y el resto baja 10–11×), la placa de 2,83–2,87 a 1,80–1,84 ms (1,55–1,58×) y el total PC → PC de 4,12–4,20 a 2,85–2,97 ms (1,41–1,45×). De la mejora del total, 0,18–0,30 ms son de la red, que anduvo más rápido en esa sesión (RTT mediano 627–681 µs frente a 841–902 µs); con la red de E6_01 el total habría sido 1,32–1,34× menor. Con un paquete solo, el cálculo en C son unos 4,6 µs (A) u 8,5 µs (D); el resto de los 270 µs es el costo fijo de Python y `ctypes`. Ahora lo más largo en la placa es el DMA manejado desde Python con PYNQ: 1,14–1,17 ms, el 63–64 % del tiempo en la placa. En lote: preprocesar 3,2–3,3× más rápido en A y 2,3× en D (el `log1p` de la `libm` cuesta 3,9 µs por paquete en C y 4,6 en NumPy), y 1,5–1,6× más paquetes por segundo de PC a PC (A: 33.000 → 50.500–51.500; D: 28.100–28.200 → 42.100–42.400); la red de ida pasa a ser el 52–64 % del tiempo. Los tramos que corren el mismo código Python suman 13–30 µs más por paquete que en E6_01 (sesiones distintas; no se separó). El cuadro no cambia. Conclusiones en §9 de E6_02. |
| D-27 (nuevo) | ✅ Resuelto (2026-12-10): E6_02 medido en la placa con todo el camino en C, conclusiones escritas | **El camino de cada paquete en C, no solo el preprocesamiento.** Con el preprocesamiento en C (D-26), lo más largo en la placa pasó a ser el DMA manejado desde Python con PYNQ (1,14–1,17 ms de un paquete suelto). Pedido del usuario (2026-12-10): pasar también a C (1) el control del DMA, los registros del IP y el contador del PL, (2) el camino completo de una petición en una sola llamada y (3) el bucle del servidor, en E6_02; E6_01 queda como la versión en Python. **`embebido/ids_overlay/ids_c.c`** (reemplaza a `ids_prepro.c`; su preprocesamiento sigue igual): las palabras se escriben directamente en el búfer contiguo de entrada del DMA; la transferencia usa los mismos registros y el mismo orden que `IDSAccelerator._transferir` (n_packets, threshold_raw, AP_START, S2MM, MM2S, espera de Idle con los errores del DMASR y un límite de 2 s, lectura del contador fuera de las etapas) con las cinco etapas cronometradas igual; búferes de `pynq.allocate` sin caché, `DSB` y Cache Sync del L2C-310 (0xF8F02000 + 0x730, como `wmb()` de Linux; erratum 769419 del PL310) antes de lanzar el MM2S y `DSB` después del Idle del S2MM; reloj `CLOCK_MONOTONIC` (el de `time.perf_counter_ns`); el protocolo 4 sobre el descriptor que aceptó Python (`recv` con `MSG_WAITALL`, `send` con `MSG_NOSIGNAL`), `PING`, lotes y `LOTE_MEDIDO` en C, y vuelve a Python para `INFO`, `MODELO`, una operación desconocida o un lote sin overlay; envuelve el manejador de SIGINT de Python para que Ctrl+C se atienda aunque llegue mientras el C procesa. **`ids_driver_c.py`**: `IDSAcceleratorC` (carga el overlay con PYNQ, reserva los dos búferes del C, mapea el L2 si puede y arma `estructura_c()` con las direcciones de los registros y búferes), `MotorC` (envuelve el servidor de `ids_c.c`: `fijar`, `atender`, `inferir`), y `--verificar --modelo` (con root) compara el camino en C con el de `ids_driver.py` sobre el overlay. **`ids_server_c.py`**: `ServidorC` atiende cada conexión con `MotorC.atender`; INFO agrega `peticiones_arm`, `fuente_c`, `simulador_c`, `sincronizacion_l2` y `controlador_l2`; `--sin-l2` para comparar. **E6_02** regenerado sin salidas: la comparación es Python (E6_01) frente a C; exige `peticiones_arm = C`, la biblioteca de la placa (no la simulada) y el `ids_c.c` del repo; agrega la tabla de las cinco etapas del DMA y un resumen por parte del PS; JSON con `camino_c`, `referencia_python` y tiempos `python`/`c`; figura `figuras/Etapa_6/e6_02_python_vs_c.png`. La próxima corrida sobrescribe `artifacts/E6_02/`; las cifras del preprocesamiento solo en C quedan en D-26. **Verificado en el PC** (biblioteca compilada con MSVC y `-DIDS_SIMULADOR`, `pynq` simulado a nivel de registros: IP, AXI DMA, contador y L2, con las palabras reales de E6_01): el preprocesamiento da lo mismo que NumPy en los cuatro modelos; el camino en C da las mismas palabras que `ids_driver.py` en lote, en lote partido en transferencias de 997 (búfer intermedio) y paquete a paquete, con el contador midiendo cada transferencia y un Cache Sync por transferencia; `ids_server.py` e `ids_server_c.py` responden lo mismo a una secuencia con lotes de 0, 1, 100, 20.000 y 70.000 paquetes (dos transferencias), cambio de modelo, modelo inválido, lote sin overlay, operación desconocida, clientes que cortan a mitad de lote y NaN; E6_02 corre entero contra el servidor simulado con 200.000/200.000 y 10.000/10.000 palabras iguales a E6_01. **Sin probar:** la rama POSIX de `ids_c.c` (la que compila la placa) no se pudo compilar en el PC, que no tiene gcc ni clang; se revisó leyéndola y la compila `--compilar` en la placa. Mirar en la placa si el L2C-310 se puede mapear por `/dev/mem` (si no, el C trabaja sin Cache Sync y lo dicen el arranque e INFO; §6 de E6_02 comprueba las palabras igual). **Medido en la placa** (2026-12-10, `libids_c.so` compilada en la placa con gcc 11.2.0, sin cambios en la rama POSIX; el L2C-310 se mapeó, Cache ID 0x410000C8, y el C lo sincronizó antes de cada transferencia): con los cuatro overlays, las 200.000 palabras del lote y las 10.000 de los paquetes sueltos son las de E6_01 bit a bit, sin saturados. Un paquete suelto: total PC → PC de 4,12–4,20 ms a 698–723 µs (5,7–5,9×); en la placa, de 2,83–2,87 ms a 23,5–27,5 µs (103–122×): preprocesar 9,9–14,0 µs, DMA 10,4–10,6 µs (con el IP, 1,88–1,92 µs), driver 3,1–3,2 µs; la placa pasa a ser el 3,3–3,9 % del total y la red ida + vuelta el 96–97 % (670–699 µs). La red también bajó 0,60–0,67 ms porque, con Python, sus tramos incluían a Python en la placa recibiendo y enviando (RTT mediano de los pings 841–902 → 560–577 µs, RTT mínimo casi igual: 433–486 y 411–432 µs). Hasta ~11 µs del tiempo en la placa pueden ser las 9 lecturas del reloj (las etapas casi vacías del DMA tardan 1,3–1,5 µs); no se separó. En lote: la placa 2,3–2,8× más rápida (A 17,6 → 6,3 µs por paquete; D 22,2 → 9,7), el DMA tarda lo mismo que el IP (1,89–1,93 µs), preprocesar es el 69 % (A) y el 80 % (D) de la placa, y 1,7× más paquetes por segundo de PC a PC (A 33.000 → 57.100; D 28.100–28.200 → 47.700–47.800). La red de ida pasa a limitar el lote (62 % con A, 52 % con D): 10,87–10,89 µs por paquete de 128 bytes = 94 Mbit/s, el máximo de TCP en un enlace de 100 Mbit/s. El enlace negoció a 100 Mbit/s (`cat /sys/class/net/eth0/speed` en la placa, 2026-12-10): el puerto de la placa es de 1 Gbit/s y el que limita es el adaptador del PC, un USB 2.0 a Fast Ethernet (Corechip SR9900); con él, el lote no pasa de ~92.000 paquetes por segundo. Figura `figuras/Etapa_6/e6_02_python_vs_c.png` con el valor de cada tramo (dentro de la barra, o a la derecha del total si no cabe). **Ganador con el camino en C** (decisión del usuario, 2026-12-10): **D · robusta**. La velocidad se mide con el total de PC a PC de un paquete, en el que los cuatro modelos empatan (698–723 µs, con 25–34 µs de variación entre repeticiones), así que deciden la precisión y los recursos: menor error (0,488 %, empatado con D · estándar), menos LUT y FF y el mayor WNS (0,18 ns). Con el criterio de E6_01 (tiempo del IP en el PL) seguiría ganando D · estándar; la conclusión lo dice. El cuadro no cambia. Conclusiones en §9 de E6_02. |
| D-06 | ✅ Resuelto (2026-12-10) | E3_02 usa la pérdida focal de Keras (`BinaryFocalCrossentropy`), sin copia propia. E4_01 no usa pérdida focal (la pérdida de E3_02 es la entropía cruzada). Ningún notebook activo define `focal_loss`: las copias de E3_05b/05c/05d se borraron (D-19) y las de E4_07a/b/c están en `historico/`. |
| D-07 | ✅ Resuelto (2026-12-10) | E3_02 elige la pérdida y el umbral solo en validación, y lee test y el holdout después. El umbral de referencia por FPR se calcula de forma exacta sobre el benigno de validación, sin `precision_recall_curve`. E4_01, E5_01 y la placa usan el umbral que fija E3_02 (logit 0). E3_05b/05d, que elegían el umbral en test, se borraron (D-19). |
| D-08 | ✅ Resuelto (2026-12-10) | E3_02 y E4_01 leen el holdout de `data/particiones/holdout.feather` con la misma función que las demás particiones (sha256, filas y valores finitos verificados); E5_02, E6_01 y E6_02 leen el mismo archivo y comprueban sus columnas. `05b` y `05c`, que lo limpiaban de formas distintas, se borraron (D-19). |
| I-03 | ✅ Resuelto (2026-12-10) | Las figuras y los modelos de los notebooks anteriores (`arquitectura_ganadora_binario.png`, `51epochs_128batch/`, `mlp_v2/`, `PQAT_15epochs_128batch/`, etc.) están en `historico/figuras/` y `historico/models/`. Cada notebook activo escribe en carpetas con su nombre (`models/nas/E3_01/`, `models/E3_02/`, `models/E4_01/`, `artifacts/<notebook>/`); las redes de E3_02 y E4_01 van en subcarpetas con la huella de su configuración (por ejemplo, `models/E3_02/<preprocesamiento>_<pérdida>_<huella>/`). Desde E3_01 las figuras llevan el prefijo del notebook (`e3_01_` … `e6_02_`); E2_01 y E2_02 conservan algunos nombres sin prefijo, pero ninguno se repite entre notebooks. Los que escribían el mismo archivo se borraron (05, 05b y 05d) o están en `historico/` (07a y 07a_corregido). |
| E-06 (nuevo, entorno) | 🔴 Abierto | En `ids-iot-dev`, MKL 2025.3 y `llvm-openmp` 22 son incompatibles: cualquier producto de matrices hace caer el proceso (código `0xc06d007f`), y con él matplotlib y el kernel. Solución temporal: `MKL_THREADING_LAYER=TBB`. |
| C-01 | ✅ Resuelto (2026-12-10) | El código común está en `notebooks/comun/` (`rutas`, `config`, `reproducibilidad`, `preprocesamiento`, `metricas`, `evaluacion`, `cuadro`, `artefactos` e `informes_vivado`). Las features se leen de `artifacts/E2_02/seleccion_features.json` (solo E2_02 define `FEATURES_SELECCIONADAS`, a partir de su ranking), y el preprocesamiento, de los JSON de E3_01, E3_02 y E4_01. Las copias que quedaban estaban en notebooks borrados (E3_05/05b/05c/05d) o están en `historico/`. |
| C-02 | ✅ Resuelto (2026-12-10) | E4_01 cuenta el costo (pesos ≠ 0, MACs, memoria y BOPs) sobre los pesos ya cuantizados (D-21). Los notebooks que deducían el tipo de una cadena (07a_corregido, 07b y 07c) están en `historico/`. |
| C-03 | ✅ Resuelto (2026-12-10) | `07a` y `07a_corregido` están los dos en `historico/notebooks/Etapa_4/`; los reemplaza E4_01 (D-21). |
| C-04 | ✅ Resuelto | `05d` se borró (D-19). |
| E-03 | ✅ Resuelto (2026-12-10) | E5_02 mide la inferencia en el PC con `time.perf_counter_ns`, con el preprocesamiento como tramo propio, sobre las mismas muestras del holdout que la FPGA. `E3_06` está en `historico/`. |
| E-04 | ✅ Resuelto | `05` se borró (D-19). |
| I-01 | 🔴 Abierto | Los notebooks siguen guardando sus salidas: los nueve activos pesan 7,5 MB (E2_01 2,3 MB; E4_01 1,1 MB; E3_02 1,0 MB). |
| I-02 | 🟡 Parcial | Los JSON de `artifacts/` registran el sha256 de los modelos y de las particiones que usan, y la huella de cada configuración da nombre a su carpeta en `models/`. El `commit` queda en `null` en los JSON escritos en el servidor, cuya copia no tiene `.git` (`modelo_flotante.json`, `modelo_comprimido.json`). |

---

## 1 · Resumen

| Métrica | Valor |
|---|---|
| Notebooks auditados | 15 |
| Líneas de código en celdas | 3.307 |
| Líneas duplicadas literalmente entre notebooks | ~600 (18 %) |
| Copias de `FEATURES_SELECCIONADAS` | 11 |
| Copias de `focal_loss` | 7 (**2 implementaciones matemáticamente distintas**) |
| Copias del bloque split + `StandardScaler` | 9 |
| Rutas absolutas de una sola máquina | 7 (`Z:/TFG-Alvarez_Julian/...`) |
| Raíces de datos incompatibles conviviendo | 4 |
| Notebooks de entrenamiento con semilla fijada | **0 de 9** |
| Salidas de celda almacenadas dentro de los `.ipynb` | 7,4 MB |
| Celdas que fallan al ejecutarse (verificado) | 3 |

**Los tres hallazgos que atenderías primero si solo tuvieras una tarde:**

1. `E2_01_analisis_estadistico.ipynb` **borra `data/df_binary_balanced.feather`** al
   ejecutarse de principio a fin (D-01). Ese archivo no está en git, alimenta las
   etapas 3, 4 y 5, y regenerarlo exige reprocesar 4 GB de CSV.
2. Ninguna celda del proyecto reproduce el número **0,9933 frente a 0,5223** que
   justifica toda la Etapa 5 (D-03). Existe solo como comentario.
3. Ningún notebook de entrenamiento fija semilla (D-04). Volver a ejecutar `07b`
   produce un modelo estudiante distinto, y con él métricas de FPGA distintas.

---

## 2 · Lista priorizada

Prioridad = (Impacto + Riesgo) × (6 − Esfuerzo), con cada eje de 1 a 5.
Un esfuerzo bajo sube la prioridad: son las victorias baratas.

| # | Hallazgo | Categoría | Imp | Rie | Esf | **Pri** |
|---|---|---|:-:|:-:|:-:|:-:|
| D-01 | El notebook 01 borra el dataset balanceado | Código | 4 | 5 | 1 | **45** |
| D-03 | No hay validación numérica HLS frente a Keras | Test | 5 | 5 | 2 | **40** |
| D-04 | Ningún entrenamiento fija semilla | Test | 4 | 4 | 1 | **40** |
| D-02 | Cuatro raíces de rutas incompatibles | Código | 5 | 4 | 2 | **36** |
| D-09 | El `scaler` de despliegue no se persiste | Arquitectura | 4 | 5 | 2 | **36** |
| E-03 | La latencia de CPU se mide con `time.time()` | Test | 4 | 4 | 2 | **32** |
| D-08 | El holdout de `05c` no se limpia como en `05b` | Código | 3 | 3 | 1 | **30** |
| C-02 | El tipo de dato se deduce de una cadena de texto | Código | 3 | 3 | 1 | **30** |
| D-06 | Dos `focal_loss` divergentes con el mismo nombre | Código | 3 | 4 | 2 | **28** |
| D-07 | El umbral se ajusta sobre el conjunto de test | Test | 3 | 4 | 2 | **28** |
| E-02 | SHAP se calcula dos veces sobre 1.000.000 de filas | Eficiencia | 3 | 2 | 1 | **25** |
| C-03 | `07a` roto convive con `07a_corregido` | Documentación | 2 | 3 | 1 | **25** |
| C-04 | El docstring de `05d` describe otra arquitectura | Documentación | 2 | 3 | 1 | **25** |
| I-01 | 7,4 MB de salidas versionadas en los `.ipynb` | Infraestructura | 3 | 2 | 1 | **25** |
| I-03 | Colisión de nombres de artefactos | Infraestructura | 2 | 3 | 1 | **25** |
| I-02 | Los artefactos no tienen trazabilidad | Infraestructura | 4 | 4 | 3 | **24** |
| C-01 | ~600 líneas duplicadas entre notebooks | Código | 4 | 3 | 3 | **21** |
| D-05 | Tres celdas que fallan al ejecutarse | Código | 2 | 2 | 1 | **20** |
| E-01 | `append_to_feather` es O(n²) | Eficiencia | 3 | 2 | 2 | **20** |
| E-05 | Correlación de Pearson sobre 45 M de filas | Eficiencia | 2 | 2 | 1 | **20** |
| E-04 | `BATCH_SIZE = 32` con un comentario que dice lo contrario | Eficiencia | 2 | 1 | 1 | **15** |

---

## 3 · Detalle

### D-01 · El notebook 01 borra `data/df_binary_balanced.feather` · Pri 45

**Evidencia** (`notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb`):

```
celda  6: FEATHER_TEMP_PATH: Path = Path("dataset_eda_temp.feather")
celda  8: FEATHER_TEMP_PATH: Path = Path("./data/df_binary_balanced.feather")
celda 32: FEATHER_TEMP_PATH.unlink()
```

La celda 6 construye el buffer temporal y documenta con cuidado que la celda de
limpieza final lo eliminará. La celda 8 —añadida después, como atajo para saltarse
la carga de 4 GB— **reasigna la misma variable** a otro archivo. La celda 32 sigue
confiando en el contrato de la celda 6 y borra lo que apunte la variable.

Resultado: «Reiniciar y ejecutar todo» destruye los 227 MB del dataset balanceado.
No está en git (`.gitignore` excluye `*.feather`) y es la entrada de las etapas 3, 4 y 5.

La celda 8 además descarta silenciosamente el `df` que produjo la celda 6, así que
todo el análisis posterior del notebook describe un dataset distinto del que el
título anuncia.

**Corrección.** Separar las dos variables y no borrar nunca a través de una variable
reasignable:

```python
# celda 6
FEATHER_TEMP_PATH = Path("dataset_eda_temp.feather")   # buffer, se borra

# celda 8 — ruta de análisis alternativa, NO es el buffer
RUTA_ANALISIS = DATOS / "df_binary_balanced.feather"
df = feather.read_feather(RUTA_ANALISIS)

# celda 32 — borrar solo el buffer, comprobando el nombre literal
if FEATHER_TEMP_PATH.name == "dataset_eda_temp.feather" and FEATHER_TEMP_PATH.exists():
    FEATHER_TEMP_PATH.unlink()
```

**Justificación.** Tres líneas de esfuerzo frente a la pérdida de un artefacto que
cuesta horas de reproceso y del que no existe copia versionada.

---

### D-03 · No hay validación numérica HLS frente a Keras · Pri 40

**Evidencia** (`notebooks/Etapa_5/E5_05a_HLS4ML.ipynb`): el notebook llama a
`hls_model.write()` y `hls_model.compile()`, pero `predict` no aparece en ninguna
celda. Las cifras que sostienen toda la etapa —

```
Keras float32 (referencia) ........................ 0,9913
ap_fixed<8,2> global + AP_WRAP (config anterior) ... 0,5223
esta configuración ................................ 0,9933
```

— viven únicamente dentro de un comentario de la celda 2.

**Riesgo.** Es el número central de la memoria y nada en el repositorio lo
regenera. Cualquier cambio en `PRECISION_*` o `FACTORES_REUSO` puede degradar la
exactitud sin que ninguna celda lo detecte; el fallo aparecería en la placa.

**Corrección.** Añadir una celda tras `hls_model.compile()`:

```python
# 4c. VALIDACIÓN NUMÉRICA — reproduce la tabla de la celda 2
X_val_hls = np.load(f'{DIR_MODELOS}/X_holdout_40k.npy')
y_val_hls = np.load(f'{DIR_MODELOS}/y_holdout_40k.npy')

p_keras = modelo_keras.predict(X_val_hls, batch_size=1024).ravel()
p_hls   = hls_model.predict(np.ascontiguousarray(X_val_hls)).ravel()

acc_keras = ((p_keras > 0.5) == y_val_hls).mean()
acc_hls   = ((p_hls   > 0.5) == y_val_hls).mean()
print(f'Keras float32 : {acc_keras:.4f}')
print(f'HLS punto fijo: {acc_hls:.4f}   (delta {acc_hls - acc_keras:+.4f})')
print(f'Discrepancias : {((p_keras > 0.5) != (p_hls > 0.5)).sum()} de {len(y_val_hls)}')

assert acc_hls >= acc_keras - 0.005, 'REGRESIÓN: revisa PRECISION_* antes de sintetizar'
```

El `assert` convierte el comentario en una prueba: si alguien vuelve a poner
`granularity='model'` o `AP_WRAP`, la celda falla en el servidor y no en la FPGA.
Requiere guardar una sola vez el subconjunto de 40.000 paquetes como `.npy` junto
al modelo.

---

### D-04 · Ningún entrenamiento fija semilla · Pri 40

**Evidencia.** `np.random.seed` aparece una sola vez en todo el proyecto, en el
notebook 01 (que no entrena). Los 9 notebooks que llaman a `.fit()` no fijan
`tf.random.set_seed` ni `PYTHONHASHSEED`. `random_state=42` en `train_test_split`
cubre la partición, pero no la inicialización de pesos, ni el dropout, ni el
barajado de lotes.

**Riesgo.** Volver a ejecutar `07b_compresion_Destillation` produce un modelo
estudiante distinto. Ese modelo es la entrada de la Etapa 5, así que las cifras de
la FPGA tampoco se reproducen. Si el tribunal pide reejecutar, los números de la
memoria no salen.

**Corrección.** Una celda al inicio de cada notebook que entrene:

```python
import os, random, numpy as np, tensorflow as tf
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
```

`TF_DETERMINISTIC_OPS` cuesta algo de rendimiento en GPU, pero para un MLP de
21 k parámetros es irrelevante frente a poder reproducir el resultado.

---

### D-02 · Cuatro raíces de rutas incompatibles · Pri 36

Los mismos tres archivos se referencian de cuatro formas distintas:

| Convención | Dónde | Ejemplo |
|---|---|---|
| Nombre suelto (relativo al CWD) | 02, 03, 04, 05, 05b, 05c, 05d, 06, 07a | `pd.read_feather('df_binary_balanced.feather')` |
| `./data/` | 01, celda 8 | `Path("./data/df_binary_balanced.feather")` |
| `Z:/TFG-Alvarez_Julian/IDS-IOT/` | 07a_corregido, 07b, 07c, 07d (7 apariciones) | `pd.read_feather('Z:/TFG-Alvarez_Julian/IDS-IOT/data/...')` |
| `/mnt/Datos/Julian_Alvarez-TFG/IDS-IOT/` | 05a | `DIR_MODELOS = f"/mnt/Datos/..."` |

Los notebooks viven en `notebooks/Etapa_N/`, así que un nombre suelto **no**
resuelve a `data/`: solo funciona si se copia el archivo al lado del notebook o se
lanza Jupyter desde la raíz. Además, `07c` usa una cadena sin prefijo `r`:

```python
'Z:\TFG-Alvarez_Julian\IDS-IOT\models\mlp_v2\mlp_binario_v2_exp2_focalloss.h5'
```

Aquí `\T`, `\I` y `\m` sobreviven por casualidad —Python los deja tal cual— pero
una ruta con `\t` o `\n` se rompería en silencio.

**Corrección.** Un único módulo `notebooks/comun/rutas.py` que localice la raíz
subiendo hasta encontrar un marcador, y que todos los notebooks importen:

```python
import os
from pathlib import Path

def raiz_proyecto() -> Path:
    p = Path.cwd().resolve()
    for cand in (p, *p.parents):
        if (cand / '.git').exists():
            return cand
    raise RuntimeError('No se encontró la raíz del proyecto')

RAIZ    = Path(os.environ.get('IDS_IOT_ROOT', raiz_proyecto()))
DATOS   = RAIZ / 'data'
MODELOS = RAIZ / 'models'
```

En el servidor basta con `export IDS_IOT_ROOT=/mnt/Datos/Julian_Alvarez-TFG/IDS-IOT`.
Un solo cambio cubre Windows, `Z:` y el servidor Debian.

---

### D-09 · El `scaler` de despliegue no se persiste · Pri 36

`07b_compresion_Destillation` construye el `StandardScaler` en la celda 3, entrena
el estudiante y guarda **solo el modelo**:

```python
student_model.save('modelo_estudiante_destilado_qat.h5')
```

`07d_eval_compressed_model` no carga ningún `.pkl`: repite las 25 líneas de split y
vuelve a ajustar el escalador desde cero, descartando `X_train`, `X_val` y `X_test`
inmediatamente. Solo necesita el objeto `scaler`, pero paga el coste completo y
—más importante— **cualquier cambio en el split cambia en silencio la normalización**.

**Riesgo directo sobre la placa.** El IP de la FPGA recibe valores ya normalizados.
Si el `scaler` que use el host PYNQ no es exactamente el que vio el estudiante
durante la destilación, la exactitud cae y el síntoma es indistinguible de un
problema de punto fijo — justo el tipo de fallo que costó depurar en la Etapa 5.

**Corrección.** Guardar el escalador junto al modelo en `07b`, y en `07d` y en el
driver PYNQ cargarlo, nunca reajustarlo:

```python
# 07b, junto al save del modelo
joblib.dump(scaler, DIR_MODELOS / 'scaler_estudiante_destilado.pkl')

# 07d y pynq/ids_driver.py
scaler = joblib.load(DIR_MODELOS / 'scaler_estudiante_destilado.pkl')
```

---

### E-03 · La latencia de CPU se mide con `time.time()` · Pri 32

`E3_06_simulador_tiempo_real.ipynb` mide la latencia de inferencia que la memoria
compara contra la FPGA:

```python
t0_inf = time.time()
y_prob = model(X_scaled, training=False).numpy()
t_fin  = time.time()
latencia_ms = (t_fin - t0_inf) * 1000
```

Tres problemas, en orden de gravedad:

1. **`time.time()` no es un reloj monótono de alta resolución.** Para latencias
   por debajo del milisegundo hay que usar `time.perf_counter()`. Con `time.time()`
   en Windows el ruido de cuantización del reloj es del mismo orden que la magnitud
   medida.
2. **La medida excluye el preprocesado.** `scaler.transform` queda fuera de la
   ventana, pero en la FPGA el equivalente sí forma parte del camino de datos.
   La comparación CPU-frente-a-FPGA no mide lo mismo a ambos lados.
3. **El bucle usa `iterrows()` y `clear_output()` por paquete.** El coste de
   `iterrows` (que materializa una `Series` por fila) y del refresco de consola
   domina el tiempo de pared, así que el *throughput* reportado
   (`1000 / latencia_avg`) no describe ningún sistema real.

**Corrección.**

```python
X_all = scaler.transform(df_real[FEATURES_SELECCIONADAS].to_numpy(dtype=np.float32))

# calentar el grafo antes de medir (la primera llamada compila)
_ = model(X_all[:1], training=False)

latencias = np.empty(len(X_all))
for i in range(len(X_all)):
    t0 = time.perf_counter()
    p  = model(X_all[i:i+1], training=False).numpy()
    latencias[i] = (time.perf_counter() - t0) * 1000

print(f'p50 {np.percentile(latencias, 50):.4f} ms | '
      f'p99 {np.percentile(latencias, 99):.4f} ms')
```

Conviene reportar mediana y p99 en lugar de media, máximo y mínimo: con colas
largas la media no es representativa y el máximo es un único evento del
planificador. Y refrescar el tablero cada N paquetes, no cada uno.

---

### D-08 · El holdout de `05c` no se limpia como en `05b` · Pri 30

`05b` y `05d` preparan el holdout así:

```python
df_holdout = pd.read_feather('test_real_traffic.feather')
df_holdout = df_holdout.replace([np.inf, -np.inf], np.nan) \
                       .dropna(subset=FEATURES_SELECCIONADAS + ['label'])
```

`05c_analisis_errores_holdout` lo lee sin limpiar nada. Evalúa por tanto un
conjunto distinto —con infinitos incluidos— del que produjo las métricas de `05b`.
El recuento de falsos negativos por clase de ataque que aparece en la memoria no
es comparable con la matriz de confusión de la que dice derivar.

**Corrección.** Extraer la carga del holdout a una función común (véase C-01) para
que sea imposible que dos notebooks lo preparen de forma distinta.

---

### C-02 · El tipo de dato se deduce de una cadena de texto · Pri 30

En `07a_corregido`, `07b` y `07c`:

```python
es_cuantizado = "QAT" in nombre or "Estudiante" in nombre
bytes_por_parametro = 1 if es_cuantizado else 4
huella_kb = (active_params * bytes_por_parametro) / 1024
```

`nombre` es la etiqueta que se imprime por pantalla. La huella en BRAM que aparece
en la memoria depende de que alguien escriba «QAT» en un título. Renombrar la
entrada del diccionario a algo como `"Modelo comprimido"` multiplica el resultado
por cuatro sin ningún aviso.

Además cuenta las escalas y desplazamientos de `BatchNormalization` como si fueran
enteros de 8 bits, cuando en el firmware generado son `ap_fixed<16,6>`.

**Corrección.** Derivar los bits del cuantizador real de cada capa:

```python
def bits_de_capa(capa, por_defecto=32):
    q = getattr(capa, 'kernel_quantizer_internal', None)
    return int(getattr(q, 'bits', por_defecto))
```

Es exactamente la misma introspección que ya usa `05a_HLS4ML` en
`_precision_desde_cuantizador`; conviene compartir esa función.

---

### D-06 · Dos `focal_loss` divergentes con el mismo nombre · Pri 28

Siete copias de `focal_loss`. Seis son idénticas. La de `05c` es **otra función**:

| | 05b / 05d / 07a / 07a_c / 07b / 07c | 05c |
|---|---|---|
| `alpha` por defecto | `0.75` | `0.25` |
| Reducción | `tf.reduce_mean(...)` global | `K.mean(..., axis=-1)` |
| Estructura | un término con `p_t` y `alpha_t` | dos términos separados |

`05c` la define pero después carga el modelo con `compile=False`, así que hoy no se
usa. El riesgo es futuro: si alguien recompila desde ese notebook, entrena con una
pérdida distinta bajo el mismo nombre.

**Corrección.** Una sola definición en `notebooks/comun/perdidas.py`; borrar la
variante de `05c`.

---

### D-07 · El umbral se ajusta sobre el conjunto de test · Pri 28

En `05b` y `05d`:

```python
probs_exp1 = evaluate_model(model_exp1, X_test, y_test, 'EXP1 — Test Interno')
thr1_f1, thr1_r99 = find_optimal_threshold(y_test, probs_exp1, 'Exp1')
```

El umbral que maximiza F1 y el de recall ≥ 99 % se eligen mirando `y_test`, y a
continuación se reporta el rendimiento sobre ese mismo `y_test`. El resultado del
test interno queda optimistamente sesgado.

El holdout (`test_real_traffic.feather`) sí es independiente, así que las cifras
finales de la memoria se salvan. Pero es el tipo de detalle que un tribunal
pregunta, y la corrección consiste en mover una variable.

**Corrección.** Ajustar sobre validación y reportar sobre test:

```python
probs_val = model_exp1.predict(X_val, batch_size=BATCH_SIZE)
thr1_f1, thr1_r99 = find_optimal_threshold(y_val, probs_val, 'Exp1 (validación)')
eval_with_threshold(y_test, probs_exp1, thr1_r99, 'Exp1 — Test con umbral de val.')
```

Hay además un detalle menor en la misma función: `precision_recall_curve` devuelve
`thr` con un elemento menos que `prec` y `rec`. El código lo parchea con
`thr[min(idx, len(thr)-1)]`, lo que en el punto final asocia un umbral que no
corresponde a la precisión y el recall que se imprimen al lado.

---

### E-02 · SHAP se calcula dos veces sobre 1.000.000 de filas · Pri 25

`E2_02_feature_importance_binario.ipynb`:

```python
# celda 18
X_shap = X_train.sample(n=1000000, random_state=42)
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_shap)      # primera pasada

# celda 22
explainer = shap.Explainer(clf, X_shap)          # X_shap como fondo: 1e6 filas
shap_values = explainer(X_shap)                  # segunda pasada, mismo resultado
```

La celda 22 recalcula lo mismo que la 18 y además pasa el millón de filas como
*background dataset*. La única diferencia real es el estilo del gráfico.

Para un ranking de importancia de 35 características, 1.000.000 de muestras no
aporta nada frente a 50.000: el error estándar de la media ya es despreciable.

**Corrección.** Una sola pasada, `X_shap` de 50.000 filas, fondo de ~2.000, y usar
`explainer(X_shap)` (objeto `Explanation`) para ambos gráficos.

Detalle relacionado: las llamadas `plt.figure(figsize=...)` que preceden a
`shap.summary_plot` no tienen efecto, porque SHAP crea su propia figura. Para
controlar el tamaño hay que pasar `show=False` y ajustar después con
`plt.gcf().set_size_inches(...)`.

---

### C-03 · `07a` roto convive con `07a_corregido` · Pri 25

`E4_07a_compresion_Pruning-QAT.ipynb` sigue en el repositorio con el defecto que
`07a_corregido` documenta explícitamente como FIX 2:

```python
qat_model.compile(optimizer='adam', loss=focal_loss, metrics=[...])
#                                        ^^^^^^^^^^ sin paréntesis
```

Además, ambos escriben `modelo_pruned_qat.h5` en el mismo sitio: el que sobreviva
depende de cuál se ejecutó al final.

**Corrección.** Borrar `E4_07a_compresion_Pruning-QAT.ipynb` (git conserva el
histórico) y renombrar `07a_corregido` a `E4_07a_compresion_Pruning-QAT.ipynb`. Si
interesa conservar el error como material de la memoria, moverlo a
`notebooks/descartados/` con una celda markdown al principio que explique por qué
está ahí.

---

### C-04 · El docstring de `05d` describe otra arquitectura · Pri 25

```python
def build_improved_model(input_dim, l2_reg=1e-3):
    """
    MLP v2: 64→128→64→32 con BatchNorm+L2 en todas las capas.
    """
    m = Sequential(name='mlp_binario_v3')
    m.add(Dense(64, ..., activation='relu'))   # sin BatchNormalization
```

El modelo de `05d` **no tiene ni una sola capa de BatchNormalization**; el
docstring se copió de `05b`. No es cosmético: la presencia de BatchNorm es justo lo
que determina los rangos de acumulador que la Etapa 5 tuvo que calibrar
(`PRECISION_ACCUM = ap_fixed<18,10>` porque las salidas de BN llegan a +34,7). Un
lector que confíe en el docstring saca la conclusión contraria.

`05d` tiene además 9 de 13 celdas sin ejecutar y una función rota (véase D-05):
está a medias. Conviene decidir si se termina o se descarta.

---

### I-01 · 7,4 MB de salidas versionadas en los `.ipynb` · Pri 25

| Notebook | Salidas | Imágenes |
|---|---:|---:|
| `E2_01_analisis_estadistico.ipynb` | 3.033 KB | 39 |
| `E2_02_feature_importance_binario.ipynb` | 2.548 KB | 5 |
| `E3_05b_entrenamiento_binario_mejorado.ipynb` | 745 KB | 12 |
| resto | ~1.100 KB | 20 |

Son los dos archivos más grandes del repositorio, por delante de cualquier código.
Cada reejecución produce un diff de megabytes de base64 ilegible, y los conflictos
de Syncthing sobre estos archivos son prácticamente irresolubles a mano.

**Corrección.**

```bash
pip install nbstripout && nbstripout --install --attributes .gitattributes
```

Las figuras que hagan falta para la memoria se guardan con `fig.savefig()` en
`models/<run>/`, que es donde ya están las demás.

---

### I-03 · Colisión de nombres de artefactos · Pri 25

`arquitectura_ganadora_binario.png` lo escriben `05`, `05b` y `05d` — tres
arquitecturas distintas, un solo archivo. Peor: `05b` y `05d` lo escriben desde el
bloque `try`, pero en el `except ImportError` **leen ese mismo archivo** para
mostrarlo, así que si `visualkeras` no está instalado el notebook muestra la figura
de otro modelo como si fuera el suyo.

Lo mismo con `modelo_pruned_qat.h5` (07a y 07a_corregido) y con
`best_model_exp1.h5` / `best_model_v3.h5`, que se escriben en el CWD y luego se
mueven a mano a `models/<run>/`.

**Corrección.** Derivar el nombre del identificador de la ejecución:

```python
RUN_ID  = f'{ARQUITECTURA}_{EPOCHS}ep_{BATCH_SIZE}b'
DIR_RUN = MODELOS / RUN_ID
DIR_RUN.mkdir(parents=True, exist_ok=True)
```

Es la convención que `05a_HLS4ML` ya aplica (`Destillation_15epochs_128batch`);
solo falta llevarla a las etapas 3 y 4.

---

### I-02 · Los artefactos no tienen trazabilidad · Pri 24

`.gitignore` excluye `*.h5`, `*.pkl` y `*.feather`. Es la decisión correcta para el
tamaño, pero deja el repositorio sin **ningún** registro de qué modelo produjo qué
número. `models/` contiene siete carpetas de ejecución y nada indica con qué
commit, con qué datos ni con qué hiperparámetros se generó cada una.

**Corrección barata, sin DVC.** Un `manifest.json` por ejecución:

```python
import hashlib, json, subprocess

def escribir_manifiesto(dir_run, modelo_path, metricas, hiperparams):
    sha = hashlib.sha256(Path(modelo_path).read_bytes()).hexdigest()[:16]
    commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                     text=True).strip()
    (Path(dir_run) / 'manifest.json').write_text(json.dumps({
        'modelo': Path(modelo_path).name, 'sha256': sha,
        'commit': commit, 'fecha': pd.Timestamp.now().isoformat(),
        'metricas': metricas, 'hiperparametros': hiperparams,
        'semilla': SEED,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
```

El `manifest.json` sí se versiona (son 2 KB) y cierra el hueco entre «este número
está en la memoria» y «este archivo lo produjo».

---

### C-01 · ~600 líneas duplicadas entre notebooks · Pri 21

| Bloque | Copias | Notebooks |
|---|:-:|---|
| `FEATURES_SELECCIONADAS` | 11 | 04, 05, 05b, 05c, 05d, 06, 07a, 07a_c, 07b, 07c, 07d |
| Split + `StandardScaler` (25 líneas) | 9 | 04, 05, 05b, 05d, 07a, 07a_c, 07b, 07c, 07d |
| `focal_loss` | 7 | 05b, 05c, 05d, 07a, 07a_c, 07b, 07c |
| `graficar_curvas_entrenamiento` | 4 | 07a_c, 07b, 07c (+ variante rota en 05d) |
| `analizar_parametros_hardware` + `evaluar_y_comparar_modelos` | 3 | 07a_c, 07b, 07c |
| `eval_with_threshold` | 3 | 05b, 05d, 07d |
| `find_optimal_threshold` | 2 | 05b, 05d |

El coste no es el espacio: es que **una corrección hay que aplicarla once veces**, y
D-06 demuestra que ya ha fallado al menos una vez.

**Corrección.** Un paquete pequeño, sin sobreingeniería:

```
notebooks/comun/
├── __init__.py
├── config.py      # FEATURES_SELECCIONADAS, NOMBRE_CLASE_BENIGNA, SEED
├── rutas.py       # RAIZ, DATOS, MODELOS                  (resuelve D-02)
├── datos.py       # cargar_balanceado(), cargar_holdout(), split_estandar()
├── perdidas.py    # focal_loss                            (resuelve D-06)
└── evaluar.py     # eval_con_umbral(), buscar_umbral(), perfil_hardware()
```

Y en cada notebook:

```python
import sys; sys.path.insert(0, str(Path.cwd().parents[1]))
from notebooks.comun.config import FEATURES_SELECCIONADAS, SEED
from notebooks.comun.datos  import cargar_balanceado, split_estandar
```

Un módulo `.py` importado se puede además probar con `pytest`, cosa que una celda no.

Nota relacionada sobre `graficar_curvas_entrenamiento`: adivina el nombre de la
métrica con `history.history.get('auc') or history.history.get('auc_1')`. Eso hace
falta solo porque en algunos notebooks la métrica se declara como
`tf.keras.metrics.AUC()` sin `name=`. Poniendo `AUC(name='auc')` en todas partes
—como ya hace `07c`— la adivinanza sobra. Tal y como está, si `acc` sale `None` la
línea `range(1, len(acc) + 1)` lanza `TypeError`.

---

### D-05 · Tres celdas que fallan al ejecutarse · Pri 20

Verificado ejecutando el fragmento en el entorno `ids-iot-dev`:

**1 · `05d`, celda 7** — `plot_history`

```python
fig, axes = plt.subplots(1, 1, figsize=(16, 5))
for ax, hist, label in zip(axes, [hist1], ['Focal Loss']):
```

```
TypeError: 'Axes' object is not iterable
```

`plt.subplots(1, 1)` devuelve un `Axes` suelto, no un array. Se arregla con
`squeeze=False` o quitando el `zip`.

**2 · `02`, celda 16**

```python
clf = xgb.XGBModel.load_model('xgb_modelo_binario.json')
```

```
TypeError: XGBModel.load_model() missing 1 required positional argument: 'fname'
```

Se está llamando al método sobre la clase, no sobre una instancia. Correcto:

```python
clf = xgb.XGBClassifier()
clf.load_model('xgb_modelo_binario.json')
```

**3 · `07a` (versión no corregida), celda 7** — `loss=focal_loss` sin paréntesis.
Ya documentado en `07a_corregido` como FIX 2; desaparece al aplicar C-03.

Menores, del mismo tipo: en `07a_corregido`, `print('/nSparsity por capa...')` usa
`/n` en lugar de `\n`; en `05c`, `FEATURES_SELECCIONADAS = FEATURES_SELECCIONADAS = [...]`
es una asignación doble; en `03`, `import collections` no se usa y el par
`X = X_bal; y = y_final` mantiene vivas dos referencias al mismo array grande
justo donde el notebook intenta liberar RAM.

---

### E-01 · `append_to_feather` es O(n²) · Pri 20

`01_analisis_estadistico`, celda 6:

```python
def append_to_feather(batch_df, feather_path):
    if feather_path.exists():
        existing = feather.read_feather(feather_path)          # lee TODO
        combined = pd.concat([existing, batch_df], ignore_index=True)
    ...
    feather.write_feather(combined, feather_path)              # reescribe TODO
```

Feather no admite *append*, así que cada lote reescribe el acumulado completo. Con
169 CSV en lotes de 10 son 17 iteraciones: el volumen total escrito ronda
`17/2 × 4 GB ≈ 34 GB` para producir un archivo de 4 GB, más otro tanto de lectura.
El pico de RAM tampoco es el de un lote, sino el del acumulado más el lote — que es
justo lo que la estrategia documentada en el propio comentario intentaba evitar.

**Corrección.** Escribir en streaming con un único `ParquetWriter`:

```python
import pyarrow as pa, pyarrow.parquet as pq

escritor = None
for batch_idx in tqdm(range(n_batches), desc='Batches'):
    batch_df, _ = load_batch(...)
    if batch_df.empty:
        continue
    tabla = pa.Table.from_pandas(batch_df, preserve_index=False)
    if escritor is None:
        escritor = pq.ParquetWriter(RUTA_TEMP, tabla.schema, compression='zstd')
    escritor.write_table(tabla)
    del batch_df, tabla; gc.collect()
if escritor:
    escritor.close()
```

Una sola pasada de escritura, RAM acotada al lote, y con `zstd` el archivo baja
además de forma sustancial. Si se prefiere seguir en Feather, la alternativa es
`pyarrow.ipc.new_file`, que también admite escritura incremental.

---

### E-05 · Correlación de Pearson sobre 45 M de filas · Pri 20

`01`, celda 24: el comentario dice «Se usa una muestra representativa (50k filas)
para agilizar el cómputo» y la línea que lo haría está comentada:

```python
#.sample(n=min(CORR_SAMPLE_SIZE, len(df)), random_state=RANDOM_SEED)
```

Se calcula por tanto una matriz 47×47 sobre las 45 M de filas. Para estimar
coeficientes de correlación, 50.000 muestras dan tres decimales estables; el umbral
de decisión del notebook es 0,90, muy por encima de ese error.

Aparte: `df_corr_input` aplica `.dropna()` sobre **todas** las columnas, así que una
sola característica con muchos infinitos elimina filas del cálculo de todas las
demás. Conviene calcular con `.corr(min_periods=...)` sobre el frame sin `dropna`
global.

---

### E-04 · `BATCH_SIZE = 32` con un comentario que dice lo contrario · Pri 15

`05_entrenamiento_binario`, celda 6:

```python
BATCH_SIZE = 32 # Tamaño grande para aprovechar GPU RTX y paralelización
```

32 no es grande; es pequeño. Con ~2 M de muestras de entrenamiento y hasta 150
épocas son unos 9,7 M de pasos de optimizador, con la GPU infrautilizada casi todo
el tiempo. `05b` ya usa 128, que es el valor sensato. Es un residuo de una etapa
anterior, pero el comentario induce a error a quien lea el notebook.

Menor, en el mismo notebook: `EarlyStopping(restore_best_weights=True)` monitoriza
`val_loss`, mientras que `ModelCheckpoint` guarda el mejor por `val_auc`. El `.h5`
del checkpoint y el modelo que guarda la celda 8 son por tanto **modelos
distintos**, ambos presentados como «el modelo final». Conviene monitorizar la
misma métrica en los dos callbacks.

---

## 4 · Plan de remediación

Ordenado para no bloquear el trabajo de la placa. Ninguna fase exige detener la
Etapa 5.

### Fase 0 — Parar la sangría (una tarde)

Es lo que hay que hacer antes de volver a ejecutar cualquier notebook.

| Tarea | Hallazgo |
|---|---|
| Separar `FEATHER_TEMP_PATH` de `RUTA_ANALISIS` en el notebook 01 | D-01 |
| Añadir la celda de semillas a los 9 notebooks que entrenan | D-04 |
| Instalar `nbstripout` y limpiar las salidas versionadas | I-01 |
| Borrar `07a` sin corregir y renombrar `07a_corregido` | C-03 |
| Arreglar las tres celdas rotas y los typos | D-05 |

Riesgo cero para la Etapa 5: ninguna toca el firmware ni el modelo.

### Fase 1 — Blindar los números de la memoria (dos tardes)

Esta fase es la que protege la defensa.

| Tarea | Hallazgo |
|---|---|
| Celda de validación HLS frente a Keras, con `assert`, en `05a` | D-03 |
| Persistir el `scaler` en `07b`; cargarlo en `07d` y en el driver PYNQ | D-09 |
| Rehacer la medición de latencia de `06` con `perf_counter` y p50/p99 | E-03 |
| Mover el ajuste de umbral de test a validación en `05b` | D-07 |
| Limpiar el holdout en `05c` igual que en `05b` | D-08 |

### Fase 2 — Un solo origen de verdad (tres tardes, en paralelo a la placa)

| Tarea | Hallazgo |
|---|---|
| Crear `notebooks/comun/{config,rutas,datos,perdidas,evaluar}.py` | C-01, D-02, D-06 |
| Migrar los notebooks de la Etapa 4 primero (son los que tienen `Z:/`) | D-02 |
| Después la Etapa 3, y por último la 2 | C-01 |
| Sustituir la deducción por cadena de texto por introspección del cuantizador | C-02 |
| `manifest.json` por ejecución en `models/<run>/` | I-02, I-03 |

Migrar notebook a notebook: cada uno queda funcionando al terminarlo, sin big bang.

### Fase 3 — Eficiencia (cuando haya hueco)

| Tarea | Hallazgo |
|---|---|
| `ParquetWriter` en streaming en el notebook 01 | E-01 |
| Una sola pasada de SHAP con 50 k muestras | E-02 |
| Reactivar el muestreo de la matriz de correlación | E-05 |
| Corregir `BATCH_SIZE` y su comentario; unificar la métrica de los callbacks | E-04 |
| Decidir si `05d` se termina o se descarta | C-04 |

---

## 5 · Lo que está bien y conviene no tocar

Para que el informe no dé una impresión falsa: hay partes del proyecto
sensiblemente mejores que la media.

- **`E5_05a_HLS4ML.ipynb`** es el mejor notebook con diferencia. Parametrización
  global, cada constante numérica justificada con la medida que la motiva, y la
  lógica de reparación de `QActivation` escrita para tolerar diferencias entre
  versiones de hls4ml. Su único hueco real es D-03.
- **La estrategia de memoria del notebook 01** (lotes, `gc.collect()`, `ax.bxp()`
  sobre percentiles precalculados en lugar de `sns.boxplot`) está bien razonada, y
  el comentario que explica por qué se evita Seaborn con 45 M de filas es
  exactamente el tipo de nota que hay que dejar escrita. E-01 es un fallo de
  implementación dentro de una estrategia correcta.
- **`07a_corregido`** documenta sus tres correcciones explicando el porqué de cada
  una. Ese estilo es el que conviene extender al resto.
- **La separación del holdout del 10 % antes de cualquier balanceo** (notebook 05)
  es metodológicamente correcta, y es lo que salva a D-07 de ser un problema serio.
