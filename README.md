# Hardware-Accelerated Passive Intrusion Detection System for IoT (IDS-IoT)

[![Python Version](https://img.shields.io/badge/Python-3.11.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14.0-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![QKeras](https://img.shields.io/badge/QKeras-0.9.0-412991?style=flat-square)](https://github.com/google/qkeras)
[![hls4ml](https://img.shields.io/badge/hls4ml-0.8.1-E05A47?style=flat-square)](https://fastmachinelearning.org/hls4ml/)
[![Hardware Target](https://img.shields.io/badge/FPGA-Xilinx%20PYNQ--Z2-1F88C0?style=flat-square&logo=xilinx&logoColor=white)](http://www.pynq.io/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IoT--2023-4CAF50?style=flat-square)](https://www.unb.ca/cic/datasets/iot-dataset-2023.html)
[![License: Academic](https://img.shields.io/badge/License-Academic%20Research-blue.svg?style=flat-square)](#)

---

## 📌 Abstract & Overview

The proliferation of Internet of Things (IoT) edge devices introduces critical cybersecurity vulnerabilities due to strict constraints on computational power, memory bandwidth, and real-time processing latency. Traditional signature-based or compute-heavy Deep Learning Intrusion Detection Systems (IDS) are ill-suited for on-device deployment in high-throughput IoT networks.

This repository presents an **end-to-end, hardware-accelerated, passive Intrusion Detection System (IDS)** specifically designed for resource-constrained edge architectures. Operating over the comprehensive **CIC-IoT-2023** benchmark dataset (46.7 million rows, 34 classes), the system implements a complete research and engineering pipeline:

1. **Statistical Characterization & Explainable AI (XAI)**: High-dimensional flow profiling and SHAP/XGBoost feature attribution for optimal feature reduction.
2. **Constrained Neural Architecture Search (NAS)**: Deep Neural Network (DNN/MLP) design optimized under strict parameter budgets and trained using **Binary Focal Loss** to counter extreme class imbalances.
3. **Advanced Model Compression**: Systematic evaluation of Weight Pruning ($\sim 60\%$ target sparsity), Quantization-Aware Training (QAT with QKeras), Knowledge Distillation (KD), and combined Pruned Quantization-Aware Training (PQAT).
4. **FPGA High-Level Synthesis (HLS)**: Hardware translation via `hls4ml`, performing fixed-point precision profiling (`ap_fixed<W,I>`), C-simulation, RTL synthesis (VHDL/Verilog), and AXI-DMA IP Core generation for the **Xilinx PYNQ-Z2 (Zynq-7000 SoC)** board.

---

## 🔄 End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph DataPrep ["Stage 2: Statistical Profiling & Feature Selection"]
        D1[CIC-IoT-2023 Dataset<br/>46.7M rows, 34 classes] --> D2[E2_01_analisis_estadistico.ipynb<br/>EDA, Outliers & Class Distribution]
        D2 --> D3[E2_02_feature_importance_binario.ipynb<br/>XGBoost & SHAP Attribution]
        D3 --> FS[Optimal Feature Subset<br/>& Balanced Datasets]
    end

    subgraph DeepLearning ["Stage 3: Deep Learning & Architectural Optimization"]
        FS --> M1[E3_01_NAS_binario.ipynb<br/>Neural Architecture Search<br/>one per input preprocessing]
        M1 --> M7[E3_02_entrenamiento_binario.ipynb<br/>Floating-point training per preprocessing<br/>loss & threshold on validation, test + holdout]
    end

    subgraph Compression ["Stage 4: Edge Model Compression (TinyML)"]
        M7 --> C1[E4_01_compresion_destilacion.ipynb<br/>Knowledge distillation + QKeras QAT + pruning<br/>one fixed-point model per preprocessing, test + holdout]
    end

    subgraph HardwareHLS ["Stage 5: High-Level Synthesis & FPGA Implementation"]
        C1 --> H1[E5_01_sintesis_hls4ml.ipynb<br/>hls4ml firmware & C-Simulation<br/>one Vitis HLS project per model]
        H1 --> H2[Vitis HLS: ids_axi IP per model<br/>AXI-Stream + AXI-Lite wrapper]
        H2 --> H3[Vivado: PYNQ-Z2 overlay per model<br/>Zynq PS + AXI DMA + IP]
        C1 --> H5[E5_02_inferencia_pc_holdout.ipynb<br/>Inference on the PC, time vs. FPGA]
    end

    subgraph Board ["Stage 6: Tests on the PYNQ-Z2 Board"]
        H3 --> B1[E6_01_prueba_holdout_fpga.ipynb<br/>Holdout on the board<br/>per-packet path on the ARM in Python]
        B1 --> B2[E6_02_preprocesamiento_c.ipynb<br/>Same measurement<br/>per-packet path on the ARM in C]
    end

    style DataPrep fill:#f8f9fa,stroke:#495057,stroke-width:1px
    style DeepLearning fill:#eef2ff,stroke:#4338ca,stroke-width:1px
    style Compression fill:#f0fdf4,stroke:#15803d,stroke-width:1px
    style HardwareHLS fill:#fff7ed,stroke:#c2410c,stroke-width:1px
    style Board fill:#fdf2f8,stroke:#be185d,stroke-width:1px
```

---

## 📂 Repository Structure & File Catalog

```
IDS-IOT/
├── notebooks/                 # Jupyter notebooks, one folder per stage (E<N>_ prefix = stage)
│   ├── comun/                 # Shared code: paths, constants, seeds, preprocessing, metrics, error protocol, results table
│   ├── Etapa_2/               # EDA & Feature Selection        (E2_01, E2_02)
│   ├── Etapa_3/               # NAS, Training & Evaluation     (E3_01, E3_02)
│   ├── Etapa_4/               # Model Compression              (E4_01)
│   ├── Etapa_5/               # High-Level Synthesis (hls4ml)  (E5_01, E5_02)
│   │   └── docs/              #   Stage-5 guides: Vitis IP + PYNQ overlay, Vitis on Debian 13
│   └── Etapa_6/               # Tests on the PYNQ-Z2 board     (E6_01, E6_02)
│       └── docs/              #   Stage-6 guide: AND gate in the PL
├── data/                      # Datasets (Feather): cic_iot2023_completo
│   └── particiones/           #   E2_02 split: holdout, train, validacion, test (+ indices_filas.npz)
├── models/                    # Trained models: xgboost/ (E2_02), nas/E3_01/, E3_02/, E4_01/
├── figuras/                   # All images & plots, by stage — README lists the notebook that made each one
├── vitis/                     # Vitis HLS 2022.2 implementations
│   ├── hls4ml/                #   hls4ml firmware, one project per model: <modelo>_prj (E5_01)
│   └── ids_axi/               #   AXI wrapper IP: src/, scripts/, ids_axi_prj_<modelo>/, ip/<modelo>/
├── vivado/                    # Vivado 2022.2 implementations
│   ├── and_gate_pynqz2/       #   AND-gate test design (src, constraints, Tcl, and_gate_prk/)
│   └── ids_overlay/           #   IDS block design (constraints, rtl/ cycle counter, build_overlay.tcl, vivado_<modelo>/)
├── embebido/                  # Files deployed to the PYNQ-Z2 (.bit/.hwh, board drivers)
│   ├── and_gate/
│   └── ids_overlay/
├── docs/                      # Technical-debt audit (deuda_tecnica_notebooks.md) + referencias/ manuals
├── enviroments/               # Cross-Platform Conda Environments
├── artifacts/                 # One folder per notebook (decisions, measurements) + cuadro_resultados.json
├── historico/                 # Superseded notebooks, models, data, figures and hardware projects (see historico/README.md)
└── README.md                  # Project Master Documentation
```

---

## 🔬 Granular File & Notebook Catalog

### 1. `notebooks/Etapa_2/` — Statistical Characterization & Feature Selection
| File | Scientific Objective & Methodology | Primary Outputs / Artifacts |
|---|---|---|
| [`E2_01_analisis_estadistico.ipynb`](notebooks/Etapa_2/E2_01_analisis_estadistico.ipynb) | Exploratory Data Analysis (EDA) of the full CIC-IoT-2023 dataset (46.7 M rows × 46 features + label, 34 classes). Consolidates the 169 CSV into one Feather file and analyses it column-block by column-block (fits in 16 GB RAM): data dictionary, class imbalance at 3 levels, non-finite values, duplicate rows, identical and quasi-constant columns, outliers (log-scale IQR + scatter plots), Spearman/Pearson redundancy, per-class distributions. | `data/cic_iot2023_completo.feather`, `artifacts/E2_01/decisiones_limpieza.json` (cleaning decisions read by E2_02), figures in `figuras/Etapa_2/`. |
| [`E2_02_feature_importance_binario.ipynb`](notebooks/Etapa_2/E2_02_feature_importance_binario.ipynb) | Dataset partition and feature selection for binary classification (Benign vs. Attack). Sets aside a 10 % per-class holdout, then builds a balanced set: all benign rows plus the same number of attack rows, split evenly across the 33 attack classes. Splits it 70/15/15 by class and saves the four partitions. Trains an XGBoost proxy on the 32 features kept by E2_01, orders them by XGBoost **total gain** and explains them with exact **TreeSHAP** (200k rows). Measures the validation curve (F1, false-positive rate, mean per-family attack detection) as features are added in gain order, compares *k* = 3, 7, 10, 16 and 32 on test, and keeps the 16 features with the highest gain. | `data/particiones/{holdout,train,validacion,test}.feather`, `artifacts/E2_02/seleccion_features.json` (partitions, gain and SHAP ranking, test metrics per *k*, selected features), `models/xgboost/xgb_modelo_binario.json`, figures in `figuras/Etapa_2/`. |

### 2. `notebooks/Etapa_3/` — Deep Learning Modeling & Architectural Optimization
| File | Scientific Objective & Methodology | Primary Outputs / Artifacts |
|---|---|---|
| [`E3_01_NAS_binario.ipynb`](notebooks/Etapa_3/E3_01_NAS_binario.ipynb) | Neural Architecture Search (MLP vs. 1D CNN) on the E2_02 train/validation partitions and its 16 selected features (test and holdout are not read). Fits four input preprocessings from E2_01 §7.5 on train only (raw · standard, raw · robust, `log1p` + p0.1–p99.9 clip · standard, idem · robust) and derives each one's `ap_fixed` input format. For each preprocessing and topology, runs a Hyperband search with the same budget and seed (objective: validation logloss). The top configurations of each search are retrained from scratch with three seeds and compared on validation: logloss, ROC-AUC, F1, false-positive rate and per-family detection, plus FPGA cost (weights and MACs per inference). **Result:** the MLP beats the 1D CNN with every preprocessing, at 3.6–16× fewer MACs. One network, D32 → D32+BN → D32 (2,689 weights, 2,592 MACs), is a finalist in all four searches, and it is adopted for every preprocessing so that their comparison does not depend on the architecture. Only raw · robust loses with it (0.004 logloss against its best finalist). With this network, `log1p` lowers the validation logloss from 0.121–0.123 to 0.113, and the two normalizations tie. Resumable: Keras Tuner state and finalist results are cached in `models/nas/E3_01/`. | `artifacts/E3_01/arquitectura_nas.json` (fitted preprocessing parameters, all trials, finalists, and the chosen architecture per preprocessing with its Keras JSON), figures in `figuras/Etapa_3/`. |
| [`E3_02_entrenamiento_binario.ipynb`](notebooks/Etapa_3/E3_02_entrenamiento_binario.ipynb) | Floating-point training of the architecture that E3_01 chose for each input preprocessing, with the preprocessing parameters read from E3_01's JSON (never refitted). Trains each network from scratch for up to 200 epochs (ReduceLROnPlateau, early stopping, best-epoch weights restored) with three losses: binary cross-entropy, class-weighted cross-entropy and focal loss. The loss and the decision threshold are chosen on validation only: binary cross-entropy and threshold 0.5 (logit 0) for all four preprocessings. Test and holdout are read only afterwards, and are measured with the shared error-measurement protocol (`notebooks/comun/evaluacion.py`: 10 disjoint, class-stratified random samples of 20,000 rows per partition for the % error, and the full partition split into 10 disjoint class-stratified blocks for the false-positive rate and the per-family and per-class detail; mean ± std over the 10, identical rows for every model), which fills the floating-point cells of the results table. Resumable: every trained network is cached in `models/E3_02/` under a fingerprint of its configuration. | `artifacts/cuadro_resultados.json` (floating-point % error cells of the results table, each with the model's false-positive rate and per-family detection), `artifacts/E3_02/modelo_flotante.json` (chosen model per preprocessing with path and sha256, its preprocessing, cost, loss, threshold and its logit, and validation/test/holdout metrics), `models/E3_02/*/modelo.h5`, figures in `figuras/Etapa_3/`. |

### 3. `notebooks/Etapa_4/` — Edge Compression (TinyML)
| File | Scientific Objective & Methodology | Primary Outputs / Artifacts |
|---|---|---|
| [`E4_01_compresion_destilacion.ipynb`](notebooks/Etapa_4/E4_01_compresion_destilacion.ipynb) | Compression of the E3_02 floating-point model of each input preprocessing (the *teacher*) into a fixed-point *student*, by **knowledge distillation** (Hinton et al., 2015) combined with **quantization-aware training** (QKeras) and **magnitude pruning** (TF-MOT). The teacher's logits on train and validation are computed once; the distillation loss is α · BCE(y, σ(z)) + (1 − α) · T² · BCE(σ(z_teacher / T), σ(z / T)). Temperature and α are calibrated on a narrow float student. Then three steps, each trained with and without distillation (labels only, everything else equal): (1) width — float students with 32, 16, 8 and 4 neurons per hidden layer; (2) bits — the chosen width trained from scratch with weights, biases and activations quantized to 12, 10, 8, 6 and 4 bits and the input in its E3_01 `ap_fixed` format, against post-training quantization of the float student as a reference; (3) pruning — 50 % and 75 % of each layer's weights, gradual schedule (Zhu & Gupta, 2017). A student is accepted if, on the full validation set, its % error is at most 0.10 points above the teacher's and its mean per-family detection at most 0.5 points below (about the seed-to-seed variation measured in E3_01); width, bits and pruning are chosen once for the four preprocessings. Cost is counted on the quantized weights: non-zero weights, MACs, weight memory and BOPs (Baskin et al., 2021). The compressed model is measured on test and holdout with the shared protocol (`notebooks/comun/evaluacion.py`), together with the teacher (which reproduces E3_02's measurements), the same student trained the other way and the teacher quantized without retraining. Resumable: every student is cached in `models/E4_01/` under a fingerprint of its configuration. | `artifacts/cuadro_resultados.json` (fixed-point % error cells of the results table, each with the model's false-positive rate and per-family detection), `artifacts/E4_01/modelo_comprimido.json` (every student measured on validation with its cost, the decisions, and per preprocessing the compressed model with path, sha256, quantizers, cost, compression ratios and test/holdout measurements), `models/E4_01/*/modelo.h5` (QKeras, `qkeras.utils.load_qmodel`), figures in `figuras/Etapa_4/`. |

### 4. `notebooks/Etapa_5/` — High-Level Synthesis (HLS) & Hardware IP
| File | Scientific Objective & Methodology | Primary Outputs / Artifacts |
|---|---|---|
| [`E5_01_sintesis_hls4ml.ipynb`](notebooks/Etapa_5/E5_01_sintesis_hls4ml.ipynb) | hls4ml firmware for the four E4_01 fixed-point models. Sets every type hls4ml would leave at its default (integer bits from each signal's worst-case bound), checks that the emitted firmware has them, compares the C simulation with QKeras row by row, and picks the implementation that fits the xc7z020 (Resource, reuse factor = n_in). Builds the four Vitis HLS projects; C simulation, synthesis and co-simulation are run in the Vitis HLS GUI. | `vitis/hls4ml/<modelo>_prj/`, `artifacts/E5_01/sintesis_hls4ml.json`, figures in `figuras/Etapa_5/`. |
| [`E5_02_inferencia_pc_holdout.ipynb`](notebooks/Etapa_5/E5_02_inferencia_pc_holdout.ipynb) | Inference of the four QKeras models on the PC (TensorFlow) over the 10 holdout samples of the shared protocol, timed per packet and in batches, against the FPGA. | `artifacts/E5_02/`, `figuras/Etapa_5/e5_02_tiempo_pc_cpu_vs_fpga.png`. |
| [`registrar_ip_vitis.py`](notebooks/Etapa_5/registrar_ip_vitis.py), [`registrar_overlay_vivado.py`](notebooks/Etapa_5/registrar_overlay_vivado.py) | Write the Vitis HLS and Vivado resources and times into the results table. | `artifacts/cuadro_resultados.json` |
| [`docs/ip_core_vitis_y_overlay_pynq.md`](notebooks/Etapa_5/docs/ip_core_vitis_y_overlay_pynq.md) | Step-by-step guide: hls4ml firmware → `ids_axi` IP in Vitis HLS → Vivado block design → PYNQ overlay. | — |
| [`docs/entorno_vitis_debian13.md`](notebooks/Etapa_5/docs/entorno_vitis_debian13.md) | The four environment fixes Vitis HLS 2022.2 needs on Debian 13. | — |

E5_01 writes the hls4ml firmware to [`vitis/hls4ml/`](vitis/hls4ml/) (wiped and regenerated on every run).

### 5. `notebooks/Etapa_6/` — Tests on the PYNQ-Z2 Board
| File | Scientific Objective & Methodology | Primary Outputs / Artifacts |
|---|---|---|
| [`E6_01_prueba_holdout_fpga.ipynb`](notebooks/Etapa_6/E6_01_prueba_holdout_fpga.ipynb) | Sends the 10 holdout samples of the shared protocol to each of the four overlays on the board, as raw 32-feature packets, with the per-packet work on the ARM in Python. Checks that the FPGA reproduces the E4_01 fixed-point model, and splits the time into six segments from PC to PC, with a cycle counter in the PL for the IP itself. | `artifacts/E6_01/`, FPGA cells of `artifacts/cuadro_resultados.json`, `figuras/Etapa_6/e6_01_tiempos_por_tramo.png`. |
| [`E6_02_preprocesamiento_c.ipynb`](notebooks/Etapa_6/E6_02_preprocesamiento_c.ipynb) | The same measurement with the whole per-packet path on the ARM in C (`embebido/ids_overlay/ids_c.c`): same IP words as E6_01, bit for bit, and the time of each segment against the Python version. | `artifacts/E6_02/`, `figuras/Etapa_6/e6_02_python_vs_c.png`. |
| [`docs/and_gate_pynqz2.md`](notebooks/Etapa_6/docs/and_gate_pynqz2.md) | Minimal PL-only design (AND gate) validating the Vivado → `.bit` + `.hwh` → PYNQ flow. | `embebido/and_gate/` |

### 6. `notebooks/comun/` — Shared Code
| File | Content |
|---|---|
| [`rutas.py`](notebooks/comun/rutas.py) | Project paths, resolved from the repository root (the folder with `.git`, or `IDS_IOT_ROOT`). |
| [`config.py`](notebooks/comun/config.py) | Constants used by several notebooks: seed, label column, benign class, class → attack family map and the feature descriptions from the dataset README. |
| [`reproducibilidad.py`](notebooks/comun/reproducibilidad.py) | `fijar_semillas`: seeds for Python, NumPy and, optionally, TensorFlow with deterministic operations. |
| [`preprocesamiento.py`](notebooks/comun/preprocesamiento.py) | The four input preprocessings (raw or `log1p` + clip, with standard or robust normalization), fitted on train and saved to / rebuilt from JSON. |
| [`metricas.py`](notebooks/comun/metricas.py) | Binary metrics, logloss and per-family and per-class detection. |
| [`evaluacion.py`](notebooks/comun/evaluacion.py) | Shared error-measurement protocol: 10 disjoint class-stratified samples of 20,000 rows and 10 disjoint blocks covering the whole partition. |
| [`cuadro.py`](notebooks/comun/cuadro.py) | The results table (`artifacts/cuadro_resultados.json`): `registrar_medicion` writes a cell with its false-positive rate and per-family detection; `tabla`, `tabla_fpr`, `tabla_deteccion` and `tabla_familias` show it. |
| [`artefactos.py`](notebooks/comun/artefactos.py) | Readable paths, sha256 of files and current commit for each notebook's artifacts. |
| [`informes_vivado.py`](notebooks/comun/informes_vivado.py) | Reads the Vivado 2022.2 reports of each overlay: design state, hierarchical utilization and timing. |

### 7. Hardware and Other Folders
| Folder | Content |
|---|---|
| [`vitis/`](vitis/README.md) | Vitis HLS 2022.2 projects: `hls4ml/` (generated network firmware) and `ids_axi/` (AXI wrapper, `build_ip.tcl`, exported IP in `ip/<modelo>/`). |
| [`vivado/`](vivado/README.md) | Vivado 2022.2 projects: `and_gate_pynqz2/` (test design) and `ids_overlay/` (Zynq PS + AXI DMA + `ids_axi` block design, one project per model, `build_overlay.tcl`, PL cycle counter in `rtl/`). |
| [`embebido/`](embebido/README.md) | What goes to the board: the four `ids_<modelo>.bit`/`.hwh` pairs, the per-packet path in Python (`ids_driver.py`, `ids_server.py`) and in C (`ids_c.c`, `ids_driver_c.py`, `ids_server_c.py`), plus the PC-side `host_sender.py`. |
| [`artifacts/`](artifacts/) | One folder per notebook with its decisions and measurements (JSON, `.npz`), and `cuadro_resultados.json`, the results table every stage fills. |
| [`docs/`](docs/README.md) | `deuda_tecnica_notebooks.md` (technical-debt audit of the notebooks and its follow-up) and `referencias/` (tool manuals, outside git). |
| [`figuras/`](figuras/README.md) | Every image and plot, grouped by stage, with the notebook it comes from. |
| [`historico/`](historico/README.md) | Superseded notebooks (E3_06, E4_07a–d, E5_05a, E6_08a) and the models, data split, figures and hardware projects of the earlier 18-feature pipeline, kept as a record and not maintained. |

### 8. `enviroments/` — Cross-Platform Environment Configurations
| File | Description & Purpose |
|---|---|
| [`environment.yml`](enviroments/environment.yml) | Conda specification for local workstation development on Windows (CPU-only, Python 3.11, TensorFlow 2.14.0, QKeras, pyarrow). |
| [`environment_hpc.yml`](enviroments/environment_hpc.yml) | Conda specification for High-Performance Computing (HPC) Linux servers with NVIDIA GPU acceleration (CUDA 11.8 / cuDNN 8.6). |
| [`environment_linux.yml`](enviroments/environment_linux.yml) | Standard Linux GPU environment definition. |
| [`verificar_entorno.py`](enviroments/verificar_entorno.py) | Automated sanity-check script validating package versions, Keras 2 compatibility, and GPU availability. |
| [`README.md`](enviroments/README.md) | Detailed documentation on environment setup, version rationale, and KaggleHub configuration. |

---

## ⚙️ Mathematical & Theoretical Formulations

### 1. Binary Focal Loss for Imbalanced Flow Detection
Standard Cross-Entropy struggles with extreme class imbalances where benign traffic overwhelms anomalous attack packets. We formulate the detection objective with Focal Loss:

$$\mathcal{L}_{\text{FL}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

where:
- $p_t \in [0, 1]$ is the model's estimated probability for the ground-truth class.
- $\alpha_t \in [0, 1]$ is the weighting factor balancing positive and negative classes.
- $\gamma \ge 0$ is the tunable focusing parameter (set to $\gamma = 2.0$) that exponentially down-weights well-classified easy examples.

### 2. Quantization-Aware Training (QAT)
Continuous floating-point weights $w \in \mathbb{R}$ and activations $a \in \mathbb{R}$ are projected into quantized fixed-point representations $\text{ap\_fixed}\langle W, I \rangle$ (where $W$ is total bitwidth and $I$ is the integer bitwidth):

$$q(x) = \text{clamp}\left( \left\lfloor \frac{x}{\Delta} \right\rceil, -2^{W-1}, 2^{W-1}-1 \right) \cdot \Delta, \quad \Delta = 2^{-(W - I)}$$

The Straight-Through Estimator (STE) is utilized during the backward pass to propagate gradients through non-differentiable rounding operators.

### 3. Hardware Parallelism & Reuse Factor
In `hls4ml`, computational latency versus FPGA hardware resource utilization (DSP48E slices, LUTs, FFs, BRAM) is controlled by the **Reuse Factor ($R$)**:

$$\text{DSP Usage} \propto \frac{N_{\text{mult}}}{R}, \qquad \text{Latency (Clock Cycles)} \propto R$$

A balanced configuration ($R = 64$, Strategy = `Resource`, IO = `io_stream`) is adopted to meet real-time line-rate packet inspection constraints while fitting within the Xilinx Zynq XC7Z020 resource envelope.

---

## 🚀 Getting Started & Environment Setup

### 1. Clone the Repository
```bash
git clone https://github.com/JulianAlvarez99/IDS-IOT.git
cd IDS-IOT
```

### 2. Set Up the Conda Environment

#### For Local Development (Windows CPU):
```bash
conda env create -f enviroments/environment.yml
conda activate ids-iot-dev
python -m ipykernel install --user --name ids-iot-dev --display-name "IDS-IoT Dev (Python 3.11)"
```

#### For Server Training (Linux GPU / HPC):
```bash
conda env create -f enviroments/environment_hpc.yml
conda activate ids-iot-train
python -m ipykernel install --user --name ids-iot-train --display-name "IDS-IoT Train (Python 3.11 GPU)"
```

### 3. Verify Environment Integrity
Run the built-in diagnostics script to verify all core dependencies:
```bash
python enviroments/verificar_entorno.py
```

### 4. Dataset Configuration (KaggleHub)
Ensure your Kaggle API token `kaggle.json` is located in `~/.kaggle/kaggle.json` (Linux) or `C:\Users\<User>\.kaggle\kaggle.json` (Windows) to allow automated streaming and caching of the CIC-IoT-2023 dataset.

---

## 📊 Summary of Model Architectures & Artifacts

| Model Type | Primary Method | Bitwidth / Sparsity | Target Platform | Checkpoint Directory |
|---|---|---|---|---|
| **Teacher** (E3_02) | D32 → D32+BN → D32, binary cross-entropy, one per input preprocessing | 32-bit float / no pruning | PC (CPU / GPU) | `models/E3_02/` |
| **Compressed student** (E4_01) | Same network, knowledge distillation + QKeras QAT | 10-bit weights (±16) and activations / no pruning | **Xilinx PYNQ-Z2 FPGA** (hls4ml firmware in `vitis/hls4ml/<modelo>_prj/`) | `models/E4_01/` |

The models of the earlier 18-feature pipeline (baseline MLPs, distilled, pruned + QAT and PQAT students) are in [`historico/models/`](historico/README.md).

---

## 🎓 Academic Attribution & Citation

If you use this codebase, models, or synthesis configurations in your research, please cite:

```bibtex
@misc{alvarez2026idsiot,
  author       = {Alvarez, Juli{\'a}n Manuel},
  title        = {{Hardware-Accelerated Passive Intrusion Detection System for IoT (IDS-IoT)}},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/JulianAlvarez99/IDS-IOT}},
  note         = {M{\'o}dulo de Detecci{\'o}n para IDS Pasivo implementado en FPGA mediante QKeras y HLS4ML}
}
```

---

## 📄 License & Acknowledgments
- Developed as part of academic research on edge network security and hardware acceleration.
- Dataset provided by the **Canadian Institute for Cybersecurity (CIC)**: [CIC-IoT-2023](https://www.unb.ca/cic/datasets/iot-dataset-2023.html).
