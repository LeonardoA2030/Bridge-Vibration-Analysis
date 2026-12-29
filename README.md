# Bridge Vibration Analysis

Desktop application and Python toolkit for Operational Modal Analysis (OMA) and vibration-based structural health monitoring of bridges instrumented with networks of triaxial accelerometers (1 to *N* nodes).

## Overview

The software integrates multi-sensor time synchronization, configurable signal conditioning, output-only modal identification, automated stabilization-diagram clustering, multi-record modal consolidation, and optional deep-learning monitoring modules in a single desktop workflow.

### Core Capabilities

- **Multi-sensor ingestion and synchronization:** Automatic discovery of sensor directories (`SENSOR i - DATOS EN BRUTO`, `SENSOR i`, `S{i}`, `LARA i`, `NODO i`), common-overlap windowing, interpolation to a uniform sampling grid, and per-sensor sensitivity/orientation configuration.
- **Signal conditioning:** Configurable sequence of linear detrending, wavelet denoising, Savitzky-Golay smoothing, 1D Kalman filtering, robust Maximum Correntropy Kalman Filtering (MCKF), zero-phase Butterworth bandpass filtering, and optional anti-aliased decimation (`decimation_factor`) prior to subspace identification.
- **Operational Modal Analysis (OMA):**
  - Welch power spectral density (PSD) estimation.
  - Frequency Domain Decomposition via Singular Value Decomposition (FDD-SVD).
  - Covariance-Driven Stochastic Subspace Identification (SSI-COV).
  - Output-only Data-Driven Stochastic Subspace Identification (SSI-DATA) via block QR projection, with automated frequency + MAC cross-validation against SSI-COV.
  - Single-component (`C1`, `C2`, `C3`) and joint (`C1 + C2 + C3`) batch execution with checkpoint recovery.
- **Automated mode selection and consolidation:** Stabilization criteria (frequency, damping, MAC), density-based clustering (DBSCAN and HDBSCAN), local and global MAC matrices, 3D mode shape visualization, and cross-record family tracking.
- **Optional deep-learning modules:**
  - Dense reconstruction autoencoder over non-redundant windowed multi-channel descriptors (`log10(RMS)`, crest factor, `asinh(excess kurtosis)`, spectral centroid, and high-frequency band energy ratio) for operational anomaly screening (with backward-compatible legacy feature loading).
  - Chronological one-step and recursive LSTM forecaster for tracking the fundamental modal frequency (*f*₁), automatically benchmarked against persistence, moving-average (MA-3/MA-5), and training-mean baselines.
- **Reporting and export:** Structured Excel workbooks per record and campaign, plus high-resolution PNG (4K/8K) and vector (PDF/SVG) figure exports.

## Repository Structure

```text
Bridge_Vibration_Analysis/
├── src/                   # Application source modules and GUI entry point (main.py)
│   ├── assets/            # Application icon and Windows manifest
│   └── templates/         # CSV/JSON configuration templates
├── example_data/          # Lightweight real-field sample records (Junin Bridge, 5 sensors)
│   ├── junin_bridge_sample/
│   ├── junin_bridge_geometry.csv
│   ├── run_example.py     # Reproducible end-to-end CLI quickstart
│   └── README.md
├── tests/                 # Unit and numerical verification suite (unittest)
├── packaging/             # PyInstaller spec, Inno Setup script, and Windows build script
├── requirements.txt       # Core scientific Python dependencies
├── requirements-ml.txt    # Optional TensorFlow dependency for Autoencoder/LSTM
└── run_windows.bat        # Windows launcher script
```

## Installation

Python 3.10+ (tested on Python 3.11) is recommended.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

To enable the optional Autoencoder and LSTM modules:

```bash
pip install -r requirements-ml.txt
```

## Usage

Launch the desktop interface:

```bash
python src/main.py
```

On Windows, you can also double-click `run_windows.bat`.

### Quickstart with Example Data

Two contiguous 120-second raw excerpts from the Junín tied-arch bridge campaign (5 triaxial LARA accelerometers, ~20 MB total) and their deck coordinates are included in `example_data/`. Run an automated end-to-end verification (synchronization, conditioning, 4× anti-aliased decimation, FDD-SVD, SSI-COV, and SSI-DATA) with:

```bash
python example_data/run_example.py
```

Results are exported to `example_output/`. See `example_data/README.md` for GUI instructions and expected modal frequencies (~1.88 Hz, ~1.93 Hz, ~3.65 Hz, ~4.35 Hz, ~5.34 Hz).

### Running Tests

```bash
python -m unittest discover -s tests -v
```

## Input Data Format

Place each sensor's raw `.txt` files inside numbered subdirectories under a common base folder (e.g., `SENSOR 1/`, `SENSOR 2/`, ..., `SENSOR N/`). Each record line contains a timestamp (`YY-MM-DD HH:MM:SS.ffffff`) and three space-separated triaxial acceleration readings in `mg`, which are converted internally to `m/s²`.

## Citation

If you use this software in academic work, please cite the repository using the metadata in `CITATION.cff`.

## License

Released under the MIT License. See `LICENSE` for details.
