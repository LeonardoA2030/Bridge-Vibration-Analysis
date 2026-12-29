# Junín Bridge Sample Dataset

This folder provides a lightweight, reproducible field dataset extracted from the ambient vibration monitoring campaign on the **Junín tied-arch steel bridge** (Lima, Peru; 56.8 m main span), instrumented with five low-cost triaxial LARA accelerometers (`S1`–`S5`).

## Contents

- `junin_bridge_sample/SENSOR 1/` … `SENSOR 5/`: Two contiguous **120-second** raw excerpts from field records **R001** (`2024-11-21 01:10:50–01:12:50`) and **R002** (`2024-11-21 02:10:50–02:12:50`), stored in the original LARA `.txt` format (timestamp + three acceleration readings in `mg` at ~350 Hz native / ~320 Hz nominal).
  - Column order in the raw files (`C1`, `C2`, `C3`) corresponds to physical **Vertical (Z)**, **Transverse (Y)**, and **Longitudinal (X)** directions for this campaign.
  - Total size is ~20.3 MB (~2.0 MB per file), truncated strictly in duration from the full ~10-minute / ~50-minute campaign recordings to keep the repository lightweight without altering any acceleration values or timestamps.
- `junin_bridge_geometry.csv`: Deck coordinates (in meters) for the five sensor locations (`S1`–`S2` at *L*/4, `S3`–`S4` at *L*/2, `S5` at 3*L*/4).
- `run_example.py`: Self-contained script that runs synchronization, filtering, 4× zero-phase anti-aliased decimation, FDD-SVD, SSI-COV, and SSI-DATA cross-validation on both sample records.

## Running the Example

### Option 1 — Desktop GUI
1. Launch `python src/main.py` (or double-click `run_windows.bat` on Windows).
2. In **DATA**, select `example_data/junin_bridge_sample` as the data folder and choose any output folder (e.g., `example_output`).
3. In **PARAMETERS**, set **Number of sensors = 5** (or click **Auto-detect**), keep physical channel labels `Z / Y / X`, and optionally set **Decimation factor = 4** with **BR = 80**.
4. Click **Scan** and then **Process**.

### Option 2 — Command Line
```bash
python example_data/run_example.py
```

Outputs (Excel workbooks and PNG figures for `REGISTRO_001` and `REGISTRO_002`) are written to `example_output/`. Expected fundamental modes include the first antisymmetric vertical bending mode near **1.88 Hz**, the first symmetric vertical bending mode near **1.93 Hz**, and higher persistent modes around **3.65**, **3.80**, **4.35**, and **5.34 Hz**.
