"""Reproducible quickstart demo on the Junin Bridge sample dataset.

Runs multi-sensor synchronization, signal conditioning, FDD-SVD, SSI-COV
(with 4x zero-phase anti-aliased decimation), and SSI-DATA cross-validation
on the two bundled 120-second field excerpts (5 triaxial LARA sensors).

Usage:
    python example_data/run_example.py
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import oma_engine as eng


def main():
    sample_dir = REPO_ROOT / "example_data" / "junin_bridge_sample"
    geometry_csv = REPO_ROOT / "example_data" / "junin_bridge_geometry.csv"
    out_dir = REPO_ROOT / "example_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = eng.Config(
        base_dir=str(sample_dir),
        out_dir=str(out_dir),
        num_sensors=5,
        fmin=0.5,
        fmax=20.0,
        br=80,
        ordmin=2,
        ordmax=120,
        decimation_factor=4,
        usar_ssi_data=True,
        ssi_data_br=80,
        usar_detrend=True,
        usar_butterworth=True,
        butter_order=4,
        usar_wavelet=False,
        usar_savgol=False,
        usar_kalman=False,
        usar_mckf=False,
        cluster_method="DBSCAN",
        dbscan_eps_local=0.20,
        dbscan_min_samples=3,
        analysis_components="XYZ",
    )
    cfg.normalizar()

    print(f"Scanning sample dataset: {sample_dir}")
    sens = eng.listar_archivos_sensores(str(sample_dir), num_sensors=5)
    groups = eng.emparejar_archivos(sens, min_overlap=10.0)
    print(f"Paired {len(groups)} sample record(s) across 5 triaxial sensors.")

    results = []
    for idx, grp in enumerate(groups, start=1):
        print(f"\n--- Running OMA on Sample Record {idx:03d} ({grp['overlap']:.1f} s overlap) ---")
        res = eng.analizar_grupo(
            grp,
            numero=idx,
            cfg=cfg,
            logger=print,
            geometria_path=str(geometry_csv),
        )
        results.append(res)
        df_modes = res.get("modos")
        if df_modes is not None and len(df_modes):
            cols = [c for c in ["Modo", "Frecuencia_Hz", "Amortiguamiento_%", "Polos"] if c in df_modes.columns]
            print(f"\nIdentified SSI-COV modes (Record {idx:03d}):")
            print(df_modes[cols].to_string(index=False))

    print(f"\nDone. Excel workbooks and plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
