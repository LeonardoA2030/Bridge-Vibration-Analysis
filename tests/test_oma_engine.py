"""Numerical tests for core Operational Modal Analysis (OMA) routines."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import channel_mapping as directions
import component_selection as components
import oma_engine as eng


def _synthetic_multichannel_signal(fs: float = 100.0, duration_s: float = 60.0, seed: int = 2026) -> np.ndarray:
    """Generate a 15-channel (5 triaxial sensors) multi-mode stochastic response."""
    rng = np.random.default_rng(seed)
    n = int(fs * duration_s)

    def single_mode(freq_hz: float, zeta: float = 0.015) -> np.ndarray:
        radius = np.exp(-zeta * 2.0 * np.pi * freq_hz / fs)
        x = lfilter([1.0], [1.0, -2.0 * radius * np.cos(2.0 * np.pi * freq_hz / fs), radius ** 2], rng.normal(size=n))
        return 0.1 * x / np.std(x)

    q1 = single_mode(3.0)
    q2 = single_mode(8.0)
    q3 = single_mode(13.0)
    weights = (1.0, 0.8, 0.5, -0.6, -0.9)
    return np.column_stack(
        [sig * w + rng.normal(0.0, 5e-4, size=n) for w in weights for sig in (q1, q2, q3)]
    )


class TestOMAEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = 100.0
        self.y = _synthetic_multichannel_signal(fs=self.fs, duration_s=60.0)
        self.cfg = eng.Config(
            num_sensors=5,
            fmin=0.5,
            fmax=20.0,
            br=12,
            ordmin=2,
            ordmax=24,
            eps_freq=0.05,
            eps_damp=0.5,
            mac_estable=0.80,
            damping_min=0.0,
            damping_max=0.20,
            ssi_data_br=20,
            ssi_data_max_columns=1500,
            ssi_data_eps_damp=0.5,
            dbscan_eps_local=0.15,
            dbscan_min_samples=2,
        )
        self.cfg.normalizar()

    def test_mac_properties(self) -> None:
        v1 = np.array([1.0, 0.5, -0.5, 0.2])
        v2 = np.array([-0.5, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(eng.mac(v1, v1), 1.0, places=10)
        self.assertAlmostEqual(eng.mac(v1, -2.5 * v1), 1.0, places=10)
        self.assertLess(eng.mac(v1, v2), 0.1)

    def test_signal_filtering_preserves_shape(self) -> None:
        filtered = eng.preparar_matriz_oma(self.y, self.fs, self.cfg)
        self.assertEqual(filtered.shape, self.y.shape)
        self.assertTrue(np.isfinite(filtered).all())

    def test_fdd_recovers_synthetic_modes(self) -> None:
        curves, peaks = eng.obtener_fdd_svd(self.y, self.fs, self.cfg)
        self.assertFalse(peaks.empty)
        self.assertIn("SV1", curves.columns)
        detected = peaks["Frecuencia_FDD_Hz"].to_numpy(dtype=float)
        for target_hz in (3.0, 8.0, 13.0):
            self.assertLess(np.min(np.abs(detected - target_hz)), 0.25)

    def test_ssicov_and_ssidata_identify_synthetic_modes(self) -> None:
        poles_cov, vecs_cov = eng.construir_estabilizacion(self.y, self.fs, self.cfg)
        self.assertFalse(poles_cov.empty)
        stable_cov = poles_cov[poles_cov["Estable"]]
        self.assertGreater(len(stable_cov), 5)

        poles_data, _ = eng.construir_estabilizacion_ssidata(self.y, self.fs, self.cfg)
        self.assertFalse(poles_data.empty)
        stable_data = poles_data[poles_data["Estable"]]
        self.assertGreater(len(stable_data), 5)

        for target_hz in (3.0, 8.0, 13.0):
            self.assertLess(np.min(np.abs(stable_cov["Frecuencia_Hz"].to_numpy() - target_hz)), 0.25)
            self.assertLess(np.min(np.abs(stable_data["Frecuencia_Hz"].to_numpy() - target_hz)), 0.25)

    def test_component_selection_and_expansion(self) -> None:
        self.cfg.analysis_components = "X"
        sub = components.select(self.y, self.cfg)
        self.assertEqual(sub.shape, (self.y.shape[0], 5))
        expanded = components.expand_vectors([np.ones(5)], self.cfg)
        self.assertEqual(len(expanded[0]), 15)
        self.assertEqual(np.sum(np.isfinite(expanded[0])), 5)
        self.assertEqual(np.sum(np.isnan(expanded[0])), 10)

    def test_channel_mapping_permutation(self) -> None:
        mapping = {"X": "Vertical", "Y": "Transversal", "Z": "Longitudinal"}
        raw = np.arange(1.0, 16.0)
        disp = directions.global_displacements(raw, mapping)
        self.assertEqual(disp.shape, (5, 3))
        np.testing.assert_array_equal(disp[:, 2], raw[0::3])
        np.testing.assert_array_equal(disp[:, 1], raw[1::3])
        np.testing.assert_array_equal(disp[:, 0], raw[2::3])


    def test_decimation_reduces_rate_and_preserves_modes(self) -> None:
        y_dec, fs_dec = eng.decimar_matriz_oma(self.y, self.fs, factor=2, fmax=20.0)
        self.assertAlmostEqual(fs_dec, 50.0)
        self.assertEqual(y_dec.shape[1], self.y.shape[1])
        self.assertTrue(np.isfinite(y_dec).all())
        with self.assertRaises(ValueError):
            eng.decimar_matriz_oma(self.y, self.fs, factor=4, fmax=20.0)


if __name__ == "__main__":
    unittest.main()
