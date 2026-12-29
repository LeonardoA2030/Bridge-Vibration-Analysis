"""Unit tests for deep-learning anomaly feature extraction and LSTM sequence helpers."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import lstm_model
import ml_models


class TestMLHelpers(unittest.TestCase):
    def test_record_spec_parsing(self) -> None:
        self.assertEqual(ml_models.AIConfig._record_spec_list("1-3, 5, 7-8"), [1, 2, 3, 5, 7, 8])
        self.assertEqual(ml_models.AIConfig._record_spec_list("4", single_as_prefix=True), [1, 2, 3, 4])

    def test_window_feature_extraction_shape(self) -> None:
        rng = np.random.default_rng(42)
        fs = 100.0
        y = rng.normal(0.0, 0.05, size=(3000, 15))
        feats, meta = ml_models.extract_window_features(y, fs, window_seconds=10.0, overlap=0.5, feature_set="complementary")
        self.assertEqual(feats.shape[1], 75)
        self.assertEqual(len(feats), len(meta))
        self.assertTrue(np.isfinite(feats).all())
        feats_leg, _ = ml_models.extract_window_features(y, fs, window_seconds=10.0, overlap=0.5, feature_set="legacy")
        self.assertEqual(feats_leg.shape, feats.shape)

    def test_lstm_baseline_comparison_table(self) -> None:
        recs = list(range(1, 21))
        vals = [1.88 + 0.005 * np.sin(r / 2.0) for r in recs]
        hist = pd.DataFrame({"Registro": recs, "f1": vals})
        val_df = lstm_model.result_table([13, 14, 15], vals[12:15], [1.88, 1.88, 1.88], "VALIDACIÓN (1 PASO)")
        fut_df = lstm_model.result_table([18, 19, 20], vals[17:20], [1.88, 1.88, 1.88], "PRONÓSTICO RECURSIVO")
        tbl = lstm_model.baseline_comparison_table(hist, val_df, fut_df, train_end=12, cutoff_record=17)
        self.assertIn("Persistence", set(tbl["Modelo"]))
        self.assertIn("Moving Average (MA-5)", set(tbl["Modelo"]))
        self.assertIn("Recursive MA-5", set(tbl["Modelo"]))

    def test_lstm_sequence_windows_respects_gaps(self) -> None:
        history = pd.DataFrame(
            {
                "Registro": [1, 2, 3, 4, 5, 6, 10, 11, 12],
                "f1": [1.88, 1.87, 1.89, 1.88, 1.87, 1.88, 1.90, 1.89, 1.88],
            }
        )
        clean = lstm_model.prepare_history(history)
        x, y, targets = lstm_model.sequence_windows(clean, length=3)
        self.assertEqual(x.shape, (3, 3))
        self.assertEqual(list(targets), [4, 5, 6])
        self.assertEqual(len(y), 3)


if __name__ == "__main__":
    unittest.main()
