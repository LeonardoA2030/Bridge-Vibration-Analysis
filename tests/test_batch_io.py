"""Unit tests for atomic JSON checkpointing, error logging, and Excel formatting."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import batch_io
import excel_formatting


class TestBatchIOAndExcel(unittest.TestCase):
    def test_atomic_json_write_and_backup_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            batch_io.write_json_atomic(path, {"1": {"status": "OK"}}, backup=True)
            batch_io.write_json_atomic(path, {"1": {"status": "OK"}, "2": {"status": "OK"}}, backup=True)

            loaded, note = batch_io.read_history(path)
            self.assertIsNone(note)
            self.assertEqual(sorted(loaded.keys()), ["1", "2"])

            # Corrupt primary file and confirm automatic recovery from .bak
            path.write_text("{corrupt json", encoding="utf-8")
            recovered, recovery_note = batch_io.read_history(path)
            self.assertIsNotNone(recovery_note)
            self.assertEqual(sorted(recovered.keys()), ["1"])

    def test_error_log_and_workbook_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            err_path = batch_io.save_error(tmp_path, 7, RuntimeError("sample failure"))
            lines = err_path.read_text(encoding="utf-8").splitlines()
            payload = json.loads(lines[-1])
            self.assertEqual(payload["record"], 7)
            self.assertEqual(payload["type"], "RuntimeError")

            xlsx_path = tmp_path / "sample.xlsx"
            df = pd.DataFrame({"Registro": [1, 2], "Frecuencia_Hz": [1.88, 1.93], "Estado_IA": ["NORMAL", "ALERT"]})
            excel_formatting.write_report(xlsx_path, {"Resumen": df})
            self.assertTrue(batch_io.result_workbook_is_valid(xlsx_path))


if __name__ == "__main__":
    unittest.main()
