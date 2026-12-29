"""Smoke tests for the desktop Tkinter application and publication figure export."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import gui_app
import gui_theme
import plot_export


class TestGUISmoke(unittest.TestCase):
    def test_app_startup_themes_and_exports(self) -> None:
        app = gui_app.BridgeOMAApp()
        app.withdraw()
        try:
            app.update_idletasks()
            self.assertEqual(app.title(), gui_app.APP_NAME)
            for name in gui_theme.PALETTES:
                gui_theme.apply_theme(app, name)

            poles = pd.DataFrame({"Frecuencia_Hz": [1.87, 1.88], "Orden": [10, 20], "Estable": [False, True]})
            modes = pd.DataFrame({"Frecuencia_Hz": [1.88]})
            fdd = pd.DataFrame({"Frecuencia_FDD_Hz": [1.885]})
            plot_export.draw_stabilization(app.ssi_plot, poles, modes, fdd, 1, 120, 0.5, 20.0)
            app.ssi_plot.canvas.draw()

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                png_4k = tmp_path / "export_4k.png"
                plot_export.export_figure(app.ssi_plot, png_4k, resolution="4k")
                with Image.open(png_4k) as img:
                    self.assertEqual(img.size, (3840, 2160))

                svg_article = tmp_path / "article.svg"
                plot_export.export_article_figure(app.ssi_plot, svg_article, 140, 80)
                self.assertGreater(svg_article.stat().st_size, 500)
        finally:
            app.destroy()


if __name__ == "__main__":
    unittest.main()
