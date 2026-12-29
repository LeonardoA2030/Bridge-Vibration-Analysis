"""Desktop entry point for Bridge Vibration Analysis."""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

from _version import __version__


def user_data_dir() -> Path:
    """Return a writable per-user directory for logs and Matplotlib cache."""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    folder = Path(base) / "BridgeVibrationAnalysis"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _configure_runtime() -> tuple[Path, object]:
    data_dir = user_data_dir()
    log_dir = data_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(data_dir / "matplotlib"))
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    log_path = log_dir / "application.log"
    log_stream = log_path.open("a", encoding="utf-8", buffering=1)
    if getattr(sys, "frozen", False):
        sys.stdout = log_stream
        sys.stderr = log_stream
    return log_path, log_stream


def main() -> int:
    log_path, log_stream = _configure_runtime()
    try:
        from gui_app import BridgeOMAApp

        app = BridgeOMAApp()
        icon = Path(__file__).resolve().parent / "assets" / "bridge.ico"
        if icon.exists():
            try:
                app.iconbitmap(default=str(icon))
            except Exception:
                pass
        app.mainloop()
        return 0
    except Exception:
        traceback.print_exc(file=log_stream)
        try:
            import tkinter as tk
            from tkinter import messagebox

            root = tk.Tk()
            root.withdraw()
            messagebox.showerror(
                f"Bridge Vibration Analysis {__version__}",
                f"An unexpected error occurred during startup.\n\nSee log file:\n{log_path}",
            )
            root.destroy()
        except Exception:
            pass
        return 1
    finally:
        log_stream.close()


if __name__ == "__main__":
    raise SystemExit(main())
