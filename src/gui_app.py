# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import json
import glob
import gc
import threading
import traceback
import time
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.animation import FuncAnimation, PillowWriter

import oma_engine as eng
import channel_mapping as directions
import component_selection as components
import results_panel
import batch_io
import fdd_labels
import ml_models as ai
from gui_extensions import ResultsLayoutMixin, FixedPane, with_export_toolbar
from gui_theme import enable_windows_dpi, configure_styles, install_theme_control, ScrollPage

enable_windows_dpi()


APP_NAME = "Bridge Vibration Analysis"
MANIFEST = "historial_procesamiento_v279.json"


# Default dark color palette
DARK_BG = "#070B12"
DARK_PANEL = "#0D1320"
DARK_PANEL_2 = "#111827"
DARK_INPUT = "#172033"
DARK_BORDER = "#263247"
DARK_TEXT = "#E6EDF7"
DARK_MUTED = "#93A4BD"
ACCENT = "#2F81F7"
ACCENT_ACTIVE = "#58A6FF"
SUCCESS = "#2EA043"
WARNING = "#D29922"
DANGER = "#F85149"


PROCESS_PHASES = [
    ("LECTURA", "1. READING", 5),
    ("SINCRONIZACION", "2. SYNCHRONIZATION", 12),
    ("CALIBRACION", "3. CALIBRATION", 20),
    ("FILTRADO", "4. FILTERING", 30),
    ("WELCH", "5. WELCH", 40),
    ("FDD", "6. FDD-SVD", 50),
    ("SSI_COV", "7. SSI-COV", 62),
    ("SSI_DATA", "8. SSI-DATA", 70),
    ("CLUSTERING", "9. DB/HDBSCAN", 76),
    ("MODOS_MAC", "10. MODES/MAC", 84),
    ("IA", "11. AI", 95),
    ("EXPORTACION", "12. EXPORT", 98),
    ("FINALIZADO", "13. COMPLETED", 100),
]
PROCESS_PHASE_INDEX = {key: i for i, (key, _, _) in enumerate(PROCESS_PHASES)}


class PlotPanel(ttk.Frame):
    def __init__(self, parent, projection=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(8, 5), dpi=100, facecolor=DARK_PANEL)
        self.ax = self.fig.add_subplot(111, projection=projection)
        self._dark_axes(self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        widget = self.canvas.get_tk_widget()
        widget.configure(background=DARK_PANEL, highlightthickness=0)
        widget.pack(fill="both", expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.update()
        try:
            self.toolbar.configure(background=DARK_PANEL_2)
            for child in self.toolbar.winfo_children():
                try:
                    child.configure(background=DARK_PANEL_2)
                except Exception:
                    pass
        except Exception:
            pass
        self.toolbar.pack(fill="x")

    def _dark_axes(self, ax):
        try:
            ax.set_facecolor(DARK_PANEL)
            ax.tick_params(colors=DARK_TEXT)
            ax.xaxis.label.set_color(DARK_TEXT)
            ax.yaxis.label.set_color(DARK_TEXT)
            ax.title.set_color(DARK_TEXT)
            for spine in ax.spines.values():
                spine.set_color(DARK_BORDER)
            if hasattr(ax, "zaxis"):
                ax.zaxis.label.set_color(DARK_TEXT)
        except Exception:
            pass

    def reset(self, projection=None):
        self.fig.clear()
        self.fig.patch.set_facecolor(DARK_PANEL)
        self.ax = self.fig.add_subplot(111, projection=projection)
        self._dark_axes(self.ax)
        return self.ax

    def draw(self):
        self._dark_axes(self.ax)
        try:
            leg = self.ax.get_legend()
            if leg is not None:
                leg.get_frame().set_facecolor(DARK_PANEL_2)
                leg.get_frame().set_edgecolor(DARK_BORDER)
                for t in leg.get_texts():
                    t.set_color(DARK_TEXT)
        except Exception:
            pass
        try:
            self.fig.tight_layout()
        except Exception:
            pass
        self.canvas.draw_idle()


PlotPanel = with_export_toolbar(PlotPanel)


class _BaseOMAApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_NAME)
        self.geometry("1500x900")
        self.minsize(1180, 740)

        self.vars = {}
        self.groups = []
        self.results = {}
        self.signal_cache = {}
        # Bounded GUI caches: prevent 131 long records from accumulating in RAM.
        # Results remain safely stored in each record Excel and are reloaded on demand.
        self._result_cache_limit = 3
        self._signal_cache_limit = 1
        self.manifest = {}
        self.animating = False
        self.anim_job = None
        self.current_project_file = ""

        # Interactive processing state
        self.stop_after_current = False
        self.processing_active = False
        self.processing_total = 0
        self.processing_completed = 0
        self.scanning_active = False

        # Responsive tab navigation
        self.tab_refresh_job = None
        self.last_selected_tab = None

        # Safe pause: SET = running / CLEAR = wait at phase checkpoint
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.pause_requested = False
        self.pause_active = False
        self.pause_next_phase = ""

        # Timing / ETA
        self.processing_start_ts = None
        self.record_start_ts = None
        self.current_pause_started_ts = None
        self.processing_pause_seconds = 0.0
        self.record_pause_seconds = 0.0
        self.record_durations = []
        self.current_record_percent_value = 0.0
        self.current_queue_pos = 0
        self.current_queue_total = 0
        self.eta_update_job = None

        # FDD temporal / video
        self.fdd_video_frames = []
        self.fdd_video_rows = []
        self.fdd_video_record = None
        self.fdd_video_index = 0
        self.fdd_video_playing = False
        self.fdd_video_job = None
        self.fdd_video_calculating = False

        # SSI-COV temporal / sliding-window evolution
        self.ssi_time_frames = []
        self.ssi_time_rows = []
        self.ssi_time_record = None
        self.ssi_time_index = 0
        self.ssi_time_playing = False
        self.ssi_time_job = None
        self.ssi_time_calculating = False

        self.configure(bg=DARK_BG)
        self._style()
        self._header()
        self._tabs()
        self._set_defaults()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # UI BASE

    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass

        # Base
        st.configure(".", background=DARK_BG, foreground=DARK_TEXT, fieldbackground=DARK_INPUT)
        st.configure("TFrame", background=DARK_BG)
        st.configure("TLabel", background=DARK_BG, foreground=DARK_TEXT)
        st.configure("Title.TLabel", background=DARK_BG, foreground="#FFFFFF", font=("Segoe UI", 16, "bold"))

        # LabelFrames
        st.configure(
            "TLabelframe",
            background=DARK_BG,
            foreground=DARK_TEXT,
            bordercolor=DARK_BORDER,
            lightcolor=DARK_BORDER,
            darkcolor=DARK_BORDER
        )
        st.configure(
            "TLabelframe.Label",
            background=DARK_BG,
            foreground=ACCENT_ACTIVE,
            font=("Segoe UI", 9, "bold")
        )
        st.configure(
            "Section.TLabelframe.Label",
            background=DARK_BG,
            foreground=ACCENT_ACTIVE,
            font=("Segoe UI", 10, "bold")
        )

        # Inputs
        st.configure(
            "TEntry",
            fieldbackground=DARK_INPUT,
            foreground=DARK_TEXT,
            insertcolor=DARK_TEXT,
            bordercolor=DARK_BORDER
        )
        st.configure(
            "TCombobox",
            fieldbackground=DARK_INPUT,
            background=DARK_INPUT,
            foreground=DARK_TEXT,
            arrowcolor=DARK_TEXT,
            bordercolor=DARK_BORDER
        )
        st.map(
            "TCombobox",
            fieldbackground=[("readonly", DARK_INPUT)],
            foreground=[("readonly", DARK_TEXT)],
            selectbackground=[("readonly", DARK_INPUT)],
            selectforeground=[("readonly", DARK_TEXT)]
        )
        st.configure(
            "TSpinbox",
            fieldbackground=DARK_INPUT,
            foreground=DARK_TEXT,
            arrowcolor=DARK_TEXT
        )
        st.configure("TCheckbutton", background=DARK_BG, foreground=DARK_TEXT)
        st.map("TCheckbutton", background=[("active", DARK_BG)])

        # Buttons
        st.configure(
            "TButton",
            background=DARK_PANEL_2,
            foreground=DARK_TEXT,
            bordercolor=DARK_BORDER,
            padding=(9, 5)
        )
        st.map(
            "TButton",
            background=[("active", "#1D2A3D"), ("pressed", "#23324A")],
            foreground=[("active", "#FFFFFF")]
        )
        st.configure("Bold.TButton", background=ACCENT, foreground="#FFFFFF", font=("Segoe UI", 9, "bold"))
        st.map("Bold.TButton", background=[("active", ACCENT_ACTIVE)])

        # Notebook / tabs
        st.configure("TNotebook", background=DARK_BG, borderwidth=0)
        st.configure(
            "TNotebook.Tab",
            background=DARK_PANEL_2,
            foreground=DARK_MUTED,
            padding=(12, 7),
            font=("Segoe UI", 9, "bold")
        )
        st.map(
            "TNotebook.Tab",
            background=[("selected", "#16243A"), ("active", "#121D2E")],
            foreground=[("selected", "#FFFFFF"), ("active", DARK_TEXT)]
        )

        # Tables
        st.configure(
            "Treeview",
            background=DARK_PANEL,
            fieldbackground=DARK_PANEL,
            foreground=DARK_TEXT,
            rowheight=25,
            bordercolor=DARK_BORDER
        )
        st.map(
            "Treeview",
            background=[("selected", "#204A7A")],
            foreground=[("selected", "#FFFFFF")]
        )
        st.configure(
            "Treeview.Heading",
            background=DARK_PANEL_2,
            foreground=ACCENT_ACTIVE,
            font=("Segoe UI", 9, "bold"),
            relief="flat"
        )
        st.map("Treeview.Heading", background=[("active", "#1A2940")])

        # Progress
        st.configure(
            "Horizontal.TProgressbar",
            troughcolor=DARK_INPUT,
            background=ACCENT,
            bordercolor=DARK_BORDER,
            lightcolor=ACCENT,
            darkcolor=ACCENT
        )

    def _v(self, key, value="", boolean=False):
        if key not in self.vars:
            self.vars[key] = tk.BooleanVar(value=bool(value)) if boolean or isinstance(value, bool) else tk.StringVar(value=str(value))
        return self.vars[key]

    def _header(self):
        top = ttk.Frame(self, padding=(10, 8))
        top.pack(fill="x")

        ttk.Label(top, text=APP_NAME.upper(), style="Title.TLabel").pack(anchor="center")

        bar = ttk.Frame(top)
        bar.pack(fill="x", pady=(8, 0))

        ttk.Label(bar, text="Record:").pack(side="left")
        self.record_var = tk.StringVar(value="1")
        self.record_combo = ttk.Combobox(bar, textvariable=self.record_var, state="readonly", width=8)
        self.record_combo.pack(side="left", padx=(4, 14))
        self.record_combo.bind("<<ComboboxSelected>>", self._record_combo_selected)

        ttk.Label(bar, text="View channel:").pack(side="left")
        self.axis_var = tk.StringVar(value="XYZ")
        self.axis_combo = ttk.Combobox(
            bar, textvariable=self.axis_var, state="readonly",
            values=["X", "Y", "Z", "XYZ"], width=10
        )
        self.axis_combo.pack(side="left", padx=(4, 14))
        self.axis_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh_active_tab())
        directions.install_view_labels(self, directions.mapping_from_config(eng.Config()))

        self.axis_direction_summary = tk.StringVar(value="Assumed orientation · editable in PARAMETERS")
        ttk.Label(bar, text="Status:").pack(side="left")
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(bar, textvariable=self.status_var).pack(side="left", padx=(4, 12))

        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=220)
        self.progress.pack(side="right")

    def _tabs(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        names = [
            ("inicio", "HOME"),
            ("datos", "DATA"),
            ("parametros", "PARAMETERS"),
            ("procesamiento", "PROCESSING"),
            ("filtrado", "FILTERING"),
            ("fdd", "FDD"),
            ("ssi", "SSI"),
            ("modos", "3D MODES"),
            ("mac", "MAC"),
            ("ia", "AI"),
            ("historico", "HISTORY"),
            ("resultados", "RESULTS"),
        ]
        self.tab = {}
        for key, title in names:
            frame = ttk.Frame(self.nb, padding=8)
            self.tab[key] = frame
            self.nb.add(frame, text=title)

        self._build_inicio()
        self._build_datos()
        self._build_parametros()
        self._build_procesamiento()
        self._build_filtrado()
        self._build_fdd()
        self._build_ssi()
        self._build_modos()
        self._build_mac()
        self._build_ia()
        self._build_historico()
        self._build_resultados()

    def _set_defaults(self):
        cfg = eng.Config()
        defaults = {
            "project_name": "Bridge Monitoring Project",
            "project_structure": "",
            "project_location": "",
            "project_responsible": "",
            "project_date": datetime.now().strftime("%Y-%m-%d"),
            "project_notes": "",
            "base_dir": "",
            "out_dir": "",
            "geometry_path": "",
            "traslape": cfg.traslape_min_seg,
            "max_seconds": cfg.max_seconds,
            "fmin": cfg.fmin,
            "fmax": cfg.fmax,
            "br": cfg.br,
            "decimation_factor": cfg.decimation_factor,
            "ordmin": cfg.ordmin,
            "ordmax": cfg.ordmax,
            "ssi_data_enabled": cfg.usar_ssi_data,
            "ssi_data_br": cfg.ssi_data_br,
            "ssi_data_max_columns": cfg.ssi_data_max_columns,
            "ssi_data_eps_damp": cfg.ssi_data_eps_damp,
            "ssi_data_match_freq_pct": cfg.ssi_data_match_freq_pct,
            "ssi_data_match_mac": cfg.ssi_data_match_mac,
            "eps_freq": cfg.eps_freq,
            "eps_damp": cfg.eps_damp,
            "mac": cfg.mac_estable,
            "damp_min": cfg.damping_min,
            "damp_max": cfg.damping_max,
            "fdd_sv": cfg.fdd_n_singulares,
            "fdd_prom": cfg.fdd_prominence_factor,
            "fdd_sep": cfg.fdd_min_separacion_hz,
            "dbscan_eps": cfg.dbscan_eps_local,
            "dbscan_min": cfg.dbscan_min_samples,
            "hdb_min_cluster": cfg.hdbscan_min_cluster_size,
            "hdb_min_samples": cfg.hdbscan_min_samples,
            "hdb_epsilon": cfg.hdbscan_cluster_selection_epsilon,
            "global_freq_rule": cfg.global_frequency_rule,
            "global_eps_hz": cfg.tolerancia_agrupamiento_modal_hz,
            "global_eps_pct": cfg.tolerancia_agrupamiento_modal_pct,
            "global_mac_min": cfg.mac_agrupamiento_global,
            "global_use_mac": cfg.usar_mac_agrupamiento_global,
            "global_one_per_record": cfg.un_modo_por_registro_global,
            "definitive_min_persistence_pct": cfg.definitive_min_persistence_pct,
            "definitive_min_cross_record_mac": cfg.definitive_min_cross_record_mac,
            "definitive_min_ssi_data_validation_pct": cfg.definitive_min_ssi_data_validation_pct,
            "definitive_min_fdd_validation_pct": cfg.definitive_min_fdd_validation_pct,
            "definitive_max_cv_f_pct": cfg.definitive_max_cv_f_pct,
            "num_sensors": cfg.num_sensors,
            "orientation_swap_sensors": cfg.orientation_swap_sensors,
            "analysis_components": cfg.analysis_components,
            "component_output_root": "",
            "calculate_four_components": True,
            "axis_x_direction": cfg.axis_x_direction,
            "axis_y_direction": cfg.axis_y_direction,
            "axis_z_direction": cfg.axis_z_direction,
            "axis_direction_status": cfg.axis_direction_status,
            "axis_direction_note": cfg.axis_direction_note,

            # Filtros opcionales
            "filter_detrend": cfg.usar_detrend,
            "filter_wavelet": cfg.usar_wavelet,
            "filter_savgol": cfg.usar_savgol,
            "filter_kalman": cfg.usar_kalman,
            "filter_mckf": cfg.usar_mckf,
            "filter_butter": cfg.usar_butterworth,
            "butter_order": cfg.butter_order,
            "wavelet_name": cfg.wavelet_name,
            "wavelet_level": cfg.wavelet_level,
            "wavelet_threshold": cfg.wavelet_threshold_scale,
            "savgol_window": cfg.savgol_window,
            "savgol_poly": cfg.savgol_polyorder,
            "kalman_q": cfg.kalman_q_factor,
            "kalman_r": cfg.kalman_r_factor,
            "mckf_q": cfg.mckf_q_factor,
            "mckf_r": cfg.mckf_r_factor,
            "mckf_sigma": cfg.mckf_sigma_factor,
            "mckf_iterations": cfg.mckf_iterations,

            # optional advanced AI
            "ai_enabled": False,
            "ai_autoencoder": True,
            "ai_lstm": False,
            "ai_window_seconds": 10.0,
            "ai_overlap": 0.50,
            "ai_epochs": 100,
            "ai_batch": 32,
            "ai_latent": 8,
            "ai_threshold_pct": 95.0,
            "ai_critical_threshold_pct": 99.0,
            "ai_analysis_records": "52-131",
            "ai_baseline_records": "1-40",
            "ai_validation_records": "41-51",
            "ai_max_windows_per_record": 120,
            "ai_detect_peaks": True,
            "ai_peak_prominence": 0.12,
            "ai_peak_distance": 2,
            "ai_peak_above_threshold": True,
            "ai_lstm_seq": 5,
            "ai_lstm_epochs": 100,

            # SSI-COV time evolution
            "ssi_time_window": 60.0,
            "ssi_time_step": 30.0,
            "ssi_time_fps": 2.0,
        }
        for k, v in defaults.items():
            if k in self.vars:
                self.vars[k].set(str(v))
        self.vars["orient_real"].set(cfg.corregir_orientacion_real)
        self.vars["cluster_method"].set("DBSCAN")
        self._rebuild_sensor_factor_grid()
        for key, value in {
            "filter_detrend": bool(cfg.usar_detrend),
            "filter_wavelet": bool(cfg.usar_wavelet),
            "filter_savgol": bool(cfg.usar_savgol),
            "filter_kalman": bool(cfg.usar_kalman),
            "filter_mckf": bool(cfg.usar_mckf),
            "filter_butter": bool(cfg.usar_butterworth),
            "ssi_data_enabled": bool(cfg.usar_ssi_data),
            "ai_enabled": False,
            "ai_autoencoder": True,
            "ai_lstm": False,
            "ai_detect_peaks": True,
            "ai_peak_above_threshold": True,
        }.items():
            if key in self.vars:
                try:
                    self.vars[key].set(value)
                except Exception:
                    pass

    # HOME

    def _metric_card(self, parent, title, col):
        box = ttk.LabelFrame(parent, text=title, padding=12)
        box.grid(row=0, column=col, sticky="nsew", padx=5)
        val = tk.StringVar(value="0")
        ttk.Label(box, textvariable=val, font=("Segoe UI", 18, "bold")).pack()
        parent.columnconfigure(col, weight=1)
        return val

    def _build_inicio(self):
        tab = self.tab["inicio"]
        hero = ttk.Frame(tab, padding=20)
        hero.pack(fill="both", expand=True)

        ttk.Label(hero, text="Dynamic monitoring and operational modal analysis", font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(
            hero,
            text="N sensors × 3 axes · optional filters · Welch/FDD · SSI-COV/SSI-DATA · DBSCAN/HDBSCAN · MAC · AI · history",
            wraplength=1200, font=("Segoe UI", 11)
        ).pack(anchor="w", pady=(6, 14))

        cards = ttk.Frame(hero)
        cards.pack(fill="x")
        self.m_groups = self._metric_card(cards, "Detected records", 0)
        self.m_pending = self._metric_card(cards, "New / modified", 1)
        self.m_processed = self._metric_card(cards, "Processed", 2)
        self.m_modes = self._metric_card(cards, "Global modes", 3)

        actions = ttk.LabelFrame(hero, text="Quick actions", style="Section.TLabelframe", padding=12)
        actions.pack(fill="x", pady=18)
        ttk.Button(actions, text="Scan data", command=self.scan_data).pack(side="left", padx=5)
        ttk.Button(actions, text="Process new/modified", command=lambda: self.start_processing("changed"), style="Bold.TButton").pack(side="left", padx=5)
        ttk.Button(actions, text="Process selected", command=lambda: self.start_processing("selected")).pack(side="left", padx=5)
        ttk.Button(actions, text="Process all", command=lambda: self.start_processing("all")).pack(side="left", padx=5)
        ttk.Button(actions, text="Continue saved plan", command=lambda: batch_io.continue_plan(self)).pack(side="left", padx=4)
        ttk.Button(actions, text="Open results folder", command=self.open_output).pack(side="left", padx=5)

        info = ttk.LabelFrame(hero, text="Project Information", style="Section.TLabelframe", padding=12)
        info.pack(fill="both", expand=True)

        fields = [
            ("Project name:", "project_name"),
            ("Bridge / structure:", "project_structure"),
            ("Location:", "project_location"),
            ("Responsible:", "project_responsible"),
            ("Date:", "project_date"),
            ("Notes:", "project_notes"),
        ]
        for r, (label, key) in enumerate(fields):
            ttk.Label(info, text=label).grid(row=r, column=0, sticky="w", pady=4)
            ttk.Entry(info, textvariable=self._v(key), width=82).grid(row=r, column=1, columnspan=4, sticky="ew", padx=(8, 4), pady=4)

        info.columnconfigure(1, weight=1)

        buttons = ttk.Frame(info)
        buttons.grid(row=len(fields), column=0, columnspan=5, sticky="w", pady=(10, 4))
        ttk.Button(buttons, text="Save Project", command=self.save_project).pack(side="left", padx=(0, 6))
        ttk.Button(buttons, text="Load Project", command=self.load_project).pack(side="left", padx=6)
        ttk.Button(buttons, text="Export Settings Summary", command=self.export_settings_summary).pack(side="left", padx=6)

        self.project_status_var = tk.StringVar(value="No project file saved yet")
        ttk.Label(info, textvariable=self.project_status_var, style="Note.TLabel").grid(
            row=len(fields)+1, column=0, columnspan=5, sticky="w", pady=(4, 0)
        )


    # PROJECT CONFIGURATION

    @staticmethod
    def _slug(text):
        raw = str(text or "project").strip()
        safe = "".join(ch if (ch.isalnum() or ch in "-_ ") else "_" for ch in raw)
        safe = "_".join(safe.split())
        return safe[:80] or "project"

    def _selected_records_snapshot(self):
        out = {"data_tab": [], "processing_tab": []}
        try:
            for iid in self.data_tree.selection():
                vals = self.data_tree.item(iid, "values")
                if vals:
                    out["data_tab"].append(int(vals[0]))
        except Exception:
            pass
        try:
            for iid in self.proc_tree.selection():
                vals = self.proc_tree.item(iid, "values")
                if vals:
                    out["processing_tab"].append(int(vals[0]))
        except Exception:
            pass
        out["data_tab"] = sorted(set(out["data_tab"]))
        out["processing_tab"] = sorted(set(out["processing_tab"]))
        return out

    def _collect_project_config(self):
        settings = {}
        for key, var in self.vars.items():
            try:
                settings[key] = var.get()
            except Exception:
                settings[key] = str(var)

        sensor_factors = []
        for i, var in enumerate(getattr(self, "sensor_factor_vars", []), start=1):
            try:
                sensor_factors.append({"sensor": f"S{i}", "factor": var.get()})
            except Exception:
                sensor_factors.append({"sensor": f"S{i}", "factor": "1.000"})

        groups_summary = []
        for idx, group in enumerate(getattr(self, "groups", []), start=1):
            try:
                items = group.get("items", []) if isinstance(group, dict) else []
                groups_summary.append({
                    "record": idx,
                    "files": [str(x.get("path", "")) for x in items if isinstance(x, dict)],
                })
            except Exception:
                pass

        return {
            "schema": "bridge_modal_analysis_project_config_v1",
            "application": APP_NAME,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "project_information": {
                "project_name": settings.get("project_name", ""),
                "bridge_structure": settings.get("project_structure", ""),
                "location": settings.get("project_location", ""),
                "responsible": settings.get("project_responsible", ""),
                "date": settings.get("project_date", ""),
                "notes": settings.get("project_notes", ""),
            },
            "session": {
                "active_record": self.record_var.get() if hasattr(self, "record_var") else "1",
                "axis": self.axis_var.get() if hasattr(self, "axis_var") else "XYZ",
                "selected_records": self._selected_records_snapshot(),
                "detected_records": len(getattr(self, "groups", [])),
            },
            "app_settings": settings,
            "sensor_sensitivity": sensor_factors,
            "detected_record_files": groups_summary,
        }

    def _project_summary_text(self, data):
        p = data.get("project_information", {})
        st = data.get("app_settings", {})
        sess = data.get("session", {})
        sens = data.get("sensor_sensitivity", [])

        def yn(key):
            return "ON" if bool(st.get(key, False)) else "OFF"

        lines = [
            "BRIDGE VIBRATION ANALYSIS - PROJECT CONFIGURATION",
            "=" * 56,
            f"Saved at: {data.get('saved_at', '')}",
            "",
            "PROJECT INFORMATION",
            "-------------------",
            f"Project name: {p.get('project_name', '')}",
            f"Bridge / structure: {p.get('bridge_structure', '')}",
            f"Location: {p.get('location', '')}",
            f"Responsible: {p.get('responsible', '')}",
            f"Date: {p.get('date', '')}",
            f"Notes: {p.get('notes', '')}",
            "",
            "DATA SOURCE",
            "-----------",
            f"Base folder: {st.get('base_dir', '')}",
            f"Output folder: {st.get('out_dir', '')}",
            f"Geometry CSV: {st.get('geometry_path', '')}",
            f"Minimum overlap (s): {st.get('traslape', '')}",
            f"Max seconds / record: {st.get('max_seconds', '')}",
            f"Number of sensors: {st.get('num_sensors', '')}",
            f"Y/Z swapped sensors: {st.get('orientation_swap_sensors', '')}",
            f"Channel X direction: {st.get('axis_x_direction', 'Sin asignar')}",
            f"Channel Y direction: {st.get('axis_y_direction', 'Sin asignar')}",
            f"Channel Z direction: {st.get('axis_z_direction', 'Sin asignar')}",
            f"Declared orientation: {st.get('axis_direction_status', 'No confirmada')}",
            f"Orientation note: {st.get('axis_direction_note', '')}",
            f"Correct physical orientation: {yn('orient_real')}",
            f"Active axis: {sess.get('axis', '')}",
            f"Active record: {sess.get('active_record', '')}",
            "Sensor sensitivity factors: " + ", ".join(f"{x.get('sensor')}={x.get('factor')}" for x in sens),
            "",
            "SSI-COV / FDD",
            "-------------",
            f"FMIN (Hz): {st.get('fmin', '')}",
            f"FMAX (Hz): {st.get('fmax', '')}",
            f"BR: {st.get('br', '')}",
            f"ORDMIN: {st.get('ordmin', '')}",
            f"ORDMAX: {st.get('ordmax', '')}",
            f"EPS_FREQ: {st.get('eps_freq', '')}",
            f"EPS_DAMP: {st.get('eps_damp', '')}",
            f"Stable MAC: {st.get('mac', '')}",
            f"Damping min: {st.get('damp_min', '')}",
            f"Damping max: {st.get('damp_max', '')}",
            f"FDD SV: {st.get('fdd_sv', '')}",
            f"FDD prominence: {st.get('fdd_prom', '')}",
            f"FDD min separation (Hz): {st.get('fdd_sep', '')}",
            f"SSI decimation factor: {st.get('decimation_factor', 1)}",
            "",
            "SSI-COV TIME EVOLUTION",
            "----------------------",
            f"Window (s): {st.get('ssi_time_window', '')}",
            f"Step (s): {st.get('ssi_time_step', '')}",
            f"Playback FPS: {st.get('ssi_time_fps', '')}",
            "",
            "SSI-DATA",
            "--------",
            f"Enabled: {yn('ssi_data_enabled')}",
            f"Block rows: {st.get('ssi_data_br', '')}",
            f"Max Hankel columns: {st.get('ssi_data_max_columns', '')}",
            f"SSI-DATA EPS_DAMP: {st.get('ssi_data_eps_damp', '')}",
            f"COV-DATA match tolerance (%): {st.get('ssi_data_match_freq_pct', '')}",
            f"COV-DATA match MAC min: {st.get('ssi_data_match_mac', '')}",
            "",
            "CROSS-RECORD GLOBAL MODE ASSOCIATION",
            "------------------------------------",
            f"Frequency rule: {st.get('global_freq_rule', '')}",
            f"Relative tolerance (%): {st.get('global_eps_pct', '')}",
            f"Absolute tolerance (Hz): {st.get('global_eps_hz', '')}",
            f"Use cross-record MAC: {yn('global_use_mac')}",
            f"Cross-record MAC min: {st.get('global_mac_min', '')}",
            f"Max one mode / record / family: {yn('global_one_per_record')}",
            "",
            "DEFINITIVE STRUCTURAL MODES",
            "---------------------------",
            f"Minimum persistence (%): {st.get('definitive_min_persistence_pct', '')}",
            f"Minimum cross-record MAC: {st.get('definitive_min_cross_record_mac', '')}",
            f"Minimum SSI-DATA validation (%): {st.get('definitive_min_ssi_data_validation_pct', '')}",
            f"Minimum FDD validation (%): {st.get('definitive_min_fdd_validation_pct', '')}",
            f"Maximum frequency CV (%): {st.get('definitive_max_cv_f_pct', '')}",
            "",
            "POLE CLUSTERING",
            "---------------",
            f"Method: {st.get('cluster_method', '')}",
            f"DBSCAN eps: {st.get('dbscan_eps', '')}",
            f"DBSCAN min samples: {st.get('dbscan_min', '')}",
            f"HDBSCAN min cluster size: {st.get('hdb_min_cluster', '')}",
            f"HDBSCAN min samples: {st.get('hdb_min_samples', '')}",
            f"HDBSCAN epsilon: {st.get('hdb_epsilon', '')}",
            "",
            "FILTERING",
            "---------",
            f"Detrend: {yn('filter_detrend')}",
            f"Wavelet: {yn('filter_wavelet')} | name={st.get('wavelet_name', '')} | level={st.get('wavelet_level', '')} | threshold scale={st.get('wavelet_threshold', '')}",
            f"Savitzky-Golay: {yn('filter_savgol')} | window={st.get('savgol_window', '')} | polynomial={st.get('savgol_poly', '')}",
            f"Kalman: {yn('filter_kalman')} | Q×var={st.get('kalman_q', '')} | R×var={st.get('kalman_r', '')}",
            f"MCKF: {yn('filter_mckf')} | Q×var={st.get('mckf_q', '')} | R×var={st.get('mckf_r', '')} | sigma×std={st.get('mckf_sigma', '')} | iterations={st.get('mckf_iterations', '')}",
            f"Butterworth: {yn('filter_butter')} | order={st.get('butter_order', '')}",
            "",
            "ADVANCED AI",
            "-----------",
            f"Advanced AI enabled: {yn('ai_enabled')}",
            f"Autoencoder: {yn('ai_autoencoder')}",
            f"AE window (s): {st.get('ai_window_seconds', '')}",
            f"AE overlap: {st.get('ai_overlap', '')}",
            f"AE epochs: {st.get('ai_epochs', '')}",
            f"AE batch: {st.get('ai_batch', '')}",
            f"AE latent dimension: {st.get('ai_latent', '')}",
            f"AE warning percentile: {st.get('ai_threshold_pct', '')}",
            f"AE critical percentile: {st.get('ai_critical_threshold_pct', '')}",
            f"AE analysis records: {st.get('ai_analysis_records', '')}",
            f"AE training records: {st.get('ai_baseline_records', '')}",
            f"AE validation records: {st.get('ai_validation_records', '')}",
            f"AE max windows / record: {st.get('ai_max_windows_per_record', '')}",
            f"AE peak detection: {yn('ai_detect_peaks')} | prominence={st.get('ai_peak_prominence', '')} | distance windows={st.get('ai_peak_distance', '')} | above threshold only={yn('ai_peak_above_threshold')}",
            f"LSTM: {yn('ai_lstm')} | sequence={st.get('ai_lstm_seq', '')} | epochs={st.get('ai_lstm_epochs', '')}",
            "",
            "ALL APPLICATION SETTINGS",
            "------------------------",
        ]
        for key in sorted(st):
            lines.append(f"{key}: {st[key]}")
        return "\n".join(lines) + "\n"

    def _write_project_files(self, json_path, write_txt=True):
        json_path = os.path.abspath(json_path)
        if not json_path.lower().endswith(".json"):
            json_path += ".json"
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        data = self._collect_project_config()
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        txt_path = os.path.splitext(json_path)[0] + ".txt"
        if write_txt:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(self._project_summary_text(data))
        self.current_project_file = json_path
        if hasattr(self, "project_status_var"):
            self.project_status_var.set(f"Saved: {json_path}")
        return json_path, txt_path

    def _default_project_json_path(self, out_dir=None):
        folder = str(out_dir or self.vars.get("out_dir", tk.StringVar(value="")).get()).strip()
        if not folder:
            folder = str(self.vars.get("base_dir", tk.StringVar(value="")).get()).strip()
        if not folder:
            folder = os.getcwd()
        name = self._slug(self.vars.get("project_name", tk.StringVar(value="project")).get())
        return os.path.join(folder, f"PROJECT_CONFIG_{name}.json")

    def save_project(self):
        try:
            initial = self._default_project_json_path()
            path = filedialog.asksaveasfilename(
                title="Save Project Configuration",
                defaultextension=".json",
                filetypes=[("Project configuration", "*.json"), ("All files", "*.*")],
                initialdir=os.path.dirname(initial),
                initialfile=os.path.basename(initial),
            )
            if not path:
                return
            json_path, txt_path = self._write_project_files(path, write_txt=True)
            messagebox.showinfo("Project", f"Project configuration saved.\n\nJSON:\n{json_path}\n\nSummary:\n{txt_path}")
        except Exception as e:
            messagebox.showerror("Project", str(e))

    def load_project(self, path=None, notify=True, scan=True):
        if self.processing_active or getattr(self, "results_window_active", False):
            messagebox.showinfo("Project", "Finish the active calculation before loading another project.")
            return False
        try:
            path = path or filedialog.askopenfilename(
                title="Load Project Configuration",
                filetypes=[("Project configuration", "*.json"), ("All files", "*.*")],
            )
            if not path:
                return
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            settings = data.get("app_settings", {})
            # A legacy project has no confirmed physical-channel assignment.
            if not all(f"axis_{a.lower()}_direction" in settings for a in directions.AXES):
                settings = dict(settings)
                settings.update({f"axis_{a.lower()}_direction": "Sin asignar" for a in directions.AXES})
                settings["axis_direction_status"] = "No confirmada"
                settings["axis_direction_note"] = "Proyecto anterior sin correspondencia física documentada."
            if (settings.get("axis_x_direction") == "Vertical"
                    and settings.get("axis_y_direction") == "Sin asignar"
                    and settings.get("axis_z_direction") == "Sin asignar"):
                settings = dict(settings)
                settings.update(axis_y_direction="Transversal", axis_z_direction="Longitudinal",
                                axis_direction_note="User-assigned labels: C1=Z, C2=Y, C3=X.")
            directions.validate_mapping({a: settings[f"axis_{a.lower()}_direction"] for a in directions.AXES}, settings.get("axis_direction_status", "No confirmada"))

            if "num_sensors" in settings:
                self._v("num_sensors").set(settings["num_sensors"])
                self._rebuild_sensor_factor_grid()

            for key, value in settings.items():
                if key == "num_sensors":
                    continue
                if key in self.vars:
                    try:
                        self.vars[key].set(value)
                    except Exception:
                        pass

            sens = data.get("sensor_sensitivity", [])
            for i, item in enumerate(sens):
                if i < len(getattr(self, "sensor_factor_vars", [])):
                    try:
                        self.sensor_factor_vars[i].set(str(item.get("factor", "1.000")))
                    except Exception:
                        pass

            session = data.get("session", {})
            if "axis" in session:
                self.axis_var.set(str(session.get("axis", "XYZ")))
            if "active_record" in session:
                self.record_var.set(str(session.get("active_record", "1")))

            self.current_project_file = os.path.abspath(path)
            if hasattr(self, "project_status_var"):
                self.project_status_var.set(f"Loaded: {self.current_project_file}")
            try:
                self._toggle_cluster_fields()
                self._filter_config_changed()
                self.update_processing_matrix_preview()
                self.update_processing_summary()
            except Exception:
                pass
            self._axis_directions_changed()
            self.results.clear()
            self.signal_cache.clear()
            self._load_manifest(self.build_config())
            if scan:
                self.scan_data()
            if notify:
                messagebox.showinfo("Project", "Project configuration loaded successfully.")
            return True
        except Exception as e:
            messagebox.showerror("Project", str(e))
            return False

    def export_settings_summary(self):
        try:
            default_json = self._default_project_json_path()
            default_txt = os.path.splitext(default_json)[0] + ".txt"
            path = filedialog.asksaveasfilename(
                title="Export Settings Summary",
                defaultextension=".txt",
                filetypes=[("Text summary", "*.txt"), ("All files", "*.*")],
                initialdir=os.path.dirname(default_txt),
                initialfile=os.path.basename(default_txt),
            )
            if not path:
                return
            data = self._collect_project_config()
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._project_summary_text(data))
            if hasattr(self, "project_status_var"):
                self.project_status_var.set(f"Summary exported: {os.path.abspath(path)}")
            messagebox.showinfo("Project", f"Settings summary exported:\n{os.path.abspath(path)}")
        except Exception as e:
            messagebox.showerror("Project", str(e))

    def _auto_save_project_config(self, out_dir=None):
        try:
            path = self._default_project_json_path(out_dir=out_dir)
            self._write_project_files(path, write_txt=True)
            return path
        except Exception:
            return None

    def _on_close(self):
        if self.processing_active or self.scanning_active or getattr(self, 'results_window_active', False):
            if getattr(self, '_close_requested', False):
                return
            if not messagebox.askyesno('Analysis in progress',
                    'Close after the active record or analysis has been saved?', parent=self):
                return
            self._close_requested = True
            self.stop_after_current = True
            self.pause_requested = self.pause_active = False
            self.pause_event.set()
            self.status_var.set('Closing after the active analysis is saved...')
            def close_when_idle():
                if self.processing_active or self.scanning_active or getattr(self, 'results_window_active', False):
                    self.after(250, close_when_idle)
                else:
                    self._auto_save_project_config()
                    self.destroy()
            self.after(250, close_when_idle)
            return
        try:
            self._auto_save_project_config()
        except Exception:
            pass
        self.destroy()

    # DATA

    def _path_row(self, parent, row, label, key, file=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(parent, textvariable=self._v(key), width=75).grid(row=row, column=1, sticky="ew", padx=6)
        def browse():
            p = filedialog.askopenfilename(filetypes=[("CSV", "*.csv"), ("All files", "*.*")]) if file else filedialog.askdirectory()
            if p:
                self.vars[key].set(p)
        ttk.Button(parent, text="Browse", command=browse).grid(row=row, column=2, padx=4)
        parent.columnconfigure(1, weight=1)

    def _build_datos(self):
        tab = self.tab["datos"]
        top = ttk.LabelFrame(tab, text="Data source", style="Section.TLabelframe", padding=8)
        top.pack(fill="x")

        self._path_row(top, 0, "Base folder:", "base_dir")
        self._path_row(top, 1, "Output folder:", "out_dir")
        self._path_row(top, 2, "Geometry CSV (optional):", "geometry_path", file=True)

        ttk.Label(top, text="Minimum overlap (s):").grid(row=3, column=0, sticky="w")
        ttk.Entry(top, textvariable=self._v("traslape"), width=12).grid(row=3, column=1, sticky="w", padx=6)
        ttk.Label(top, text="Max. seconds/record (0=all):").grid(row=4, column=0, sticky="w")
        ttk.Entry(top, textvariable=self._v("max_seconds"), width=12).grid(row=4, column=1, sticky="w", padx=6)

        btns = ttk.Frame(tab)
        btns.pack(fill="x", pady=8)
        ttk.Button(btns, text="Scan / refresh", command=self.scan_data).pack(side="left", padx=4)
        ttk.Button(btns, text="Process selected", command=lambda: self.start_processing("selected_data")).pack(side="left", padx=4)
        ttk.Button(btns, text="Process new/modified", command=lambda: self.start_processing("changed")).pack(side="left", padx=4)
        ttk.Button(btns, text="Process all", command=lambda: self.start_processing("all")).pack(side="left", padx=4)

        self.data_tree = ttk.Treeview(tab, columns=(), show="headings", selectmode="extended")
        self._rebuild_data_tree_columns(5)
        self.data_tree.pack(fill="both", expand=True)
        self.data_tree.bind("<<TreeviewSelect>>", self._tree_select_record)

    def _tree_select_record(self, _=None):
        sel = self.data_tree.selection()
        if sel:
            vals = self.data_tree.item(sel[0], "values")
            if vals:
                self.record_var.set(str(vals[0]))


    def _record_combo_selected(self, _=None):
        """Synchronize the top Record selector with the DATA table."""
        try:
            rec = int(self.record_var.get())
        except Exception:
            self.refresh_active_tab()
            return

        try:
            iid = str(rec)
            if self.data_tree.exists(iid):
                current = self.data_tree.selection()
                if current:
                    self.data_tree.selection_remove(*current)
                self.data_tree.selection_set(iid)
                self.data_tree.focus(iid)
                self.data_tree.see(iid)
        except Exception:
            pass

        self.refresh_active_tab()

    def _proc_tree_select_record(self, _=None):
        """
        Keep the top Record selector synchronized with PROCESSING.

        IMPORTANT:
        Do not collapse an extended Shift/Ctrl selection. "Process selected"
        on the PROCESSING tab reads every selected row directly from proc_tree.
        """
        try:
            sel = self.proc_tree.selection()
            if not sel:
                return

            # Use the focused/last-clicked row for the single Record indicator.
            focus = self.proc_tree.focus()
            source_iid = focus if focus in sel else sel[-1]
            vals = self.proc_tree.item(source_iid, "values")
            if not vals:
                return

            rec = int(vals[0])
            self.record_var.set(str(rec))

            # Only synchronize DATA for a genuine single-row selection.
            # With Shift/Ctrl multi-selection, preserve the PROCESSING selection intact.
            if len(sel) == 1:
                iid = str(rec)
                if self.data_tree.exists(iid):
                    current = self.data_tree.selection()
                    if current:
                        self.data_tree.selection_remove(*current)
                    self.data_tree.selection_set(iid)
                    self.data_tree.focus(iid)
                    self.data_tree.see(iid)
        except Exception:
            pass

    # PARAMETERS

    def _entry(self, parent, row, col, label, key, width=12):
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", pady=4, padx=(0, 5))
        ttk.Entry(parent, textvariable=self._v(key), width=width).grid(row=row, column=col+1, sticky="w", padx=(0, 20))

    def _axis_mapping(self):
        return {axis: self._v(f"axis_{axis.lower()}_direction", "Sin asignar").get() for axis in directions.AXES}

    def _build_axis_directions(self, parent):
        box = ttk.LabelFrame(parent, text="Physical channel directions · editable", style="Section.TLabelframe", padding=(12, 10))
        box.pack(fill="x", pady=(8, 6))
        self.axis_direction_box = box
        defaults = eng.Config()
        self.axis_direction_field_labels = {}

        row_axes = ttk.Frame(box)
        row_axes.grid(row=0, column=0, columnspan=3, sticky="w")
        for col, axis in enumerate(directions.AXES):
            field = ttk.Frame(row_axes)
            field.grid(row=0, column=col, sticky="w", padx=(0, 24))
            field_label = ttk.Label(field, text=f"TXT Column {col + 1} (" + directions.short_channel_label(axis, directions.mapping_from_config(defaults)) + ")")
            field_label.pack(anchor="w")
            self.axis_direction_field_labels[axis] = field_label
            combo = ttk.Combobox(
                field,
                textvariable=directions.display_variable(self, self._v(f"axis_{axis.lower()}_direction", getattr(defaults, f"axis_{axis.lower()}_direction"))),
                values=tuple(directions.display_name(value) for value in directions.DIRECTIONS),
                state="readonly",
                width=20,
            )
            combo.pack(anchor="w", pady=(4, 0))
            combo.bind("<<ComboboxSelected>>", lambda e: self._axis_directions_changed())

        controls = ttk.Frame(box)
        controls.grid(row=1, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(controls, text="Orientation status:").pack(side="left")
        status = ttk.Combobox(
            controls,
            textvariable=directions.display_variable(self, self._v("axis_direction_status", defaults.axis_direction_status)),
            values=tuple(directions.display_name(value) for value in directions.STATUSES),
            state="readonly",
            width=16,
        )
        status.pack(side="left", padx=(8, 12))
        status.bind("<<ComboboxSelected>>", lambda e: self._axis_directions_changed())
        ttk.Button(controls, text="Preset: Z / Y / X", command=self._axis_paper_preset).pack(side="left", padx=(0, 8))
        ttk.Button(controls, text="Apply interpretation", command=lambda: self._axis_directions_changed(refresh_plots=True)).pack(side="left")

        note_row = ttk.Frame(box)
        note_row.grid(row=2, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Label(note_row, text="Orientation note / evidence:").pack(side="left", padx=(0, 8))
        if self._v("axis_direction_note", defaults.axis_direction_note).get() == "Asignación de ejes: C1=Z, C2=Y, C3=X.":
            self.vars["axis_direction_note"].set(defaults.axis_direction_note)
        ttk.Entry(note_row, textvariable=self._v("axis_direction_note", defaults.axis_direction_note), width=56).pack(side="left")

        ttk.Label(
            box,
            text="Assign physical directions to channels C1–C3 (samples and signs are preserved; exported in 00_Axis_Directions).",
            font=("Segoe UI", 9, "italic"),
            wraplength=1050,
        ).grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        self._axis_directions_changed()
        self._build_analysis_components(parent)

    def _build_analysis_components(self, parent):
        # Always compute Joint (C1+C2+C3) and individual axes (C1, C2, C3) automatically;
        # results are inspected directly in the RESULTS tab.
        self._v("analysis_components", "XYZ")
        self._v("calculate_four_components", True, boolean=True).set(True)
        self.component_result_choice = tk.StringVar(value="C1 + C2 + C3 (joint)")
        self.component_output_info = tk.StringVar(value=self._v("component_output_root", "").get())

    def start_component_plan(self, mode="selected_processing"):
        if getattr(self, '_close_requested', False):
            return
        if self.processing_active or getattr(self, "results_window_active", False):
            messagebox.showinfo("Component analyses", "Finish the active calculation before starting a component plan.")
            return
        if not self.groups:
            messagebox.showinfo("Component analyses", "Scan the data first.")
            return
        idxs = self._selected_group_indices(mode)
        if not idxs:
            return
        try:
            cfg = self.build_config()
            cfg.usar_ssi_data = True
            cfg.normalizar()
        except Exception as exc:
            messagebox.showerror("Component analyses", str(exc))
            return
        root = Path(cfg.out_dir)/("COMPONENT_ANALYSES_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        root.mkdir(parents=True, exist_ok=False)
        self._component_plan_cfg = cfg
        self._component_run_indices = idxs
        self._component_run_queue = list(components.PLAN)
        self._component_plan_errors = []
        self._component_resume = False
        self._v("component_output_root", "").set(str(root))
        self.component_output_info.set(str(root))
        self._launch_next_component_run()

    def _launch_next_component_run(self):
        root = Path(self.vars["component_output_root"].get())
        while self._component_run_queue:
            selected = self._component_run_queue.pop(0)
            out = root / components.folder(selected)
            out.mkdir(parents=True, exist_ok=True)
            self.vars["analysis_components"].set(selected)
            self.vars["out_dir"].set(str(out))
            self.vars["ssi_data_enabled"].set(True)
            self.component_result_choice.set(next(name for name, code in components.CHOICES.items() if code == selected))
            self.results.clear()
            self.signal_cache.clear()
            cfg = self.build_config()
            self._load_manifest(cfg)
            if self._selected_group_indices("component_plan"):
                batch_io.safe_save_state(self, root, self._component_run_indices, selected, "Running")
                self.start_processing("component_plan")
                return
            self._append_processing_log("Already completed: " + components.label(selected))
        self.processing_total = self.processing_completed = 0
        self._processing_done(self.build_config(), [], stopped=False)

    def open_component_result_set(self):
        if self.processing_active or getattr(self, "results_window_active", False):
            messagebox.showinfo("Component analyses", "Finish the active calculation before switching result sets.")
            return
        selected = components.normalize(self.component_result_choice.get())
        root = self._v("component_output_root", "").get().strip()
        target = Path(root)/components.folder(selected) if root else None
        if target is None or not target.is_dir():
            messagebox.showinfo("Component analyses", "This result set is not available. Run the component plan or load its saved project first.")
            return
        self.vars["analysis_components"].set(selected)
        self.vars["out_dir"].set(str(target))
        self.results.clear()
        self.signal_cache.clear()
        self._load_manifest(self.build_config())
        self.component_output_info.set(str(root))
        self.scan_data()
        self.refresh_active_tab()
        self.status_var.set("Saved analysis: " + components.label(selected))

    def _axis_paper_preset(self):
        for axis, value in zip(directions.AXES, ("Vertical", "Transversal", "Longitudinal")):
            self.vars[f"axis_{axis.lower()}_direction"].set(value)
        self.vars["axis_direction_status"].set("Asumida")
        self.vars["axis_direction_note"].set("User-assigned labels: C1=Z, C2=Y, C3=X.")
        self._axis_directions_changed()

    def _axis_directions_changed(self, refresh_plots=False):
        mapping = self._axis_mapping()
        status = self._v("axis_direction_status", "No confirmada").get()
        try:
            directions.validate_mapping(mapping, status)
        except ValueError as exc:
            self.axis_direction_summary.set(str(exc))
            if refresh_plots:
                messagebox.showerror("Channel directions", str(exc), parent=self)
            return
        self.axis_direction_summary.set(directions.mapping_summary(mapping, status))
        directions.refresh_view_labels(self, mapping)
        for col_idx, (axis, field_label) in enumerate(getattr(self, "axis_direction_field_labels", {}).items(), start=1):
            field_label.configure(text=f"TXT Column {col_idx} (" + directions.short_channel_label(axis, mapping) + ")")
        if hasattr(self, "proc_matrix_tree"):
            self.update_processing_matrix_preview()
        for name in ("results_shapes_tree", "results_definitive_shapes_tree"):
            tree = getattr(self, name, None)
            if tree is not None:
                for axis in directions.AXES:
                    tree.heading(axis, text=directions.channel_label(axis, mapping))
        if hasattr(self, "component_result_tabs"):
            results_panel.refresh_labels(self, self.build_config())
            if refresh_plots and getattr(self, "_four_results", None):
                results_panel.populate(self, self._four_results, self.build_config(), "Saved analyses")
        if refresh_plots:
            if self.groups and 1 <= self.current_record() <= len(self.groups):
                self.plot_filtering()
            if self.results:
                self.plot_mode3d()

    def _build_parametros(self):
        tab = self.tab["parametros"]

        sensor = ttk.LabelFrame(tab, text="Configurable sensors and calibration", style="Section.TLabelframe", padding=(12, 10))
        sensor.pack(fill="x", pady=(4, 6))

        ttk.Label(sensor, text="Number of sensors:").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(sensor, from_=1, to=128, textvariable=self._v("num_sensors", 4), width=8, command=self._rebuild_sensor_factor_grid).grid(row=0, column=1, sticky="w")
        ttk.Button(sensor, text="Generate matrix", command=self._rebuild_sensor_factor_grid).grid(row=0, column=2, padx=(8, 4), sticky="w")
        ttk.Button(sensor, text="Auto-detect", command=self._autodetect_sensors).grid(row=0, column=3, padx=(0, 8), sticky="w")
        self._v("orientation_swap_sensors", "")
        self._v("orient_real", False, boolean=True)

        ttk.Label(sensor, text="Automatic matrix: N sensors × 3 axes = 3N channels.").grid(row=1, column=0, columnspan=6, sticky="w", pady=(8, 2))
        ttk.Label(sensor, text="Sensitivity/calibration factors (1.000 = no correction).").grid(row=2, column=0, columnspan=6, sticky="w")

        self.sensor_grid = ttk.Frame(sensor)
        self.sensor_grid.grid(row=3, column=0, columnspan=6, sticky="w", pady=(6, 2))
        self.sensor_factor_vars = []

        self._build_axis_directions(tab)

        modal = ttk.LabelFrame(tab, text="SSI-COV / FDD", style="Section.TLabelframe", padding=10)
        modal.pack(fill="x", pady=4)
        items = [
            ("FMIN (Hz)", "fmin"), ("FMAX (Hz)", "fmax"),
            ("BR", "br"), ("ORDMIN", "ordmin"), ("ORDMAX", "ordmax"),
            ("EPS_FREQ", "eps_freq"), ("EPS_DAMP", "eps_damp"), ("Stable MAC", "mac"),
            ("Damping min", "damp_min"), ("Damping max", "damp_max"),
            ("FDD SV", "fdd_sv"), ("FDD prominence", "fdd_prom"),
            ("FDD min. separation (Hz)", "fdd_sep"),
            ("SSI decimation (1=off)", "decimation_factor"),
        ]
        for idx, (label, key) in enumerate(items):
            r, c = idx // 3, (idx % 3)*2
            self._entry(modal, r, c, label, key)

        ssi_data_box = ttk.LabelFrame(
            tab, text="SSI-DATA validation (optional)",
            style="Section.TLabelframe", padding=10
        )
        ssi_data_box.pack(fill="x", pady=4)
        ttk.Checkbutton(
            ssi_data_box,
            text="Enable SSI-DATA in addition to SSI-COV",
            variable=self._v("ssi_data_enabled", False, boolean=True)
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        self._entry(ssi_data_box, 0, 2, "SSI-DATA block rows", "ssi_data_br")
        self._entry(ssi_data_box, 0, 4, "Max Hankel columns", "ssi_data_max_columns")
        self._entry(ssi_data_box, 1, 0, "SSI-DATA EPS_DAMP", "ssi_data_eps_damp")
        self._entry(ssi_data_box, 1, 2, "Match tolerance (%)", "ssi_data_match_freq_pct")
        self._entry(ssi_data_box, 1, 4, "Match MAC min", "ssi_data_match_mac")
        ttk.Label(
            ssi_data_box,
            text="SSI-COV remains the primary identification. SSI-DATA validates only if frequency AND MAC criteria are satisfied.",
            font=("Segoe UI", 9, "italic")
        ).grid(row=2, column=0, columnspan=6, sticky="w", pady=(4, 0))

        global_assoc = ttk.LabelFrame(
            tab,
            text="Cross-record global mode association (bridge-dependent)",
            style="Section.TLabelframe",
            padding=10
        )
        global_assoc.pack(fill="x", pady=4)

        ttk.Label(global_assoc, text="Frequency rule:").grid(row=0, column=0, sticky="w")
        self.global_freq_rule_combo = ttk.Combobox(
            global_assoc,
            textvariable=self._v("global_freq_rule", "RELATIVE"),
            values=["RELATIVE", "ABSOLUTE", "BOTH"],
            state="readonly",
            width=14
        )
        self.global_freq_rule_combo.grid(row=0, column=1, sticky="w", padx=(4, 18))

        self._entry(global_assoc, 0, 2, "Relative tolerance (%)", "global_eps_pct")
        self._entry(global_assoc, 0, 4, "Absolute tolerance (Hz)", "global_eps_hz")

        ttk.Checkbutton(
            global_assoc,
            text="Use cross-record MAC",
            variable=self._v("global_use_mac", True, boolean=True)
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 2))

        self._entry(global_assoc, 1, 2, "Cross-record MAC min", "global_mac_min")

        ttk.Checkbutton(
            global_assoc,
            text="Maximum one mode from each record per global family",
            variable=self._v("global_one_per_record", True, boolean=True)
        ).grid(row=1, column=4, columnspan=2, sticky="w", pady=(8, 2))

        definitive_box = ttk.LabelFrame(
            tab, text="Definitive structural modes (publication criteria)",
            style="Section.TLabelframe", padding=10
        )
        definitive_box.pack(fill="x", pady=4)
        self._entry(definitive_box, 0, 0, "Persistence min (%)", "definitive_min_persistence_pct")
        self._entry(definitive_box, 0, 2, "Cross-record MAC min", "definitive_min_cross_record_mac")
        self._entry(definitive_box, 0, 4, "SSI-DATA validation min (%)", "definitive_min_ssi_data_validation_pct")
        self._entry(definitive_box, 1, 0, "FDD validation min (%)", "definitive_min_fdd_validation_pct")
        self._entry(definitive_box, 1, 2, "Frequency CV max (%)", "definitive_max_cv_f_pct")
        ttk.Button(
            definitive_box, text="Restore thesis defaults", command=self.restore_definitive_defaults
        ).grid(row=1, column=4, sticky="w", padx=4, pady=4)
        ttk.Button(
            definitive_box, text="Preflight audit", command=self.run_preflight_audit
        ).grid(row=1, column=5, sticky="w", padx=4, pady=4)
        ttk.Label(
            definitive_box,
            text="Changing these values does not require raw-signal reprocessing: use Results → Rebuild validation/global only.",
            font=("Segoe UI", 9, "italic")
        ).grid(row=2, column=0, columnspan=6, sticky="w", pady=(4, 0))

        ia = ttk.LabelFrame(tab, text="AI / automatic pole clustering", style="Section.TLabelframe", padding=10)
        ia.pack(fill="x", pady=4)

        ttk.Label(ia, text="Method:").grid(row=0, column=0, sticky="w")
        self.method_combo = ttk.Combobox(
            ia, textvariable=self._v("cluster_method", "DBSCAN"),
            values=["DBSCAN", "HDBSCAN"], state="readonly", width=14
        )
        self.method_combo.grid(row=0, column=1, sticky="w")
        self.method_combo.bind("<<ComboboxSelected>>", lambda e: self._toggle_cluster_fields())

        self.db_frame = ttk.Frame(ia)
        self.db_frame.grid(row=1, column=0, columnspan=6, sticky="w")
        self._entry(self.db_frame, 0, 0, "DBSCAN eps", "dbscan_eps")
        self._entry(self.db_frame, 0, 2, "DBSCAN min_samples", "dbscan_min")

        self.hdb_frame = ttk.Frame(ia)
        self.hdb_frame.grid(row=2, column=0, columnspan=6, sticky="w")
        self._entry(self.hdb_frame, 0, 0, "HDB min_cluster_size", "hdb_min_cluster")
        self._entry(self.hdb_frame, 0, 2, "HDB min_samples", "hdb_min_samples")
        self._entry(self.hdb_frame, 0, 4, "HDB epsilon", "hdb_epsilon")
        self._toggle_cluster_fields()
        self._rebuild_sensor_factor_grid()

    def _autodetect_sensors(self):
        base_dir = ""
        try:
            base_dir = self._v("base_dir").get().strip()
        except Exception:
            base_dir = ""
        if not base_dir or not os.path.isdir(base_dir):
            messagebox.showwarning("Auto-detect", "Select the bridge data folder first.")
            return
        detected = eng.detectar_numero_sensores(base_dir)
        if detected < 1:
            messagebox.showwarning(
                "Auto-detect",
                "No se detectaron carpetas de sensores (ej. SENSOR 1 - DATOS EN BRUTO, S1, LARA 1) con archivos .txt."
            )
            return
        self._v("num_sensors").set(str(detected))
        self._rebuild_sensor_factor_grid()
        messagebox.showinfo("Auto-detect", f"Detected {detected} sensor(s) in the selected folder.")

    def _rebuild_sensor_factor_grid(self):
        try:
            n = max(1, int(float(self.vars.get("num_sensors", tk.StringVar(value="4")).get())))
        except Exception:
            n = 4

        old_vals = []
        for var in getattr(self, "sensor_factor_vars", []):
            try:
                old_vals.append(var.get())
            except Exception:
                old_vals.append("1.000")

        for child in getattr(self, "sensor_grid", ttk.Frame()).winfo_children():
            child.destroy()

        self.sensor_factor_vars = []
        cols = 4
        for i in range(n):
            r = i // cols
            c = (i % cols) * 2
            ttk.Label(self.sensor_grid, text=f"S{i+1}").grid(row=r, column=c, sticky="w", padx=(0, 4), pady=3)
            val = old_vals[i] if i < len(old_vals) else "1.000"
            var = tk.StringVar(value=str(val))
            self.sensor_factor_vars.append(var)
            ttk.Entry(self.sensor_grid, textvariable=var, width=10).grid(row=r, column=c+1, sticky="w", padx=(0, 16), pady=3)

        try:
            self.filter_sensor_combo["values"] = [f"S{i}" for i in range(1, n+1)]
            if self.filter_sensor.get() not in self.filter_sensor_combo["values"]:
                self.filter_sensor.set("S1")
        except Exception:
            pass

        try:
            self._rebuild_data_tree_columns(n)
        except Exception:
            pass

        try:
            self.update_processing_matrix_preview()
        except Exception:
            pass

    def _rebuild_data_tree_columns(self, n_sensors):
        cols = ["Group", "Status", "Overlap_s"] + [f"S{i}" for i in range(1, int(n_sensors)+1)]
        self.data_tree["columns"] = cols
        for c in cols:
            self.data_tree.heading(c, text=c)
            self.data_tree.column(c, width=95 if c in ("Group", "Status", "Overlap_s") else 170, anchor="center")

    def _toggle_cluster_fields(self):
        """Enable only the parameter fields required by the selected clustering method."""
        try:
            method = self.vars.get(
                "cluster_method", tk.StringVar(value="DBSCAN")
            ).get().upper().strip()
        except Exception:
            method = "DBSCAN"

        db_state = "normal" if method == "DBSCAN" else "disabled"
        hdb_state = "normal" if method == "HDBSCAN" else "disabled"

        # DBSCAN
        if hasattr(self, "db_frame"):
            for child in self.db_frame.winfo_children():
                try:
                    if isinstance(child, (ttk.Entry, ttk.Spinbox, ttk.Combobox)):
                        child.configure(state=db_state)
                except Exception:
                    pass

        # HDBSCAN
        if hasattr(self, "hdb_frame"):
            for child in self.hdb_frame.winfo_children():
                try:
                    if isinstance(child, (ttk.Entry, ttk.Spinbox, ttk.Combobox)):
                        child.configure(state=hdb_state)
                except Exception:
                    pass

        # Refresh processing summary if already initialized.
        try:
            self.update_processing_summary()
        except Exception:
            pass

    # PROCESSING

    def _build_procesamiento(self):
        tab = self.tab["procesamiento"]

        # Top summary bar
        summary = ttk.Frame(tab)
        summary.pack(fill="x", pady=(0, 6))

        self.proc_sensor_text = tk.StringVar(value="Sensors: 5")
        self.proc_channel_text = tk.StringVar(value="Channels: 15")
        self.proc_matrix_text = tk.StringVar(value="Matrix: N samples × 15")
        self.proc_method_text = tk.StringVar(value="Clustering: DBSCAN")
        self.proc_filter_text = tk.StringVar(value="Filters: Detrend + Butterworth")
        self.proc_ai_text = tk.StringVar(value="Advanced AI: NO")

        for var in [
            self.proc_sensor_text,
            self.proc_channel_text,
            self.proc_matrix_text,
            self.proc_method_text,
            self.proc_filter_text,
            self.proc_ai_text,
        ]:
            box = ttk.LabelFrame(summary, text="Status", padding=8)
            box.pack(side="left", fill="x", expand=True, padx=3)
            ttk.Label(box, textvariable=var, font=("Segoe UI", 10, "bold")).pack(anchor="center")

        # Controles
        controls = ttk.LabelFrame(tab, text="Processing control", style="Section.TLabelframe", padding=8)
        controls.pack(fill="x", pady=4)

        ttk.Button(
            controls, text="Process new/modified",
            command=lambda: self.start_processing("changed"),
            style="Bold.TButton"
        ).pack(side="left", padx=4)
        ttk.Button(
            controls, text="Process selected",
            command=lambda: self.start_processing("selected_processing")
        ).pack(side="left", padx=4)
        ttk.Button(
            controls, text="Process all",
            command=lambda: self.start_processing("all")
        ).pack(side="left", padx=4)
        ttk.Button(controls, text="Continue saved plan", command=lambda: batch_io.continue_plan(self)).pack(side="left", padx=4)
        ttk.Button(
            controls, text="⏸ Safe pause",
            command=self.request_safe_pause
        ).pack(side="left", padx=(12, 4))

        ttk.Button(
            controls, text="▶ Resume",
            command=self.resume_safe_processing
        ).pack(side="left", padx=4)

        ttk.Button(
            controls, text="■ Stop after current",
            command=self.request_stop_processing
        ).pack(side="left", padx=(4, 12))

        self.proc_stage = tk.StringVar(value="No active processing")
        ttk.Label(controls, textvariable=self.proc_stage).pack(side="right", padx=6)

        # Active record status
        current = ttk.LabelFrame(tab, text="Current processing phase", style="Section.TLabelframe", padding=8)
        current.pack(fill="x", pady=(3, 6))

        self.proc_current_record = tk.StringVar(value="Record: —")
        self.proc_current_phase = tk.StringVar(value="Phase: WAITING")
        self.proc_record_percent = tk.StringVar(value="0% of record")
        self.proc_total_percent = tk.StringVar(value="0% total")

        line = ttk.Frame(current)
        line.pack(fill="x")
        ttk.Label(line, textvariable=self.proc_current_record, font=("Segoe UI", 11, "bold")).pack(side="left", padx=(0, 18))
        ttk.Label(line, textvariable=self.proc_current_phase, font=("Segoe UI", 11, "bold")).pack(side="left", padx=(0, 18))
        ttk.Label(
            line, textvariable=self.proc_record_percent,
            font=("Segoe UI", 12, "bold")
        ).pack(side="left", padx=(0, 18))
        ttk.Label(
            line, textvariable=self.proc_total_percent,
            font=("Segoe UI", 12, "bold")
        ).pack(side="left")

        # Elapsed time and ETA
        self.proc_elapsed = tk.StringVar(value="Elapsed: 00:00")
        self.proc_record_eta = tk.StringVar(value="Record ETA: —")
        self.proc_total_eta = tk.StringVar(value="Total ETA: —")
        self.proc_finish_est = tk.StringVar(value="Estimated finish: —")

        timing = ttk.Frame(current)
        timing.pack(fill="x", pady=(6, 0))
        ttk.Label(timing, textvariable=self.proc_elapsed).pack(side="left", padx=(0, 18))
        ttk.Label(timing, textvariable=self.proc_record_eta).pack(side="left", padx=(0, 18))
        ttk.Label(timing, textvariable=self.proc_total_eta).pack(side="left", padx=(0, 18))
        ttk.Label(
            timing, textvariable=self.proc_finish_est,
            font=("Segoe UI", 9, "bold")
        ).pack(side="left")

        ttk.Label(current, text="Record progress").pack(anchor="w", pady=(7, 1))
        self.record_phase_progress = ttk.Progressbar(current, mode="determinate", maximum=100)
        self.record_phase_progress.pack(fill="x")

        ttk.Label(current, text="Total queue progress").pack(anchor="w", pady=(7, 1))
        self.processing_progress = ttk.Progressbar(current, mode="determinate", maximum=100)
        self.processing_progress.pack(fill="x")

        # Fases visuales
        self.phase_flow = tk.Frame(current, bg=DARK_BG)
        self.phase_flow.pack(fill="x", pady=(9, 2))
        self.phase_labels = {}
        for col, (key, label, _pct) in enumerate(PROCESS_PHASES):
            chip = tk.Label(
                self.phase_flow,
                text=label,
                bg=DARK_PANEL_2,
                fg=DARK_MUTED,
                padx=7,
                pady=5,
                font=("Segoe UI", 8, "bold"),
                bd=1,
                relief="solid"
            )
            chip.grid(row=col // 6, column=col % 6, sticky="ew", padx=2, pady=2)
            self.phase_flow.grid_columnconfigure(col % 6, weight=1)
            self.phase_labels[key] = chip

        # Top panel: queue and matrix
        pane = FixedPane(tab, orient="horizontal")
        pane.pack(fill="both", expand=True)

        queue_frame = ttk.LabelFrame(pane, text="Queue / record status", padding=6)
        matrix_frame = ttk.LabelFrame(pane, text="Generated channel matrix", padding=6)
        pane.add(queue_frame, weight=3)
        pane.add(matrix_frame, weight=2)

        qcols = ("Record", "Status", "Progress", "Method", "AI", "Observation")
        self.proc_tree = ttk.Treeview(queue_frame, columns=qcols, show="headings", selectmode="extended")
        for c in qcols:
            self.proc_tree.heading(c, text=c)
            width = 90
            if c == "Observation":
                width = 220
            elif c == "Method":
                width = 105
            self.proc_tree.column(c, width=width, anchor="center")
        self.proc_tree.pack(fill="both", expand=True)
        self.proc_tree.bind("<<TreeviewSelect>>", self._proc_tree_select_record)

        mcols = ("Sensor", "Local X", "Local Y", "Local Z", "Corrected X", "Corrected Y", "Corrected Z", "Sensitivity")
        self.proc_matrix_tree = ttk.Treeview(matrix_frame, columns=mcols, show="headings")
        for c in mcols:
            self.proc_matrix_tree.heading(c, text=c)
            self.proc_matrix_tree.column(c, width=105, anchor="center")
        self.proc_matrix_tree.pack(fill="both", expand=True)

        # Log
        log_frame = ttk.LabelFrame(tab, text="Processing log", padding=6)
        log_frame.pack(fill="both", expand=True, pady=(6, 0))

        self.proc_log = tk.Text(
            log_frame,
            height=9,
            wrap="word",
            bg=DARK_PANEL,
            fg=DARK_TEXT,
            insertbackground=DARK_TEXT,
            selectbackground="#204A7A",
            relief="flat",
            font=("Consolas", 9)
        )
        self.proc_log.pack(fill="both", expand=True)

        self.update_processing_matrix_preview()
        self.update_processing_summary()

    def update_processing_summary(self):
        try:
            n = max(1, int(float(self.vars.get("num_sensors", tk.StringVar(value="4")).get())))
        except Exception:
            n = 5
        self.proc_sensor_text.set(f"Sensors: {n}")
        self.proc_channel_text.set(f"Channels: {3*n}")
        self.proc_matrix_text.set(f"Matrix: N samples × {3*n}")
        method = self.vars.get("cluster_method", tk.StringVar(value="DBSCAN")).get().upper()
        self.proc_method_text.set(f"Clustering: {method}")
        try:
            cfg_filters = self.build_config()
            self.proc_filter_text.set(f"Filters: {eng.resumen_filtros(cfg_filters)}")
        except Exception:
            self.proc_filter_text.set("Filters: check configuration")
        try:
            ai_on = bool(self.vars["ai_enabled"].get())
        except Exception:
            ai_on = False
        self.proc_ai_text.set(f"Advanced AI: {'YES' if ai_on else 'NO'}")

    def update_processing_matrix_preview(self):
        if not hasattr(self, "proc_matrix_tree"):
            return
        for item in self.proc_matrix_tree.get_children():
            self.proc_matrix_tree.delete(item)

        try:
            n = max(1, int(float(self.vars.get("num_sensors", tk.StringVar(value="4")).get())))
        except Exception:
            n = 5

        try:
            swaps_raw = self.vars.get("orientation_swap_sensors", tk.StringVar(value="")).get()
            swaps = {
                int(x.strip()) for x in swaps_raw.replace(";", ",").split(",")
                if x.strip().isdigit()
            }
        except Exception:
            swaps = set()

        if not self.vars["orient_real"].get():
            swaps = set()
        mapping = self._axis_mapping()
        shown_axes = [directions.short_channel_label(axis, mapping) for axis in directions.AXES]
        for offset, axis in enumerate(directions.AXES, start=1):
            self.proc_matrix_tree.heading("Local " + axis, text=f"Input column {offset}")
            self.proc_matrix_tree.heading("Corrected " + axis, text="Processed " + shown_axes[offset-1])

        factors = []
        for i in range(n):
            try:
                factors.append(float(self.sensor_factor_vars[i].get().replace(",", ".")))
            except Exception:
                factors.append(1.0)

        for s in range(1, n + 1):
            base = 3 * (s - 1)
            if s in swaps:
                y_axis = f"Col {base+3} → {shown_axes[1]}"
                z_axis = f"Col {base+2} → {shown_axes[2]}"
            else:
                y_axis = f"Col {base+2} → {shown_axes[1]}"
                z_axis = f"Col {base+3} → {shown_axes[2]}"

            self.proc_matrix_tree.insert(
                "", "end",
                values=(
                    f"S{s}",
                    f"Col {base+1}",
                    f"Col {base+2}",
                    f"Col {base+3}",
                    f"Col {base+1} → {shown_axes[0]}",
                    y_axis,
                    z_axis,
                    f"{factors[s-1]:.4f}",
                )
            )
        self.update_processing_summary()

    @staticmethod
    def _format_seconds(seconds):
        if seconds is None or not np.isfinite(seconds) or seconds < 0:
            return "—"
        seconds = int(round(seconds))
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        if h > 0:
            return f"{h:02d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    def _active_elapsed_total(self):
        if self.processing_start_ts is None:
            return 0.0
        now = time.monotonic()
        paused = float(self.processing_pause_seconds)
        if self.current_pause_started_ts is not None:
            paused += max(0.0, now - self.current_pause_started_ts)
        return max(0.0, now - self.processing_start_ts - paused)

    def _active_elapsed_record(self):
        if self.record_start_ts is None:
            return 0.0
        now = time.monotonic()
        paused = float(self.record_pause_seconds)
        if self.current_pause_started_ts is not None:
            paused += max(0.0, now - self.current_pause_started_ts)
        return max(0.0, now - self.record_start_ts - paused)

    def _estimate_remaining_times(self):
        """Adaptive ETA based on active record progress and recent record durations."""
        if not self.processing_active:
            return None, None

        p = float(self.current_record_percent_value)
        pos = int(self.current_queue_pos)
        total = int(self.current_queue_total or self.processing_total or 0)
        elapsed_record = self._active_elapsed_record()

        # Avoid unstable ETA estimates before reaching a meaningful phase.
        if p < 5.0 or elapsed_record < 1.0:
            return None, None

        predicted_record_total = elapsed_record / max(p / 100.0, 0.01)
        eta_record = max(0.0, predicted_record_total - elapsed_record)

        if self.record_durations:
            avg_record = float(np.mean(self.record_durations[-10:]))
            # Blend historical mean with current-record extrapolation.
            baseline = 0.65 * avg_record + 0.35 * predicted_record_total
        else:
            baseline = predicted_record_total

        remaining_after_current = max(0, total - pos)
        eta_total = eta_record + remaining_after_current * baseline
        return eta_record, eta_total

    def _update_eta_display(self):
        self.eta_update_job = None

        if not hasattr(self, "proc_elapsed"):
            return

        if not self.processing_active:
            return

        elapsed = self._active_elapsed_total()
        eta_record, eta_total = self._estimate_remaining_times()

        self.proc_elapsed.set(
            f"Elapsed: {self._format_seconds(elapsed)}"
            + (" · PAUSADO" if self.pause_active else "")
        )
        self.proc_record_eta.set(
            f"Record ETA: {self._format_seconds(eta_record)}"
            if eta_record is not None else
            "Record ETA: calculating..."
        )
        self.proc_total_eta.set(
            f"Total ETA: {self._format_seconds(eta_total)}"
            if eta_total is not None else
            "Total ETA: calculating..."
        )

        if eta_total is not None:
            finish = datetime.now() + timedelta(seconds=float(eta_total))
            self.proc_finish_est.set(f"Estimated finish: {finish.strftime('%H:%M:%S')}")
        else:
            self.proc_finish_est.set("Estimated finish: calculating...")

        self.eta_update_job = self.after(1000, self._update_eta_display)

    def _start_eta_display(self):
        if self.eta_update_job is not None:
            try:
                self.after_cancel(self.eta_update_job)
            except Exception:
                pass
        self.eta_update_job = self.after(150, self._update_eta_display)

    def _stop_eta_display(self):
        if self.eta_update_job is not None:
            try:
                self.after_cancel(self.eta_update_job)
            except Exception:
                pass
        self.eta_update_job = None

    def _reset_phase_flow(self):
        if not hasattr(self, "phase_labels"):
            return
        for key, chip in self.phase_labels.items():
            chip.configure(bg=DARK_PANEL_2, fg=DARK_MUTED)

    def _set_processing_phase(self, record, queue_pos, queue_total, phase_key, percent, detail=""):
        """Update the UI with the active processing phase and record completion percentage."""
        if not hasattr(self, "record_phase_progress"):
            return

        phase_key = str(phase_key).upper()
        percent = max(0, min(100, int(percent)))

        self.current_record_percent_value = float(percent)
        self.current_queue_pos = int(queue_pos)
        self.current_queue_total = int(queue_total)

        self.proc_current_record.set(f"Record: {record} ({queue_pos}/{queue_total})")

        label = phase_key
        for key, title, _ in PROCESS_PHASES:
            if key == phase_key:
                label = title
                break

        self.proc_current_phase.set(f"Phase: {label}")
        self.proc_record_percent.set(f"{percent}% of record")
        self.record_phase_progress["value"] = percent

        # Weighted overall progress across completed records plus current record.
        base_done = max(0, queue_pos - 1)
        total_fraction = (base_done + percent / 100.0) / max(1, queue_total)
        total_percent = min(100.0, 100.0 * total_fraction)
        self.proc_total_percent.set(f"{total_percent:.1f}% total")
        self.processing_progress["maximum"] = 100
        self.processing_progress["value"] = total_percent

        # Color-code pipeline chips: green completed, blue active, gray pending.
        active_idx = PROCESS_PHASE_INDEX.get(phase_key, -1)
        for idx, (key, _title, _p) in enumerate(PROCESS_PHASES):
            chip = self.phase_labels.get(key)
            if chip is None:
                continue
            if idx < active_idx:
                chip.configure(bg=SUCCESS, fg="#FFFFFF")
            elif idx == active_idx:
                chip.configure(bg=ACCENT, fg="#FFFFFF")
            else:
                chip.configure(bg=DARK_PANEL_2, fg=DARK_MUTED)

        self.proc_stage.set(detail or label)
        self._update_processing_row(
            record,
            status=label.replace("1. ", "").replace("2. ", "").replace("3. ", ""),
            progress=f"{percent}%",
            note=detail[:90] if detail else label
        )

        if detail:
            self._append_processing_log(f"[{label}] {detail}")

    def _finish_processing_phase(self, record, queue_pos, queue_total):
        self._set_processing_phase(
            record, queue_pos, queue_total,
            "FINALIZADO", 100, "Record completed and results saved"
        )

    def request_safe_pause(self):
        """Request a pause at the next inter-phase checkpoint without interrupting the active step."""
        if not self.processing_active:
            self.proc_stage.set("No active processing")
            return

        if self.pause_requested or self.pause_active:
            self.proc_stage.set("Pause already requested / active")
            return

        self.pause_requested = True
        self.pause_event.clear()
        self.proc_stage.set("Pause requested: the current phase will finish first")
        self.status_var.set('Safe pause requested')
        self._append_processing_log(
            "[CONTROL] Safe pause requested; processing will pause before the next phase."
        )

    def resume_safe_processing(self):
        if not self.processing_active:
            self.proc_stage.set("No active processing")
            return

        if self.pause_event.is_set() and not self.pause_active:
            self.proc_stage.set("Processing is not paused")
            return

        self.pause_requested = False
        self.pause_active = False
        self.pause_next_phase = ""
        self.pause_event.set()

        self.proc_stage.set("Resuming...")
        self.status_var.set("Resuming processing")
        self._append_processing_log("[CONTROL] Processing resumed.")

    def _set_pause_ui(self, record, queue_pos, queue_total, next_phase_key):
        self.pause_active = True
        self.pause_next_phase = str(next_phase_key)

        next_label = str(next_phase_key)
        for key, title, _pct in PROCESS_PHASES:
            if key == str(next_phase_key).upper():
                next_label = title
                break

        self.proc_current_record.set(f"Record: {record} ({queue_pos}/{queue_total})")
        self.proc_current_phase.set(f"SAFELY PAUSED · next: {next_label}")
        self.proc_stage.set(f"PAUSED · next phase: {next_label}")
        self.status_var.set("SAFELY PAUSED")

        for key, chip in self.phase_labels.items():
            try:
                if key == str(next_phase_key).upper():
                    chip.configure(bg=WARNING, fg="#FFFFFF")
            except Exception:
                pass

        self._append_processing_log(
            f"[PAUSE] Safe checkpoint reached. Next phase: {next_label}."
        )

    def _wait_if_paused_worker(self, record, queue_pos, queue_total, next_phase_key):
        """Worker-side checkpoint: block while pause_event is cleared."""
        if self.pause_event.is_set():
            return

        pause_start = time.monotonic()
        self.current_pause_started_ts = pause_start

        self.after(
            0,
            lambda r=record, p=queue_pos, q=queue_total, k=next_phase_key:
                self._set_pause_ui(r, p, q, k)
        )
        self.pause_event.wait()

        paused_for = max(0.0, time.monotonic() - pause_start)
        self.processing_pause_seconds += paused_for
        self.record_pause_seconds += paused_for
        self.current_pause_started_ts = None

        self.after(
            0,
            lambda sec=paused_for: self._append_processing_log(
                f"[PAUSE] Resumed. Accumulated pause: {self._format_seconds(sec)}."
            )
        )

    def request_stop_processing(self):
        if not self.processing_active:
            self.proc_stage.set("No active processing")
            return

        self.stop_after_current = True

        # If paused, resume so the active record can finish cleanly before stopping.
        if not self.pause_event.is_set() or self.pause_active or self.pause_requested:
            self.pause_requested = False
            self.pause_active = False
            self.pause_next_phase = ""
            self.pause_event.set()
            self._append_processing_log(
                "[CONTROL] Pause released so the current record can finish."
            )

        self.proc_stage.set("Stop requested: the current record will finish first")
        self.status_var.set("Safe stop requested")
        self._append_processing_log(
            "[CONTROL] Stop requested; the current record will be completed."
        )

    def _append_processing_log(self, text):
        stamp = datetime.now().strftime("%H:%M:%S")
        print(f"[{stamp}] {text}", flush=True)
        directory = getattr(self, "_active_run_out_dir", "")
        if directory:
            try:
                with (Path(directory) / "PROCESSING_LOG.txt").open("a", encoding="utf-8") as stream:
                    stream.write(f"[{stamp}] {text}\n")
            except OSError:
                traceback.print_exc()
        if not hasattr(self, "proc_log"):
            return
        self.proc_log.insert("end", f"[{stamp}] {text}\n")
        self.proc_log.see("end")

    def _prepare_processing_queue(self, idxs, cfg, ai_cfg):
        if not hasattr(self, "proc_tree"):
            return
        for item in self.proc_tree.get_children():
            self.proc_tree.delete(item)
        for idx in idxs:
            state = self._group_state(idx, self.groups[idx-1]) if self.groups else "PENDIENTE"
            self.proc_tree.insert(
                "", "end", iid=f"proc_{idx}",
                values=(
                    idx, state, "0%",
                    cfg.cluster_method,
                    "YES" if ai_cfg.enabled else "NO",
                    "Queued"
                )
            )
        self.processing_progress["value"] = 0
        self.update_processing_summary()

    def _update_processing_row(self, idx, status=None, progress=None, note=None):
        iid = f"proc_{idx}"
        if not hasattr(self, "proc_tree") or not self.proc_tree.exists(iid):
            return
        vals = list(self.proc_tree.item(iid, "values"))
        if status is not None:
            vals[1] = status
        if progress is not None:
            vals[2] = progress
        if note is not None:
            vals[5] = note
        self.proc_tree.item(iid, values=vals)

    # FILTERING

    def _build_filtrado(self):
        tab = self.tab["filtrado"]

        # Filter selection
        config = ttk.LabelFrame(
            tab,
            text="Optional filters - fixed application order",
            style="Section.TLabelframe",
            padding=10
        )
        config.pack(fill="x", pady=(0, 6))

        ttk.Label(
            config,
            text="Order: Detrend → Wavelet → Savitzky-Golay → Kalman → MCKF → Butterworth",
            font=("Segoe UI", 9, "bold")
        ).grid(row=0, column=0, columnspan=8, sticky="w", pady=(0, 7))

        checks = ttk.Frame(config)
        checks.grid(row=1, column=0, columnspan=8, sticky="w")

        ttk.Checkbutton(
            checks, text="Detrend",
            variable=self._v("filter_detrend", True, boolean=True),
            command=self._filter_config_changed
        ).pack(side="left", padx=5)

        ttk.Checkbutton(
            checks, text="Wavelet Denoising",
            variable=self._v("filter_wavelet", False, boolean=True),
            command=self._filter_config_changed
        ).pack(side="left", padx=5)

        ttk.Checkbutton(
            checks, text="Savitzky-Golay",
            variable=self._v("filter_savgol", False, boolean=True),
            command=self._filter_config_changed
        ).pack(side="left", padx=5)

        ttk.Checkbutton(
            checks, text="Kalman",
            variable=self._v("filter_kalman", False, boolean=True),
            command=self._filter_config_changed
        ).pack(side="left", padx=5)

        ttk.Checkbutton(
            checks, text="MCKF",
            variable=self._v("filter_mckf", False, boolean=True),
            command=self._filter_config_changed
        ).pack(side="left", padx=5)

        ttk.Checkbutton(
            checks, text="Butterworth",
            variable=self._v("filter_butter", True, boolean=True),
            command=self._filter_config_changed
        ).pack(side="left", padx=5)

        # Per-filter parameters
        params = ttk.LabelFrame(config, text="Parameters", padding=8)
        params.grid(row=2, column=0, columnspan=8, sticky="ew", pady=(8, 0))

        # Butterworth
        butter = ttk.LabelFrame(params, text="Butterworth", padding=6)
        butter.grid(row=0, column=0, sticky="nsew", padx=3, pady=3)
        self._entry(butter, 0, 0, "Order", "butter_order", width=9)
        ttk.Label(butter, text="Band: uses FMIN/FMAX from PARAMETERS").grid(row=1, column=0, columnspan=2, sticky="w")

        # Wavelet
        wave = ttk.LabelFrame(params, text="Wavelet", padding=6)
        wave.grid(row=0, column=1, sticky="nsew", padx=3, pady=3)
        self._entry(wave, 0, 0, "Wavelet", "wavelet_name", width=9)
        self._entry(wave, 1, 0, "Level (0=auto)", "wavelet_level", width=9)
        self._entry(wave, 2, 0, "Threshold scale", "wavelet_threshold", width=9)

        # Savitzky
        sg = ttk.LabelFrame(params, text="Savitzky-Golay", padding=6)
        sg.grid(row=0, column=2, sticky="nsew", padx=3, pady=3)
        self._entry(sg, 0, 0, "Window", "savgol_window", width=9)
        self._entry(sg, 1, 0, "Polynomial", "savgol_poly", width=9)

        # Kalman
        kf = ttk.LabelFrame(params, text="Kalman 1D", padding=6)
        kf.grid(row=1, column=0, sticky="nsew", padx=3, pady=3)
        self._entry(kf, 0, 0, "Q × var", "kalman_q", width=11)
        self._entry(kf, 1, 0, "R × var", "kalman_r", width=11)

        # MCKF
        mk = ttk.LabelFrame(params, text="Robust MCKF 1D", padding=6)
        mk.grid(row=1, column=1, columnspan=2, sticky="nsew", padx=3, pady=3)
        self._entry(mk, 0, 0, "Q × var", "mckf_q", width=11)
        self._entry(mk, 0, 2, "R × var", "mckf_r", width=11)
        self._entry(mk, 1, 0, "Sigma × std", "mckf_sigma", width=11)
        self._entry(mk, 1, 2, "Iterations", "mckf_iterations", width=11)

        for c in range(3):
            params.columnconfigure(c, weight=1)

        # Vista previa
        preview = ttk.LabelFrame(tab, text="Filtering preview", padding=8)
        preview.pack(fill="both", expand=True)

        top = ttk.Frame(preview)
        top.pack(fill="x")

        ttk.Label(top, text="Sensor:").pack(side="left")
        self.filter_sensor = tk.StringVar(value="S1")
        self.filter_sensor_combo = ttk.Combobox(
            top,
            textvariable=self.filter_sensor,
            values=[f"S{i}" for i in range(1, 6)],
            state="readonly",
            width=8
        )
        self.filter_sensor_combo.pack(side="left", padx=5)

        ttk.Label(top, text="Preview: use the view selector above").pack(side="left", padx=8)
        ttk.Button(top, text="Refresh preview", command=self.plot_filtering).pack(side="left", padx=5)

        self.filter_info = tk.StringVar(value="")
        ttk.Label(top, textvariable=self.filter_info).pack(side="left", padx=10)

        self.filter_active_text = tk.StringVar(value="")
        ttk.Label(
            preview,
            textvariable=self.filter_active_text,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(5, 0))

        self.filter_plot = PlotPanel(preview)
        self.filter_plot.pack(fill="both", expand=True, pady=5)

        self._filter_config_changed()

    def _filter_config_changed(self):
        try:
            active = []
            mapping = [
                ("filter_detrend", "Detrend"),
                ("filter_wavelet", "Wavelet"),
                ("filter_savgol", "Savitzky-Golay"),
                ("filter_kalman", "Kalman"),
                ("filter_mckf", "MCKF"),
                ("filter_butter", "Butterworth"),
            ]
            for key, label in mapping:
                if key in self.vars and bool(self.vars[key].get()):
                    active.append(label)

            msg = "Active filters: " + (" → ".join(active) if active else "none; signal centering only")
            if hasattr(self, "filter_active_text"):
                self.filter_active_text.set(msg)

            if hasattr(self, "proc_filter_text"):
                try:
                    self.proc_filter_text.set("Filters: " + (" + ".join(active) if active else "centering only"))
                except Exception:
                    pass
        except Exception:
            pass


    # FDD


    def _build_fdd(self):
        tab = self.tab["fdd"]

        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(
            top, text="Refresh FDD",
            command=self.plot_fdd
        ).pack(side="left", padx=4)
        ttk.Button(
            top, text="Open record Excel",
            command=self.open_record_excel
        ).pack(side="left", padx=4)

        ttk.Checkbutton(top, text="Label peak frequencies", variable=self._v("fdd_label_peaks", True),
                        command=self.plot_fdd).pack(side="left", padx=8)
        ttk.Label(top, text="Max labels (0 = all):").pack(side="left", padx=4)
        ttk.Spinbox(top, from_=0, to=100, textvariable=self._v("fdd_peak_label_count", "12"),
                    width=5, command=self.plot_fdd).pack(side="left", padx=4)

        self.fdd_note = tk.StringVar(
            value="FDD: refresh to show modal peaks and compare them with SSI-COV."
        )
        ttk.Label(
            tab, textvariable=self.fdd_note,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(5, 4))

        self.fdd_nb = ttk.Notebook(tab)
        self.fdd_nb.pack(fill="both", expand=True)

        spectrum_tab = ttk.Frame(self.fdd_nb, padding=4)
        compare_tab = ttk.Frame(self.fdd_nb, padding=4)
        video_tab = ttk.Frame(self.fdd_nb, padding=4)

        self.fdd_nb.add(spectrum_tab, text="FDD-SVD Spectrum")
        self.fdd_nb.add(compare_tab, text="FDD vs SSI-COV")
        self.fdd_nb.add(video_tab, text="Time-varying FDD / VIDEO")

        # ---------------- SPECTRUM AND PEAK TABLE ----------------
        pane = FixedPane(spectrum_tab, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=3)
        pane.add(right, weight=2)

        self.fdd_plot = PlotPanel(left)
        self.fdd_plot.pack(fill="both", expand=True)

        cols = ("SV", "FDD_Frequency_Hz", "Period_s", "Singular_PSD")
        self.fdd_tree = ttk.Treeview(
            right, columns=cols, show="headings"
        )
        for c in cols:
            self.fdd_tree.heading(c, text=c)
            self.fdd_tree.column(c, width=130, anchor="center")
        self.fdd_tree.pack(fill="both", expand=True)

        # ---------------- FDD / SSI COMPARISON ----------------
        self.fdd_compare_plot = PlotPanel(compare_tab)
        self.fdd_compare_plot.pack(fill="both", expand=True, pady=(0, 5))

        ccols = (
            "FDD_Hz", "SV", "Modo_SSI",
            "SSI_Hz", "Diferencia_%", 'Coincidencia'
        )
        self.fdd_compare_tree = ttk.Treeview(
            compare_tab, columns=ccols, show="headings", height=8
        )
        for c in ccols:
            self.fdd_compare_tree.heading(c, text=c)
            self.fdd_compare_tree.column(c, width=120, anchor="center")
        self.fdd_compare_tree.pack(fill="x")

        # ---------------- FDD TEMPORAL / VIDEO ----------------
        vctrl = ttk.LabelFrame(
            video_tab,
            text="Time evolution settings",
            style="Section.TLabelframe",
            padding=8
        )
        vctrl.pack(fill="x", pady=(0, 6))

        ttk.Label(vctrl, text="Window (s):").pack(side="left")
        self.fdd_video_window = tk.StringVar(value="30")
        ttk.Entry(
            vctrl, textvariable=self.fdd_video_window, width=8
        ).pack(side="left", padx=(4, 12))

        ttk.Label(vctrl, text="Step (s):").pack(side="left")
        self.fdd_video_step = tk.StringVar(value="15")
        ttk.Entry(
            vctrl, textvariable=self.fdd_video_step, width=8
        ).pack(side="left", padx=(4, 12))

        ttk.Label(vctrl, text="FPS:").pack(side="left")
        self.fdd_video_fps = tk.StringVar(value="2")
        ttk.Entry(
            vctrl, textvariable=self.fdd_video_fps, width=6
        ).pack(side="left", padx=(4, 12))

        ttk.Button(
            vctrl,
            text="Compute time-varying FDD",
            command=self.calculate_fdd_video
        ).pack(side="left", padx=4)

        ttk.Button(
            vctrl,
            text="▶ Play",
            command=self.play_fdd_video
        ).pack(side="left", padx=4)

        ttk.Button(
            vctrl,
            text="⏸ Pause",
            command=self.pause_fdd_video
        ).pack(side="left", padx=4)

        ttk.Button(
            vctrl,
            text="⏮ Start",
            command=lambda: self.show_fdd_video_frame(0)
        ).pack(side="left", padx=4)

        ttk.Button(
            vctrl,
            text="Export GIF",
            command=self.export_fdd_video_gif
        ).pack(side="left", padx=4)

        self.fdd_video_status = tk.StringVar(
            value="FDD temporal: pulsa 'Compute time-varying FDD'."
        )
        ttk.Label(
            video_tab,
            textvariable=self.fdd_video_status,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(0, 5))

        video_pane = FixedPane(video_tab, orient="horizontal")
        video_pane.pack(fill="both", expand=True)
        video_left = ttk.Frame(video_pane)
        video_right = ttk.Frame(video_pane)
        video_pane.add(video_left, weight=3)
        video_pane.add(video_right, weight=2)

        self.fdd_video_plot = PlotPanel(video_left)
        self.fdd_video_plot.pack(fill="both", expand=True)

        vcols = (
            "Window", "Start_s", "End_s",
            "SV", "Frequency_Hz", "Period_s", "PSD"
        )
        self.fdd_video_tree = ttk.Treeview(
            video_right, columns=vcols,
            show="headings", selectmode="extended"
        )
        widths = {
            "Window": 70,
            "Start_s": 85,
            "End_s": 85,
            "SV": 65,
            "Frequency_Hz": 115,
            "Period_s": 100,
            "PSD": 110,
        }
        for c in vcols:
            self.fdd_video_tree.heading(c, text=c)
            self.fdd_video_tree.column(
                c, width=widths.get(c, 100), anchor="center"
            )
        self.fdd_video_tree.pack(fill="both", expand=True)

    # SSI-COV


    def _build_ssi(self):
        tab = self.tab["ssi"]

        controls = ttk.Frame(tab)
        controls.pack(fill="x")
        ttk.Button(controls, text="Refresh views", command=self.plot_ssi).pack(side="left", padx=4)
        ttk.Button(controls, text="▶ Play orders", command=self.start_ssi_animation).pack(side="left", padx=4)
        ttk.Button(controls, text="⏸ Pause", command=self.stop_ssi_animation).pack(side="left", padx=4)
        ttk.Button(controls, text="Export GIF 2D", command=self.export_ssi_gif).pack(side="left", padx=4)

        ttk.Label(controls, text="Displayed order:").pack(side="left", padx=(20, 4))
        self.ssi_show_table = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="Show frequency table", variable=self.ssi_show_table,
            command=lambda: self.ssi_frequency_table_frame.pack(fill="x")
                if self.ssi_show_table.get() else self.ssi_frequency_table_frame.pack_forget()
            ).pack(side="right", padx=10)
        self.order_var = tk.IntVar(value=120)
        self.order_scale = ttk.Scale(controls, from_=2, to=120, variable=self.order_var, command=lambda x: self.plot_ssi())
        self.order_scale.pack(side="left", fill="x", expand=True, padx=5)

        self.ssi_line_value = tk.StringVar(value="SSI-COV frequencies: refresh the view to load saved frequencies.")
        ttk.Label(tab, textvariable=self.ssi_line_value, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(5, 3))

        self.ssi_nb = ttk.Notebook(tab)
        self.ssi_nb.pack(fill="both", expand=True, pady=5)

        frame2d = ttk.Frame(self.ssi_nb, padding=4)
        frame3d = ttk.Frame(self.ssi_nb, padding=4)
        frame_time = ttk.Frame(self.ssi_nb, padding=4)
        frame_data = ttk.Frame(self.ssi_nb, padding=4)
        frame_compare = ttk.Frame(self.ssi_nb, padding=4)
        self.ssi_nb.add(frame2d, text="SSI-COV · 2D Stabilization")
        self.ssi_nb.add(frame3d, text="SSI-COV · 3D + DBSCAN/HDBSCAN")
        self.ssi_nb.add(frame_time, text="SSI-COV · Time Evolution")
        self.ssi_nb.add(frame_data, text="SSI-DATA")
        self.ssi_nb.add(frame_compare, text="COV vs DATA")

        self.ssi_plot = PlotPanel(frame2d)
        self.ssi_plot.pack(fill="both", expand=True, pady=(0, 5))

        mode_frame = ttk.LabelFrame(frame2d, text="Identified frequencies", padding=6)
        self.ssi_frequency_table_frame = mode_frame
        mcols = ("Mode", "Frequency_Hz", "Period_s", "Damping_%", "Median_MAC", "Poles", "Cluster")
        self.ssi_modes_tree = ttk.Treeview(mode_frame, columns=mcols, show="headings", height=6)
        for c in mcols:
            self.ssi_modes_tree.heading(c, text={"Frequency_Hz": "Frequency (Hz)",
                "Period_s": "Period (s)", "Damping_%": "Damping (%)", "Median_MAC": "Median MAC"}.get(c, c))
            self.ssi_modes_tree.column(c, width=110 if c != "Mode" else 70, anchor="center")
        self.ssi_modes_tree.pack(fill="both", expand=True)

        ttk.Label(
            frame3d,
            text="3D view: X = frequency, Y = damping, Z = MAC. Color represents the cluster.",
            font=("Segoe UI", 9, "italic")
        ).pack(anchor="w", pady=(0, 4))
        self.ssi3d_plot = PlotPanel(frame3d, projection="3d")
        self.ssi3d_plot.pack(fill="both", expand=True)

        # SSI-COV sliding-window time evolution
        time_ctrl = ttk.LabelFrame(
            frame_time, text="Sliding-window SSI-COV settings",
            style="Section.TLabelframe", padding=8
        )
        time_ctrl.pack(fill="x", pady=(0, 6))

        ttk.Label(time_ctrl, text="Window (s):").pack(side="left")
        self.ssi_time_window = self._v("ssi_time_window", 60.0)
        ttk.Entry(time_ctrl, textvariable=self.ssi_time_window, width=8).pack(side="left", padx=(4, 12))

        ttk.Label(time_ctrl, text="Step (s):").pack(side="left")
        self.ssi_time_step = self._v("ssi_time_step", 30.0)
        ttk.Entry(time_ctrl, textvariable=self.ssi_time_step, width=8).pack(side="left", padx=(4, 12))

        ttk.Label(time_ctrl, text="FPS:").pack(side="left")
        self.ssi_time_fps = self._v("ssi_time_fps", 2.0)
        ttk.Entry(time_ctrl, textvariable=self.ssi_time_fps, width=6).pack(side="left", padx=(4, 12))

        ttk.Button(
            time_ctrl, text="Compute time-varying SSI-COV",
            command=self.calculate_ssi_time_evolution
        ).pack(side="left", padx=4)
        ttk.Button(time_ctrl, text="▶ Play", command=self.play_ssi_time).pack(side="left", padx=4)
        ttk.Button(time_ctrl, text="⏸ Pause", command=self.pause_ssi_time).pack(side="left", padx=4)
        ttk.Button(time_ctrl, text="⏮ Start", command=lambda: self.show_ssi_time_frame(0)).pack(side="left", padx=4)
        ttk.Button(time_ctrl, text="Export table", command=self.export_ssi_time_results).pack(side="left", padx=4)

        self.ssi_time_status = tk.StringVar(
            value="SSI-COV time evolution: click 'Compute time-varying SSI-COV'."
        )
        ttk.Label(
            frame_time, textvariable=self.ssi_time_status,
            font=("Segoe UI", 9, "bold")
        ).pack(anchor="w", pady=(0, 5))

        time_pane = FixedPane(frame_time, orient="horizontal")
        time_pane.pack(fill="both", expand=True)
        time_left = ttk.Frame(time_pane)
        time_right = ttk.Frame(time_pane)
        time_pane.add(time_left, weight=3)
        time_pane.add(time_right, weight=2)

        time_plots = FixedPane(time_left, orient="vertical")
        time_plots.pack(fill="both", expand=True)
        time_map_frame = ttk.Frame(time_plots)
        time_stab_frame = ttk.Frame(time_plots)
        time_plots.add(time_map_frame, weight=1)
        time_plots.add(time_stab_frame, weight=1)

        self.ssi_time_map_plot = PlotPanel(time_map_frame)
        self.ssi_time_map_plot.pack(fill="both", expand=True)
        self.ssi_time_stab_plot = PlotPanel(time_stab_frame)
        self.ssi_time_stab_plot.pack(fill="both", expand=True)

        time_cols = (
            "Window", "Start_s", "End_s", "Mode",
            "Frequency_Hz", "Period_s", "Damping_%",
            "Median_MAC", "Poles", "Cluster"
        )
        self.ssi_time_tree = ttk.Treeview(
            time_right, columns=time_cols, show="headings", selectmode="extended"
        )
        time_widths = {
            "Window": 65, "Start_s": 75, "End_s": 75, "Mode": 55,
            "Frequency_Hz": 105, "Period_s": 85, "Damping_%": 90,
            "Median_MAC": 90, "Poles": 60, "Cluster": 60,
        }
        for c in time_cols:
            self.ssi_time_tree.heading(c, text=c)
            self.ssi_time_tree.column(c, width=time_widths.get(c, 90), anchor="center")
        self.ssi_time_tree.pack(fill="both", expand=True)

        self.ssi_data_plot = PlotPanel(frame_data)
        self.ssi_data_plot.pack(fill="both", expand=True, pady=(0, 5))
        data_mode_frame = ttk.LabelFrame(frame_data, text="SSI-DATA identified modes", padding=4)
        data_mode_frame.pack(fill="x")
        data_cols = ("Mode", "Frequency_Hz", "Period_s", "Damping_%", "Median_MAC", "Poles", "Cluster")
        self.ssi_data_modes_tree = ttk.Treeview(data_mode_frame, columns=data_cols, show="headings", height=6)
        for c in data_cols:
            self.ssi_data_modes_tree.heading(c, text=c)
            self.ssi_data_modes_tree.column(c, width=110 if c != "Mode" else 70, anchor="center")
        self.ssi_data_modes_tree.pack(fill="both", expand=True)

        self.ssi_compare_plot = PlotPanel(frame_compare)
        self.ssi_compare_plot.pack(fill="both", expand=True, pady=(0, 5))
        compare_frame = ttk.LabelFrame(frame_compare, text="SSI-COV vs SSI-DATA", padding=4)
        compare_frame.pack(fill="x")
        compare_cols = ("COV_Mode", "DATA_Mode", "COV_Hz", "DATA_Hz", "Diff_%", "COV_Damp_%", "DATA_Damp_%", "MAC")
        self.ssi_compare_tree = ttk.Treeview(compare_frame, columns=compare_cols, show="headings", height=6)
        for c in compare_cols:
            self.ssi_compare_tree.heading(c, text=c)
            self.ssi_compare_tree.column(c, width=105, anchor="center")
        self.ssi_compare_tree.pack(fill="both", expand=True)

    # 3D MODES


    def _build_modos(self):
        tab = self.tab["modos"]

        controls = ttk.Frame(tab)
        controls.pack(fill="x")
        ttk.Label(controls, text="Mode:").pack(side="left")
        self.mode_var = tk.IntVar(value=1)
        self.mode_spin = ttk.Spinbox(controls, from_=1, to=50, textvariable=self.mode_var, width=8, command=self.plot_mode3d)
        self.mode_spin.pack(side="left", padx=5)
        ttk.Label(controls, text="Visual scale:").pack(side="left", padx=(15, 4))
        self.mode_scale = tk.DoubleVar(value=1.0)
        ttk.Scale(controls, from_=0.2, to=3.0, variable=self.mode_scale, command=lambda x: self.plot_mode3d()).pack(side="left", fill="x", expand=True)
        ttk.Button(controls, text="Refresh", command=self.plot_mode3d).pack(side="left", padx=5)

        self.mode_info = tk.StringVar(value="3D mode: refresh to see frequency, relative amplitude, and deformed shape.")
        ttk.Label(tab, textvariable=self.mode_info, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 3))

        self.mode_plot = PlotPanel(tab, projection="3d")
        self.mode_plot.pack(fill="both", expand=True, pady=5)

    def _build_mac(self):
        tab = self.tab["mac"]

        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(top, text="Refresh MAC", command=self.plot_mac).pack(side="left", padx=4)
        ttk.Button(top, text="Open record Excel", command=self.open_record_excel).pack(side="left", padx=4)

        self.mac_note = tk.StringVar(value="Modal MAC: refresh to display the MAC matrix between identified modes.")
        ttk.Label(tab, textvariable=self.mac_note, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 4))

        pane = FixedPane(tab, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=3)
        pane.add(right, weight=2)

        self.mac_plot = PlotPanel(left)
        self.mac_plot.pack(fill="both", expand=True)

        cols = ("Pair", "Mode_i", "Mode_j", "f_i_Hz", "f_j_Hz", "MAC")
        self.mac_tree = ttk.Treeview(right, columns=cols, show="headings")
        for c in cols:
            self.mac_tree.heading(c, text=c)
            self.mac_tree.column(c, width=92 if c != "Par" else 70, anchor="center")
        self.mac_tree.pack(fill="both", expand=True)

    # IA

    def _build_ia(self):
        tab = self.tab["ia"]

        # Submodules: clustering, Autoencoder, and LSTM.
        self.ia_nb = ttk.Notebook(tab)
        self.ia_nb.pack(fill="both", expand=True)

        cluster_tab = ttk.Frame(self.ia_nb, padding=8)
        ae_tab = ttk.Frame(self.ia_nb, padding=8)
        lstm_tab = ttk.Frame(self.ia_nb, padding=8)

        self.ia_nb.add(cluster_tab, text="DBSCAN / HDBSCAN")
        self.ia_nb.add(ae_tab, text="AUTOENCODER")
        self.ia_nb.add(lstm_tab, text="LSTM")

        # ---------------- CLUSTERING ----------------
        top = ttk.Frame(cluster_tab)
        top.pack(fill="x")
        ttk.Label(top, text="Active method:").pack(side="left")
        self.ia_method_label = tk.StringVar(value="DBSCAN")
        ttk.Label(top, textvariable=self.ia_method_label, font=("Segoe UI", 10, "bold")).pack(side="left", padx=5)
        ttk.Button(top, text="Recluster current record", command=self.recluster_current).pack(side="left", padx=8)
        ttk.Button(top, text="Refresh plot", command=self.plot_ia).pack(side="left", padx=4)

        pane = FixedPane(cluster_tab, orient="horizontal")
        pane.pack(fill="both", expand=True, pady=5)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=3)
        pane.add(right, weight=2)

        self.ia_plot = PlotPanel(left)
        self.ia_plot.pack(fill="both", expand=True)

        cols = ("Cluster", "Status", "Frequency_Hz", "Damping_%", "MAC", "Order")
        self.ia_tree = ttk.Treeview(right, columns=cols, show="headings")
        for c in cols:
            self.ia_tree.heading(c, text=c)
            self.ia_tree.column(c, width=95, anchor="center")
        self.ia_tree.pack(fill="both", expand=True)

        # ---------------- MASTER IA AVANZADA ----------------
        master = ttk.LabelFrame(ae_tab, text="Advanced AI activation", style="Section.TLabelframe", padding=10)
        master.pack(fill="x")
        ttk.Checkbutton(
            master,
            text="INCLUDE ADVANCED AI IN THE ANALYSIS",
            variable=self._v("ai_enabled", False, boolean=True),
            command=self._toggle_ai_controls
        ).pack(side="left")
        ttk.Label(
            master,
            text="If disabled, Autoencoder/LSTM are NOT executed and TensorFlow is not required.",
            font=("Segoe UI", 9, "italic")
        ).pack(side="left", padx=15)

        modules = ttk.LabelFrame(ae_tab, text="Optional modules", padding=10)
        modules.pack(fill="x", pady=6)
        ttk.Checkbutton(modules, text="Autoencoder - anomaly detection", variable=self._v("ai_autoencoder", True, boolean=True)).pack(side="left", padx=5)
        ttk.Checkbutton(modules, text="LSTM - time-series prediction", variable=self._v("ai_lstm", False, boolean=True)).pack(side="left", padx=5)

        ae_cfg = ttk.LabelFrame(ae_tab, text="Autoencoder configuration", style="Section.TLabelframe", padding=10)
        ae_cfg.pack(fill="x", pady=6)
        self.ai_control_frames = [ae_cfg, modules]

        ae_items = [
            ("Window (s)", "ai_window_seconds"),
            ("Overlap 0-0.95", "ai_overlap"),
            ("Epochs", "ai_epochs"),
            ("Batch", "ai_batch"),
            ("Latent dimension", "ai_latent"),
            ("Warning percentile", "ai_threshold_pct"),
            ("Critical percentile", "ai_critical_threshold_pct"),
            ("Analysis records (e.g. 52-131)", "ai_analysis_records"),
            ("Training baseline records", "ai_baseline_records"),
            ("Threshold-validation records", "ai_validation_records"),
            ("Max windows / record", "ai_max_windows_per_record"),
        ]
        for i, (label, key) in enumerate(ae_items):
            r, c = i // 3, (i % 3)*2
            self._entry(ae_cfg, r, c, label, key, width=15)
        ttk.Label(
            ae_cfg,
            text=("Recommended: training/validation records should represent the reference (normal) state. "
                  "If the analysis range overlaps the training baseline, those records are reconstruction-on-training samples."),
            font=("Segoe UI", 8, "italic"), wraplength=1050
        ).grid(row=(len(ae_items)+2)//3, column=0, columnspan=6, sticky="w", padx=4, pady=(7, 0))

        peak_cfg = ttk.LabelFrame(ae_tab, text="Anomaly peak detection", style="Section.TLabelframe", padding=10)
        peak_cfg.pack(fill="x", pady=6)
        ttk.Checkbutton(
            peak_cfg, text="Detect anomaly peaks",
            variable=self._v("ai_detect_peaks", True, boolean=True)
        ).grid(row=0, column=0, sticky="w", padx=4)
        ttk.Checkbutton(
            peak_cfg, text="Only peaks above learned threshold",
            variable=self._v("ai_peak_above_threshold", True, boolean=True)
        ).grid(row=0, column=1, columnspan=2, sticky="w", padx=10)
        self._entry(peak_cfg, 1, 0, "Min prominence", "ai_peak_prominence", width=12)
        self._entry(peak_cfg, 1, 2, "Min distance (windows)", "ai_peak_distance", width=12)

        ae_buttons = ttk.Frame(ae_tab)
        ae_buttons.pack(fill="x", pady=6)
        ttk.Button(ae_buttons, text="Train Autoencoder", command=self.train_autoencoder_ui).pack(side="left", padx=4)
        ttk.Button(ae_buttons, text="Analyze current record", command=self.analyze_ai_current).pack(side="left", padx=4)
        ttk.Button(ae_buttons, text="Analyze records range", command=self.analyze_ai_range).pack(side="left", padx=4)
        ttk.Button(ae_buttons, text="Refresh current plot", command=self.plot_autoencoder_result).pack(side="left", padx=4)
        ttk.Button(ae_buttons, text="Refresh global summary", command=self.plot_autoencoder_global_result).pack(side="left", padx=4)
        ttk.Button(ae_buttons, text="Export peaks", command=self.export_autoencoder_peaks_ui).pack(side="left", padx=4)

        ae_results_nb = ttk.Notebook(ae_tab)
        ae_results_nb.pack(fill="both", expand=True, pady=5)
        ae_current_tab = ttk.Frame(ae_results_nb, padding=3)
        ae_global_tab = ttk.Frame(ae_results_nb, padding=3)
        ae_results_nb.add(ae_current_tab, text="CURRENT RECORD")
        ae_results_nb.add(ae_global_tab, text="GLOBAL RANGE")
        self.ae_results_nb = ae_results_nb

        ae_pane = FixedPane(ae_current_tab, orient="vertical")
        ae_pane.pack(fill="both", expand=True)
        ae_plot_frame = ttk.Frame(ae_pane)
        ae_table_frame = ttk.LabelFrame(ae_pane, text="Detected anomaly peaks · dominant sensor/structural-axis contribution", padding=5)
        ae_pane.add(ae_plot_frame, weight=4)
        ae_pane.add(ae_table_frame, weight=1)

        self.ae_plot = PlotPanel(ae_plot_frame)
        self.ae_plot.pack(fill="both", expand=True)

        peak_cols = (
            "Peak", "Time_s", "Anomaly_Index", "Level",
            "Dominant_Sensor", "Dominant_Axis", "Sensor_%", "Axis_%",
            "Prominence", "Start_s", "End_s"
        )
        self.ae_peak_tree = ttk.Treeview(ae_table_frame, columns=peak_cols, show="headings", height=5)
        for c in peak_cols:
            self.ae_peak_tree.heading(c, text=c)
            self.ae_peak_tree.column(c, width=110, anchor="center")
        peak_scroll = ttk.Scrollbar(ae_table_frame, orient="vertical", command=self.ae_peak_tree.yview)
        self.ae_peak_tree.configure(yscrollcommand=peak_scroll.set)
        self.ae_peak_tree.pack(side="left", fill="both", expand=True)
        peak_scroll.pack(side="right", fill="y")

        global_pane = FixedPane(ae_global_tab, orient="vertical")
        global_pane.pack(fill="both", expand=True)
        global_plot_frame = ttk.Frame(global_pane)
        global_table_frame = ttk.LabelFrame(global_pane, text="Autoencoder global summary by record", padding=5)
        global_pane.add(global_plot_frame, weight=4)
        global_pane.add(global_table_frame, weight=2)
        self.ae_global_plot = PlotPanel(global_plot_frame)
        self.ae_global_plot.pack(fill="both", expand=True)

        global_cols = ("Record", "P95_Index", "Max_Index", "Alert_%", "Critical_%", "State", "Max_State", "Sensor", "Axis", "Peaks")
        self.ae_global_tree = ttk.Treeview(global_table_frame, columns=global_cols, show="headings", height=7)
        global_widths = {"Record": 70, "P95_Index": 90, "Max_Index": 90, "Alert_%": 85, "Critical_%": 85, "State": 95, "Max_State": 95, "Sensor": 75, "Axis": 75, "Peaks": 70}
        for c in global_cols:
            self.ae_global_tree.heading(c, text=c)
            self.ae_global_tree.column(c, width=global_widths.get(c, 90), anchor="center")
        global_scroll = ttk.Scrollbar(global_table_frame, orient="vertical", command=self.ae_global_tree.yview)
        self.ae_global_tree.configure(yscrollcommand=global_scroll.set)
        self.ae_global_tree.pack(side="left", fill="both", expand=True)
        global_scroll.pack(side="right", fill="y")

        self.ae_status = tk.StringVar(value="Advanced AI disabled.")
        ttk.Label(ae_tab, textvariable=self.ae_status).pack(anchor="w")

        # ---------------- LSTM ----------------
        lstm_top = ttk.LabelFrame(lstm_tab, text="LSTM - evolution of the first modal frequency", padding=10)
        lstm_top.pack(fill="x")
        ttk.Checkbutton(lstm_top, text="Include LSTM when advanced AI is enabled", variable=self.vars["ai_lstm"]).grid(row=0, column=0, columnspan=4, sticky="w")
        self._entry(lstm_top, 1, 0, "Sequence length", "ai_lstm_seq")
        self._entry(lstm_top, 1, 2, "Epochs", "ai_lstm_epochs")
        ttk.Button(lstm_top, text="Train LSTM", command=self.train_lstm_ui).grid(row=2, column=0, pady=8, sticky="w")
        ttk.Button(lstm_top, text="Predict next f1", command=self.predict_lstm_ui).grid(row=2, column=1, pady=8, sticky="w")
        self.lstm_plot = PlotPanel(lstm_tab)
        self.lstm_plot.pack(fill="both", expand=True, pady=5)

        self._toggle_ai_controls()

    # HISTORICO

    def _build_historico(self):
        tab = self.tab["historico"]

        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(top, text="Refresh history", command=self.plot_history).pack(side="left", padx=4)
        ttk.Button(top, text="Open global Excel", command=self.open_global_excel).pack(side="left", padx=4)

        self.history_plot = PlotPanel(tab)
        self.history_plot.pack(fill="both", expand=True, pady=5)

    # RESULTS

    def _build_resultados(self):
        tab = self.tab["resultados"]

        # Result scope selector. OMA cannot be evaluated at a mathematical
        # instant; a finite time window is required for FDD/SSI-COV.
        scope_box = ttk.LabelFrame(tab, text="Results scope", style="Section.TLabelframe", padding=8)
        scope_box.pack(fill="x", pady=(0, 6))

        self.results_scope = tk.StringVar(value="Current record (full)")
        self.results_start_s = tk.StringVar(value="0")
        self.results_end_s = tk.StringVar(value="60")

        ttk.Label(scope_box, text="View:").pack(side="left", padx=(2, 4))
        scope_combo = ttk.Combobox(
            scope_box,
            textvariable=self.results_scope,
            state="readonly",
            width=26,
            values=(
                "Current record (full)",
                "Time window",
                "All processed records",
            ),
        )
        scope_combo.pack(side="left", padx=(0, 10))

        ttk.Label(scope_box, text="Start (s):").pack(side="left", padx=(2, 4))
        ttk.Entry(scope_box, textvariable=self.results_start_s, width=9).pack(side="left", padx=(0, 8))
        ttk.Label(scope_box, text="End (s):").pack(side="left", padx=(2, 4))
        ttk.Entry(scope_box, textvariable=self.results_end_s, width=9).pack(side="left", padx=(0, 10))

        ttk.Button(scope_box, text="Load / calculate", command=self.show_results).pack(side="left", padx=4)
        ttk.Button(scope_box, text="Export total Excel", command=lambda: self.export_all_processed_results(out_dir=self._total_results_directory())).pack(side="left", padx=4)
        ttk.Button(scope_box, text="Rebuild validation/global only", command=self.rebuild_postprocessing_only).pack(side="left", padx=4)
        ttk.Button(scope_box, text="Duration audit", command=self.show_duration_audit).pack(side="left", padx=4)

        four_controls = ttk.Frame(tab)
        four_controls.pack(fill="x", pady=4)
        ttk.Button(four_controls, text="Calculate time window · C1 / C2 / C3 / Joint", command=self.calculate_four_time_window).pack(side="left", padx=4)
        ttk.Button(four_controls, text="Load saved analyses", command=self.browse_saved_analyses).pack(side="left", padx=4)
        ttk.Button(four_controls, text="Refresh saved analyses", command=self.show_four_saved_results).pack(side="left", padx=4)
        top = ttk.Frame(tab)
        top.pack(fill="x")
        ttk.Button(top, text="Open record Excel", command=self.open_record_excel).pack(side="left", padx=4)
        ttk.Button(top, text="Open results folder", command=self.open_output).pack(side="left", padx=4)

        ttk.Label(
            top,
            text="Calculate once: C1, C2, C3 and joint for the same time window. FDD, SSI-COV and SSI-DATA.",
            font=("Segoe UI", 9, "italic"),
        ).pack(side="left", padx=14)

        self.results_views_nb = ttk.Notebook(tab)
        self.results_views_nb.pack(fill="both", expand=True, pady=5)
        self.total_results_tab = ttk.Frame(self.results_views_nb)
        self.component_results_tab = ttk.Frame(self.results_views_nb)
        self.results_views_nb.add(self.total_results_tab, text="Total results (joint)")
        self.results_views_nb.add(self.component_results_tab, text="Results by component / axis")

        self.results_nb = ttk.Notebook(self.total_results_tab)
        self.results_nb.pack(fill="both", expand=True)
        self.total_result_plots = results_panel.build_charts(self.results_nb, PlotPanel)
        self.total_result_tables = results_panel.build_tables(self.results_nb)
        for name, tree in self.total_result_tables.items():
            setattr(self, name, tree)
        results_panel.build_components(self, self.component_results_tab, PlotPanel)

        # Keep the four-panel comparison as a separate overview.
        four_tab = ttk.Frame(self.component_results_nb)
        self.component_results_nb.add(four_tab, text="Four analyses")
        four_nb = ttk.Notebook(four_tab)
        four_nb.pack(fill="both", expand=True)
        self.component_overview_plots = {}
        for method in ("SSI-COV", "SSI-DATA", "FDD"):
            frame = ttk.Frame(four_nb)
            four_nb.add(frame, text=method)
            panel = PlotPanel(frame)
            panel.pack(fill="both", expand=True)
            self.component_overview_plots[method] = panel
        results_panel.refresh_labels(self, eng.Config())

        self.result_note = tk.StringVar(value="")
        ttk.Label(tab, textvariable=self.result_note).pack(anchor="w")

    # AUTOMATION / AUDIT HELPERS

    def restore_definitive_defaults(self):
        defaults = {
            "definitive_min_persistence_pct": "50.0",
            "definitive_min_cross_record_mac": "0.98",
            "definitive_min_ssi_data_validation_pct": "70.0",
            "definitive_min_fdd_validation_pct": "70.0",
            "definitive_max_cv_f_pct": "1.5",
        }
        for key, value in defaults.items():
            self._v(key).set(value)
        if hasattr(self, "result_note"):
            self.result_note.set("Thesis defaults restored. Rebuild global validation to apply them to existing results.")

    def _duration_audit_from_existing_output(self, cfg=None):
        cfg = cfg or self.build_config()
        path = os.path.join(cfg.out_dir, "RESULTS_ALL_PROCESSED.xlsx")
        times = pd.DataFrame()
        if os.path.exists(path):
            try:
                times = pd.read_excel(path, sheet_name="00_Record_Times")
            except Exception:
                pass
        if times is None or len(times) == 0:
            frames = []
            for p in sorted(glob.glob(os.path.join(cfg.out_dir, "REGISTRO_*", "RESULTS_REGISTRO_*.xlsx"))):
                try:
                    rec = int(Path(p).parent.name.split("_")[-1])
                    tm = pd.read_excel(p, sheet_name="00_Tiempo")
                    tm.insert(0, "Source_Record", rec)
                    frames.append(tm)
                except Exception:
                    pass
            if frames:
                times = pd.concat(frames, ignore_index=True)
        return eng.resumir_duraciones_registros(times)

    def show_duration_audit(self):
        try:
            cfg = self.build_config()
            detail, summary = self._duration_audit_from_existing_output(cfg)
            if summary is None or len(summary) == 0:
                raise RuntimeError("No processed duration data were found. Process or export records first.")
            lines = ["AUTOMATIC DURATION AUDIT", ""]
            for _, r in summary.iterrows():
                lines.append(
                    f"{r.get('Duration_Group', '')}: {int(r.get('Records', 0))} records | "
                    f"R{int(r.get('First_Record', 0))}-R{int(r.get('Last_Record', 0))} | "
                    f"median {float(r.get('Median_Duration_min', float('nan'))):.3f} min | "
                    f"median samples {float(r.get('Median_Samples', float('nan'))):,.0f}"
                )
            if len(summary) > 1:
                lines += ["", "WARNING: Multiple acquisition-duration populations were detected.",
                          "This does not invalidate the OMA results, but duration sensitivity should be reported when comparing modal persistence/detectability."]
            else:
                lines += ["", "No strong duration split was detected."]
            messagebox.showinfo("Duration audit", "\n".join(lines))
        except Exception as e:
            messagebox.showerror("Duration audit", str(e))

    def run_preflight_audit(self):
        try:
            cfg = self.build_config()
            checks = []
            def add(level, text):
                checks.append((level, text))
            add("PASS" if os.path.isdir(cfg.base_dir) else "FAIL", f"Input folder: {cfg.base_dir}")
            try:
                os.makedirs(cfg.out_dir, exist_ok=True)
                add("PASS", f"Output folder writable/creatable: {cfg.out_dir}")
            except Exception:
                add("FAIL", f"Output folder cannot be created: {cfg.out_dir}")
            add("PASS" if 0 < cfg.fmin < cfg.fmax else "FAIL", f"Frequency range: {cfg.fmin:g}–{cfg.fmax:g} Hz")
            add("PASS" if cfg.ordmax > cfg.ordmin >= 2 else "FAIL", f"Model orders: {cfg.ordmin}–{cfg.ordmax}")
            add("PASS" if 0 <= cfg.ssi_data_match_mac <= 1 else "FAIL", f"SSI-DATA match MAC: {cfg.ssi_data_match_mac:.3f}")
            add("PASS" if cfg.ssi_data_match_freq_pct >= 0 else "FAIL", f"SSI-DATA frequency tolerance: {cfg.ssi_data_match_freq_pct:.3f}%")
            if cfg.usar_ssi_data:
                add("PASS", "SSI-DATA validation enabled")
            else:
                add("WARN", "SSI-DATA validation is disabled")
            add("PASS", f"Definitive criteria: persistence ≥ {cfg.definitive_min_persistence_pct:.1f}%, cross-record MAC ≥ {cfg.definitive_min_cross_record_mac:.3f}, SSI-DATA ≥ {cfg.definitive_min_ssi_data_validation_pct:.1f}%, FDD ≥ {cfg.definitive_min_fdd_validation_pct:.1f}%, CVf ≤ {cfg.definitive_max_cv_f_pct:.2f}%")
            detail, summary = self._duration_audit_from_existing_output(cfg)
            if summary is not None and len(summary) > 1:
                parts = [f"{str(r['Duration_Group'])}={int(r['Records'])} ({float(r['Median_Duration_min']):.2f} min)" for _, r in summary.iterrows()]
                add("WARN", "Unequal duration groups detected: " + ", ".join(parts))
            elif summary is not None and len(summary) == 1:
                add("PASS", f"Processed-record duration is approximately uniform ({float(summary.iloc[0]['Median_Duration_min']):.2f} min median)")
            else:
                add("INFO", "No processed duration table available yet")
            if getattr(self, "groups", None):
                add("PASS", f"Raw-data groups scanned: {len(self.groups)}")
            else:
                add("WARN", "Raw-data groups have not been scanned in this session")
            text = "\n".join(f"[{lvl}] {msg}" for lvl, msg in checks)
            messagebox.showinfo("Preflight audit", text)
        except Exception as e:
            messagebox.showerror("Preflight audit", str(e))

    def rebuild_postprocessing_only(self):
        """Rebuild COV↔DATA validation/global/definitive tables from saved Excels only."""
        try:
            # Force workbook hydration so COV↔DATA matching is recomputed with
            # the current GUI frequency/MAC thresholds rather than stale cache.
            self.results.clear()
            result = self.export_all_processed_results(notify=False)
            if not result:
                return
            path, collection, global_df, definitive_df, definitive_shapes_df = result
            self._populate_results_collection(
                collection,
                scope_label=f"Post-processing rebuilt ({len(collection)} records; raw TXT not reprocessed)",
                global_df=global_df,
                definitive_df=definitive_df,
                definitive_shapes_df=definitive_shapes_df,
            )
            messagebox.showinfo(
                "Post-processing rebuilt",
                "Validation/global/definitive results were rebuilt from the saved per-record Excel files.\n\n"
                "Raw acceleration TXT files were NOT reprocessed.\n\n"
                f"Output: {path}"
            )
        except Exception as e:
            messagebox.showerror("Post-processing", str(e))

    # CONFIG

    def build_config(self):
        cfg = eng.Config(
            base_dir=self.vars["base_dir"].get().strip(),
            out_dir=self.vars["out_dir"].get().strip(),
            analysis_components=self._v("analysis_components", "XYZ").get(),
            fmin=float(self.vars["fmin"].get().replace(",", ".")),
            fmax=float(self.vars["fmax"].get().replace(",", ".")),
            br=int(float(self.vars["br"].get())),
            decimation_factor=max(1, int(float(self.vars.get("decimation_factor", tk.StringVar(value="1")).get() or 1))),
            ordmin=int(float(self.vars["ordmin"].get())),
            ordmax=int(float(self.vars["ordmax"].get())),
            usar_ssi_data=bool(self.vars["ssi_data_enabled"].get()),
            ssi_data_br=int(float(self.vars["ssi_data_br"].get())),
            ssi_data_max_columns=int(float(self.vars["ssi_data_max_columns"].get())),
            ssi_data_eps_damp=float(self.vars["ssi_data_eps_damp"].get().replace(",", ".")),
            ssi_data_match_freq_pct=float(self.vars["ssi_data_match_freq_pct"].get().replace(",", ".")),
            ssi_data_match_mac=float(self.vars["ssi_data_match_mac"].get().replace(",", ".")),
            traslape_min_seg=float(self.vars["traslape"].get().replace(",", ".")),
            max_registros=0,
            max_seconds=float(self.vars["max_seconds"].get().replace(",", ".")),

            usar_detrend=bool(self.vars["filter_detrend"].get()),
            usar_wavelet=bool(self.vars["filter_wavelet"].get()),
            usar_savgol=bool(self.vars["filter_savgol"].get()),
            usar_kalman=bool(self.vars["filter_kalman"].get()),
            usar_mckf=bool(self.vars["filter_mckf"].get()),
            usar_butterworth=bool(self.vars["filter_butter"].get()),

            butter_order=int(float(self.vars["butter_order"].get())),
            wavelet_name=self.vars["wavelet_name"].get().strip(),
            wavelet_level=int(float(self.vars["wavelet_level"].get())),
            wavelet_threshold_scale=float(self.vars["wavelet_threshold"].get().replace(",", ".")),
            savgol_window=int(float(self.vars["savgol_window"].get())),
            savgol_polyorder=int(float(self.vars["savgol_poly"].get())),
            kalman_q_factor=float(self.vars["kalman_q"].get().replace(",", ".")),
            kalman_r_factor=float(self.vars["kalman_r"].get().replace(",", ".")),
            mckf_q_factor=float(self.vars["mckf_q"].get().replace(",", ".")),
            mckf_r_factor=float(self.vars["mckf_r"].get().replace(",", ".")),
            mckf_sigma_factor=float(self.vars["mckf_sigma"].get().replace(",", ".")),
            mckf_iterations=int(float(self.vars["mckf_iterations"].get())),

            damping_min=float(self.vars["damp_min"].get().replace(",", ".")),
            damping_max=float(self.vars["damp_max"].get().replace(",", ".")),
            eps_freq=float(self.vars["eps_freq"].get().replace(",", ".")),
            eps_damp=float(self.vars["eps_damp"].get().replace(",", ".")),
            mac_estable=float(self.vars["mac"].get().replace(",", ".")),
            fdd_n_singulares=int(float(self.vars["fdd_sv"].get())),
            fdd_prominence_factor=float(self.vars["fdd_prom"].get().replace(",", ".")),
            fdd_min_separacion_hz=float(self.vars["fdd_sep"].get().replace(",", ".")),
            dbscan_eps_local=float(self.vars["dbscan_eps"].get().replace(",", ".")),
            dbscan_min_samples=int(float(self.vars["dbscan_min"].get())),
            cluster_method=self.vars["cluster_method"].get().upper(),
            hdbscan_min_cluster_size=int(float(self.vars["hdb_min_cluster"].get())),
            hdbscan_min_samples=int(float(self.vars["hdb_min_samples"].get())),
            hdbscan_cluster_selection_epsilon=float(self.vars["hdb_epsilon"].get().replace(",", ".")),
            global_frequency_rule=self.vars["global_freq_rule"].get().strip().upper(),
            tolerancia_agrupamiento_modal_hz=float(self.vars["global_eps_hz"].get().replace(",", ".")),
            tolerancia_agrupamiento_modal_pct=float(self.vars["global_eps_pct"].get().replace(",", ".")),
            mac_agrupamiento_global=float(self.vars["global_mac_min"].get().replace(",", ".")),
            usar_mac_agrupamiento_global=bool(self.vars["global_use_mac"].get()),
            un_modo_por_registro_global=bool(self.vars["global_one_per_record"].get()),
            definitive_min_persistence_pct=float(self.vars["definitive_min_persistence_pct"].get().replace(",", ".")),
            definitive_min_cross_record_mac=float(self.vars["definitive_min_cross_record_mac"].get().replace(",", ".")),
            definitive_min_ssi_data_validation_pct=float(self.vars["definitive_min_ssi_data_validation_pct"].get().replace(",", ".")),
            definitive_min_fdd_validation_pct=float(self.vars["definitive_min_fdd_validation_pct"].get().replace(",", ".")),
            definitive_max_cv_f_pct=float(self.vars["definitive_max_cv_f_pct"].get().replace(",", ".")),
            num_sensors=int(float(self.vars["num_sensors"].get())),
            sensor_factors_text=",".join(str(v.get()).strip().replace(";", ",") for v in self.sensor_factor_vars),
            orientation_swap_sensors=self.vars["orientation_swap_sensors"].get().strip(),
            corregir_orientacion_real=bool(self.vars["orient_real"].get()),
            axis_x_direction=self.vars["axis_x_direction"].get(),
            axis_y_direction=self.vars["axis_y_direction"].get(),
            axis_z_direction=self.vars["axis_z_direction"].get(),
            axis_direction_status=self.vars["axis_direction_status"].get(),
            axis_direction_note=self.vars["axis_direction_note"].get(),
        )
        cfg.normalizar()
        if not self.vars["out_dir"].get().strip():
            self.vars["out_dir"].set(cfg.out_dir)
        return cfg

    def build_ai_config(self):
        cfg = self.build_config()
        aicfg = ai.AIConfig(
            enabled=bool(self.vars["ai_enabled"].get()),
            use_autoencoder=bool(self.vars["ai_autoencoder"].get()),
            use_lstm=bool(self.vars["ai_lstm"].get()),
            window_seconds=float(self.vars["ai_window_seconds"].get().replace(",", ".")),
            overlap=float(self.vars["ai_overlap"].get().replace(",", ".")),
            epochs=int(float(self.vars["ai_epochs"].get())),
            batch_size=int(float(self.vars["ai_batch"].get())),
            latent_dim=int(float(self.vars["ai_latent"].get())),
            threshold_percentile=float(self.vars["ai_threshold_pct"].get().replace(",", ".")),
            critical_threshold_percentile=float(self.vars["ai_critical_threshold_pct"].get().replace(",", ".")),
            analysis_records=self.vars["ai_analysis_records"].get().strip(),
            detect_peaks=bool(self.vars["ai_detect_peaks"].get()),
            peak_prominence=float(self.vars["ai_peak_prominence"].get().replace(",", ".")),
            peak_distance_windows=int(float(self.vars["ai_peak_distance"].get())),
            peak_above_threshold_only=bool(self.vars["ai_peak_above_threshold"].get()),
            lstm_sequence_length=int(float(self.vars["ai_lstm_seq"].get())),
            lstm_epochs=int(float(self.vars["ai_lstm_epochs"].get())),
            baseline_records=self.vars["ai_baseline_records"].get().strip(),
            validation_records=self.vars["ai_validation_records"].get().strip(),
            max_windows_per_record=int(float(self.vars["ai_max_windows_per_record"].get())),
            model_dir=os.path.join(cfg.out_dir, "MODELOS_IA"),
        )
        aicfg.normalize(cfg.out_dir)
        return aicfg

    def _toggle_ai_controls(self):
        enabled = bool(self.vars.get("ai_enabled", tk.BooleanVar(value=False)).get())
        self.ae_status.set(
            "Advanced AI ENABLED: selected modules will be included in the analysis."
            if enabled else
            "Advanced AI DISABLED: OMA analysis works without TensorFlow."
        )

    # SCAN / MANIFEST

    def _manifest_path(self, cfg):
        return os.path.join(cfg.out_dir, MANIFEST)

    def _load_manifest(self, cfg):
        p = self._manifest_path(cfg)
        self.manifest, note = batch_io.read_history(p)
        self._output_integrity_cache = {}
        if note:
            self._append_processing_log('[WARNING] ' + note)

    def _save_manifest(self, cfg):
        os.makedirs(cfg.out_dir, exist_ok=True)
        batch_io.write_json_atomic(self._manifest_path(cfg), self.manifest, backup=True)

    def _group_signature(self, group):
        sig = []
        for item in group["items"]:
            p = item["path"]
            try:
                st = os.stat(p)
                sig.append([os.path.abspath(p), int(st.st_size), int(st.st_mtime_ns)])
            except Exception:
                sig.append([os.path.abspath(p), -1, -1])
        return sig

    def _group_state(self, idx, group):
        key = str(idx)
        sig = self._group_signature(group)
        old = self.manifest.get(key)
        if old and old.get("analysis_components", "XYZ") != self._v("analysis_components", "XYZ").get():
            return "MODIFICADO"
        if old is None:
            workbook = Path(self._v("out_dir").get()) / f"REGISTRO_{idx:03d}" / f"RESULTS_REGISTRO_{idx:03d}.xlsx"
            return "PARTIAL" if workbook.exists() else "NUEVO"
        if old.get("signature") != sig:
            return "MODIFICADO"
        workbook = Path(self._v('out_dir').get()) / f'REGISTRO_{idx:03d}' / f'RESULTS_REGISTRO_{idx:03d}.xlsx'
        try:
            info = workbook.stat()
            key = (str(workbook), info.st_size, info.st_mtime_ns)
        except OSError:
            return 'PARTIAL'
        cache = getattr(self, '_output_integrity_cache', {})
        if key not in cache:
            cache[key] = batch_io.result_workbook_is_valid(workbook)
            self._output_integrity_cache = cache
        if not cache[key]:
            return 'PARTIAL'
        return "PROCESADO"

    def scan_data(self):
        """Scan sensor folders in a background thread to keep the UI responsive."""
        if self.scanning_active:
            self.status_var.set("Scan already in progress...")
            return

        try:
            cfg = self.build_config()
            os.makedirs(cfg.out_dir, exist_ok=True)
            self._load_manifest(cfg)
        except Exception as e:
            messagebox.showerror("Scan", str(e))
            return

        self.scanning_active = True
        self.status_var.set("Scanning files...")
        self.progress.start(12)

        # Clear table before scanning without blocking the UI.
        for x in self.data_tree.get_children():
            self.data_tree.delete(x)

        def scan_logger(msg):
            self.after(0, lambda m=str(msg): self.status_var.set(m))
            if hasattr(self, "proc_log"):
                self.after(0, lambda m=str(msg): self._append_processing_log(f"[SCAN] {m}"))

        def worker():
            try:
                sensors = eng.listar_archivos_sensores(
                    cfg.base_dir,
                    logger=scan_logger,
                    num_sensors=cfg.num_sensors
                )
                scan_logger("Matching records by common time overlap...")
                groups = eng.emparejar_archivos(
                    sensors,
                    cfg.traslape_min_seg,
                    logger=scan_logger
                )
                self.after(0, lambda: self._apply_scan_results(cfg, groups))
            except Exception as e:
                self.after(0, lambda err=str(e): self._scan_failed(err))

        threading.Thread(target=worker, daemon=True).start()

    def _scan_failed(self, error_text):
        self.scanning_active = False
        self.progress.stop()
        self.status_var.set("Scan error")
        messagebox.showerror("Scan", error_text)

    def _apply_scan_results(self, cfg, groups):
        try:
            self.groups = groups
            self._rebuild_data_tree_columns(cfg.num_sensors)

            for x in self.data_tree.get_children():
                self.data_tree.delete(x)

            pending = 0
            processed = 0
            rec_values = []

            for idx, g in enumerate(groups, start=1):
                state = self._group_state(idx, g)
                pending += state in {"NUEVO", "MODIFICADO", "PARTIAL"}
                processed += state == "PROCESADO"

                names = [os.path.basename(x["path"]) for x in g["items"]]
                self.data_tree.insert(
                    "", "end", iid=str(idx),
                    values=[idx, {"NUEVO": "NEW", "MODIFICADO": "MODIFIED", "PROCESADO": "PROCESSED"}.get(state, state), f"{g['overlap']:.1f}", *names]
                )
                rec_values.append(str(idx))

            self.record_combo["values"] = rec_values or ["1"]
            if rec_values and self.record_var.get() not in rec_values:
                self.record_var.set(rec_values[0])

            self.m_groups.set(str(len(groups)))
            self.m_pending.set(str(pending))
            self.m_processed.set(str(processed))

            # Refrescar vista de procesamiento.
            if hasattr(self, "proc_tree") and not self.processing_active:
                for item in self.proc_tree.get_children():
                    self.proc_tree.delete(item)

                try:
                    ai_now = self.build_ai_config()
                    for idx, g in enumerate(groups, start=1):
                        state = self._group_state(idx, g)
                        self.proc_tree.insert(
                            "", "end", iid=f"proc_{idx}",
                            values=(
                                idx,
                                state,
                                "100%" if state == "PROCESADO" else ("Tables saved" if state == "PARTIAL" else "0%"),
                                cfg.cluster_method,
                                "YES" if ai_now.enabled else "NO",
                                "Completed and saved" if state == "PROCESADO" else ("Tables saved; export incomplete" if state == "PARTIAL" else "Available"),
                            )
                        )
                except Exception:
                    pass

            self.update_processing_matrix_preview()
            self.plot_history()

            self.status_var.set(f"Ready: {len(groups)} records detected")
        finally:
            self.scanning_active = False
            self.progress.stop()


    # PROCESS

    def _selected_group_indices(self, mode):
        if not self.groups:
            return []

        if mode == "component_plan":
            records = list(self._component_run_indices)
            if getattr(self, "_component_resume", False):
                records = [record for record in records if self._group_state(record, self.groups[record-1]) != "PROCESADO"]
            return records

        if mode == "all":
            return list(range(1, len(self.groups) + 1))

        if mode == "changed":
            return [
                i for i, g in enumerate(self.groups, start=1)
                if self._group_state(i, g) in {"NUEVO", "MODIFICADO", "PARTIAL"}
            ]

        # DATA tab: preserve Shift/Ctrl extended multi-selection.
        if mode == "selected_data":
            selected = []
            try:
                for iid in self.data_tree.selection():
                    vals = self.data_tree.item(iid, "values")
                    if vals:
                        selected.append(int(vals[0]))
                    else:
                        selected.append(int(iid))
            except Exception:
                selected = []

            if selected:
                return sorted(set(selected))

            # Use the top Record selector when no DATA rows are selected.
            try:
                rec = int(self.record_var.get())
                if 1 <= rec <= len(self.groups):
                    return [rec]
            except Exception:
                pass
            return []

        # PROCESSING tab: this is the important multi-select path.
        # Shift selects a contiguous range and Ctrl selects individual rows.
        # Read ALL selected queue rows instead of the single global Record value.
        if mode == "selected_processing":
            selected = []
            try:
                for iid in self.proc_tree.selection():
                    vals = self.proc_tree.item(iid, "values")
                    if vals:
                        rec = int(vals[0])
                        if 1 <= rec <= len(self.groups):
                            selected.append(rec)
            except Exception:
                selected = []

            if selected:
                return sorted(set(selected))

            # Use the top Record selector when no processing rows are selected.
            try:
                rec = int(self.record_var.get())
                if 1 <= rec <= len(self.groups):
                    return [rec]
            except Exception:
                pass
            return []

        # Backward-compatible generic selected mode.
        try:
            proc_selected = []
            for iid in self.proc_tree.selection():
                vals = self.proc_tree.item(iid, "values")
                if vals:
                    proc_selected.append(int(vals[0]))
            if proc_selected:
                return sorted(set(proc_selected))
        except Exception:
            pass

        try:
            data_selected = []
            for iid in self.data_tree.selection():
                vals = self.data_tree.item(iid, "values")
                if vals:
                    data_selected.append(int(vals[0]))
                else:
                    data_selected.append(int(iid))
            if data_selected:
                return sorted(set(data_selected))
        except Exception:
            pass

        try:
            rec = int(self.record_var.get())
            if 1 <= rec <= len(self.groups):
                return [rec]
        except Exception:
            pass

        return []

    def start_processing(self, mode):
        if getattr(self, '_close_requested', False):
            return
        if getattr(self, "results_window_active", False):
            messagebox.showinfo("Processing", "Wait for the active time-window calculation to finish.")
            return
        if mode != "component_plan":
            return self.start_component_plan(mode)
        if self.processing_active:
            messagebox.showinfo("Processing", "A processing job is already active. Finish the current record or use Stop after current before starting another one.")
            return

        if not self.groups:
            messagebox.showinfo(
                "Processing",
                "First click 'Scan / refresh' and wait for the records to appear."
            )
            return

        idxs = self._selected_group_indices(mode)
        if not idxs:
            messagebox.showinfo("Processing", "There are no records to process with that criterion.")
            return

        try:
            cfg = self.build_config()
            ai_cfg = self.build_ai_config()
            if mode == "component_plan":
                from dataclasses import replace
                cfg = replace(self._component_plan_cfg, out_dir=cfg.out_dir,
                    analysis_components=cfg.analysis_components, usar_ssi_data=True)
                cfg.normalizar()
                # This plan is modal identification; optional AI retains its own full-input workflow.
                ai_cfg.enabled = False
        except Exception as e:
            messagebox.showerror("Parameters", str(e))
            return

        # Traceability: store the exact project/data/parameter configuration used for this run.
        self._auto_save_project_config(out_dir=cfg.out_dir)

        self._active_run_out_dir = cfg.out_dir
        geometry_path = self.vars['geometry_path'].get().strip()
        self.stop_after_current = False
        self.processing_active = True
        self.processing_total = len(idxs)
        self.processing_completed = 0

        self.pause_requested = False
        self.pause_active = False
        self.pause_next_phase = ""
        self.pause_event.set()

        # Start timer / ETA
        self.processing_start_ts = time.monotonic()
        self.record_start_ts = None
        self.current_pause_started_ts = None
        self.processing_pause_seconds = 0.0
        self.record_pause_seconds = 0.0
        self.record_durations = []
        self.current_record_percent_value = 0.0
        self.current_queue_pos = 0
        self.current_queue_total = len(idxs)

        self.proc_elapsed.set("Elapsed: 00:00")
        self.proc_record_eta.set("Record ETA: calculating...")
        self.proc_total_eta.set("Total ETA: calculating...")
        self.proc_finish_est.set("Estimated finish: calculating...")
        self._start_eta_display()

        self.progress.start(10)
        self.processing_progress["maximum"] = 100
        self.processing_progress["value"] = 0
        self.record_phase_progress["value"] = 0
        self.proc_record_percent.set("0% of record")
        self.proc_total_percent.set("0% total")
        self.proc_current_record.set("Record: —")
        self.proc_current_phase.set("Phase: WAITING")
        self._reset_phase_flow()
        self.status_var.set(f"Processing {len(idxs)} record(s)...")
        self.proc_stage.set(f"Queue prepared: {len(idxs)} record(s)")
        self._prepare_processing_queue(idxs, cfg, ai_cfg)
        self._append_processing_log(
            f"Start: {len(idxs)} record(s) | sensors={cfg.num_sensors} | "
            f"components={components.label(cfg.analysis_components)} | channels={len(components.indices(cfg))} | clustering={cfg.cluster_method} | "
            f"IA={'ON' if ai_cfg.enabled else 'OFF'}"
        )

        # Switch automatically to the PROCESSING tab.
        try:
            self.nb.select(self.tab["procesamiento"])
        except Exception:
            pass

        def worker():
            errors = []
            stopped = False

            for pos, idx in enumerate(idxs, start=1):
                self.record_start_ts = time.monotonic()
                self.record_pause_seconds = 0.0
                self.current_record_percent_value = 0.0
                self.current_queue_pos = pos
                self.current_queue_total = len(idxs)

                self.after(0, self._reset_phase_flow)
                self.after(0, lambda i=idx, p=pos: self._set_processing_phase(
                    i, p, len(idxs), "LECTURA", 1, "Preparing record"
                ))

                try:
                    self._set_status_thread(f"Processing record {idx} ({pos}/{len(idxs)})")

                    last_stage = {"key": None}

                    def stage_cb(key, percent, detail, i=idx, p=pos):
                        key_u = str(key).upper()

                        # Phase transition checkpoint executed before the next engine stage.
                        if last_stage["key"] is not None and key_u != last_stage["key"]:
                            self._wait_if_paused_worker(
                                i, p, len(idxs), key_u
                            )

                        last_stage["key"] = key_u

                        self.after(
                            0,
                            lambda k=key_u, pc=percent, d=detail, rec=i, qp=p:
                                self._set_processing_phase(rec, qp, len(idxs), k, pc, d)
                        )

                    result = eng.analizar_grupo(
                        self.groups[idx-1], idx, cfg,
                        logger=self._set_status_thread,
                        geometria_path=geometry_path,
                        stage_callback=stage_cb,
                    )
                    self._cache_result(idx, result)

                    # Checkpoint after OMA and before AI/export.
                    self._wait_if_paused_worker(
                        idx, pos, len(idxs), "IA" if ai_cfg.enabled else "EXPORTACION"
                    )

                    # optional advanced AI
                    if ai_cfg.enabled:
                        self.after(0, lambda i=idx, p=pos: self._set_processing_phase(
                            i, p, len(idxs), "IA", 95,
                            f"IA opcional: AE={ai_cfg.use_autoencoder}, LSTM={ai_cfg.use_lstm}"
                        ))
                        ai.run_optional_ai_for_record(
                            eng, self.groups[idx-1], idx, cfg, ai_cfg,
                            logger=self._set_status_thread
                        )

                    if ai_cfg.enabled:
                        self._wait_if_paused_worker(
                            idx, pos, len(idxs), "EXPORTACION"
                        )

                    self.after(0, lambda i=idx, p=pos: self._set_processing_phase(
                        i, p, len(idxs), "EXPORTACION", 98,
                        "Saving final traceability and manifest"
                    ))

                    previous_manifest_entry = self.manifest.get(str(idx))
                    self.manifest[str(idx)] = {
                        "signature": self._group_signature(self.groups[idx-1]),
                        "processed_at": datetime.now().isoformat(timespec="seconds"),
                        "method": cfg.cluster_method,
                        "num_sensors": cfg.num_sensors,
                        "channels": len(components.indices(cfg)),
                        "analysis_components": cfg.analysis_components,
                        "ai_enabled": ai_cfg.enabled,
                    }
                    try:
                        self._save_manifest(cfg)
                    except Exception:
                        if previous_manifest_entry is None:
                            self.manifest.pop(str(idx), None)
                        else:
                            self.manifest[str(idx)] = previous_manifest_entry
                        raise

                    # Active record runtime excluding paused intervals.
                    if self.record_start_ts is not None:
                        active_record_seconds = max(
                            0.0,
                            time.monotonic() - self.record_start_ts - self.record_pause_seconds
                        )
                        self.record_durations.append(active_record_seconds)

                    self.processing_completed += 1
                    self.after(0, lambda i=idx, p=pos: self._finish_processing_phase(
                        i, p, len(idxs)
                    ))

                except Exception as e:
                    try:
                        batch_io.save_error(cfg.out_dir, idx, e)
                    except Exception:
                        traceback.print_exc()
                    errors.append((idx, str(e)))
                    self.processing_completed += 1
                    self.after(0, lambda i=idx, msg=str(e), p=pos: (
                        self._update_processing_row(
                            i, status="ERROR", progress="100%", note=msg[:90]
                        ),
                        self.proc_current_phase.set("Phase: ERROR"),
                        self.proc_record_percent.set("100% of record"),
                        self.record_phase_progress.configure(value=100),
                        self.processing_progress.configure(
                            value=100.0 * p / max(1, len(idxs))
                        ),
                        self.proc_total_percent.set(
                            f"{100.0 * p / max(1, len(idxs)):.1f} % total"
                        )
                    ))
                    self._set_status_thread(f"[ERROR] Record {idx}: {e}")

                # Release large temporary arrays between records once Excel/PNG
                # outputs and bounded cache entries are committed.
                try:
                    result = None
                except Exception:
                    pass
                self._performance_cleanup()

                # Stop between records to avoid leaving a partial analysis.
                if self.stop_after_current:
                    stopped = True
                    self._set_status_thread("[CONTROL] Processing stopped at the user request.")
                    break

            self.after(0, lambda: self._processing_done(cfg, errors, stopped=stopped))

        threading.Thread(target=worker, daemon=True).start()

    def _set_status_thread(self, text):
        def update():
            msg = str(text)
            self.status_var.set(msg)
            self._append_processing_log(msg)

            # Infer an approximate stage label from engine log messages.
            low = msg.lower()
            if "fs promedio" in low or "matriz" in low:
                self.proc_stage.set("Synchronization / OMA matrix")
            elif "fdd" in low or "welch" in low:
                self.proc_stage.set("Welch / FDD")
            elif "ssi-data" in low or "ssi_data" in low:
                self.proc_stage.set("SSI-DATA / stabilization")
            elif "ssi" in low or "polo" in low:
                self.proc_stage.set("SSI / stabilization")
            elif "ia-" in low or "autoencoder" in low or "lstm" in low:
                self.proc_stage.set("Advanced AI")
        self.after(0, update)

    def _processing_done(self, cfg, errors, stopped=False):
        self.progress.stop()
        self._stop_eta_display()

        final_elapsed = self._active_elapsed_total()
        self.processing_active = False
        self.stop_after_current = False

        if hasattr(self, "proc_elapsed"):
            self.proc_elapsed.set(
                f"Final elapsed: {self._format_seconds(final_elapsed)}"
            )
            self.proc_record_eta.set("Record ETA: 00:00")
            self.proc_total_eta.set("Total ETA: 00:00")
            self.proc_finish_est.set(
                f"Completed: {datetime.now().strftime('%H:%M:%S')}"
            )

        self.pause_requested = False
        self.pause_active = False
        self.pause_next_phase = ""
        self.pause_event.set()

        if getattr(self, '_close_requested', False):
            if hasattr(self, '_component_run_queue'):
                batch_io.safe_save_state(self, self.vars['component_output_root'].get(),
                    self._component_run_indices, cfg.analysis_components, 'Stopped for safe close')
                del self._component_run_queue
            self._auto_save_project_config(out_dir=cfg.out_dir)
            return

        if stopped:
            self.proc_stage.set("STOPPED after current record")
        elif errors:
            self.proc_stage.set(f"Completed with {len(errors)} error(s)")
        else:
            self.proc_stage.set("Processing completed")
            self.processing_progress["value"] = 100
            self.proc_total_percent.set("100.0% total")

        self._append_processing_log(
            f"Processing finished. Completed={self.processing_completed}/{self.processing_total}; "
            f"errors={len(errors)}; stopped={'yes' if stopped else 'no'}."
        )

        if hasattr(self, "_component_run_queue"):
            self._component_plan_errors.extend(errors)
            batch_io.safe_save_state(self, self.vars["component_output_root"].get(), self._component_run_indices, cfg.analysis_components, "Stopped" if stopped else "Component finished")
            if self._component_run_queue and not stopped:
                self._append_processing_log("Completed " + components.label(cfg.analysis_components) + "; next component analysis follows.")
                self._launch_next_component_run()
                return
            root = self.vars["component_output_root"].get()
            try:
                components.write_plan_summary(root)
                self._auto_save_project_config(out_dir=cfg.out_dir)
            except Exception as exc:
                self._component_plan_errors.append(("summary", str(exc)))
            errors = list(self._component_plan_errors)
            del self._component_run_queue
            self.component_output_info.set("Component plan output: " + root)

        self.scan_data()
        self.refresh_active_tab()
        if self._v("calculate_four_components", True).get() and self._v("component_output_root", "").get():
            self.show_four_saved_results()

        if errors:
            messagebox.showwarning(
                "Completed with warnings",
                "\n".join(f"Record {i}: {e}" for i, e in errors[:10])
            )
        elif stopped:
            messagebox.showinfo(
                "Processing stopped",
                "Processing stopped after the current record was completed."
            )
        else:
            messagebox.showinfo(
                "Completed",
                f"Processing completed.\nOutput:\n{cfg.out_dir}"
            )

    # PERFORMANCE / BOUNDED CACHES

    def _cache_result(self, rec, result):
        """Keep only the most recent full GUI result dictionaries in RAM."""
        rec = int(rec)
        if rec in self.results:
            try:
                self.results.pop(rec, None)
            except Exception:
                pass
        self.results[rec] = result
        while len(self.results) > int(self._result_cache_limit):
            oldest = next(iter(self.results))
            if oldest == rec and len(self.results) == 1:
                break
            self.results.pop(oldest, None)
        return result

    def _cache_signal(self, rec, payload):
        """Keep only the most recently viewed synchronized signal in RAM."""
        rec = int(rec)
        if rec in self.signal_cache:
            try:
                self.signal_cache.pop(rec, None)
            except Exception:
                pass
        self.signal_cache[rec] = payload
        while len(self.signal_cache) > int(self._signal_cache_limit):
            oldest = next(iter(self.signal_cache))
            if oldest == rec and len(self.signal_cache) == 1:
                break
            self.signal_cache.pop(oldest, None)
        return payload

    def _performance_cleanup(self):
        """Safe cleanup between records; never deletes files or active results."""
        try:
            eng.liberar_memoria_temporal()
        except Exception:
            gc.collect()

    # LOAD RESULT / SIGNAL

    def current_record(self):
        try:
            return int(self.record_var.get())
        except Exception:
            return 1

    def _record_folder(self):
        cfg = self.build_config()
        return os.path.join(cfg.out_dir, f"REGISTRO_{self.current_record():03d}")

    def load_result_from_excel(self, rec=None, summary_only=False, out_dir=None):
        rec = rec or self.current_record()

        # A freshly processed record may already be cached in memory. Older
        # engine returns did not include the complete FDD curves, although the
        # workbook itself did contain sheet 02B_FDD_curvas. Only return the
        # cache directly when the FDD data needed by the GUI are present;
        # otherwise reload/hydrate the result from the workbook below.
        if out_dir is None and rec in self.results:
            cached = self.results.pop(rec)
            self.results[rec] = cached
            curves = cached.get("fdd_curvas")
            comp = cached.get("fdd_vs_ssi")
            curves_ok = curves is not None and hasattr(curves, "__len__") and len(curves) > 0
            comp_ok = comp is not None and hasattr(comp, "__len__")
            if curves_ok and comp_ok:
                return cached

        cfg = self.build_config()
        folder = os.path.join(out_dir or cfg.out_dir, f"REGISTRO_{rec:03d}")
        candidates = [
            os.path.join(folder, f"RESULTS_REGISTRO_{rec:03d}.xlsx"),
            os.path.join(folder, f"RESULTADOS_REGISTRO_{rec:03d}.xlsx"),
        ]
        xlsx = next((p for p in candidates if os.path.exists(p)), None)
        if not xlsx:
            return None

        try:
            xls = pd.ExcelFile(xlsx)
            saved_components = "XYZ"
            if "00_Configuracion" in xls.sheet_names:
                saved_cfg = pd.read_excel(xlsx, sheet_name="00_Configuracion")
                if {"Parametro", "Valor"}.issubset(saved_cfg.columns):
                    saved_values = dict(zip(saved_cfg["Parametro"], saved_cfg["Valor"]))
                    saved_components = components.normalize(saved_values.get("analysis_components", "XYZ"))
            result = {
                "excel": xlsx,
                "analysis_components": saved_components,
                "registro": rec,
                "welch": (pd.DataFrame() if summary_only else pd.read_excel(xlsx, sheet_name="01_Welch")),
                "fdd": pd.read_excel(xlsx, sheet_name="02_FDD_picos"),
                "fdd_curvas": (
                    pd.read_excel(xlsx, sheet_name="02B_FDD_curvas")
                    if "02B_FDD_curvas" in xls.sheet_names
                    else pd.DataFrame()
                ),
                "fdd_vs_ssi": (
                    pd.read_excel(xlsx, sheet_name="06_FDD_vs_SSI")
                    if "06_FDD_vs_SSI" in xls.sheet_names
                    else pd.DataFrame()
                ),
                "polos": (pd.DataFrame() if summary_only else pd.read_excel(xlsx, sheet_name="03_SSI_polos")),
                "stable": (
                    pd.DataFrame() if summary_only else
                    (pd.read_excel(xlsx, sheet_name="04_Clusters_IA")
                     if "04_Clusters_IA" in xls.sheet_names
                     else pd.read_excel(xlsx, sheet_name="04_DBSCAN"))
                ),
                "modos": pd.read_excel(xlsx, sheet_name="05_Modos"),
                "ssi_data_polos": (
                    pd.DataFrame() if summary_only else
                    (pd.read_excel(xlsx, sheet_name="08_SSI_DATA_poles")
                     if "08_SSI_DATA_poles" in xls.sheet_names else pd.DataFrame())
                ),
                "ssi_data_stable": (
                    pd.DataFrame() if summary_only else
                    (pd.read_excel(xlsx, sheet_name="09_SSI_DATA_clusters")
                     if "09_SSI_DATA_clusters" in xls.sheet_names else pd.DataFrame())
                ),
                "ssi_data_modos": (
                    pd.read_excel(xlsx, sheet_name="10_SSI_DATA_modes")
                    if "10_SSI_DATA_modes" in xls.sheet_names else pd.DataFrame()
                ),
                "ssi_data_ordered": (
                    pd.read_excel(xlsx, sheet_name="10B_SSI_DATA_Validation")
                    if "10B_SSI_DATA_Validation" in xls.sheet_names
                    else (pd.read_excel(xlsx, sheet_name="10B_SSI_DATA_Ordered")
                          if "10B_SSI_DATA_Ordered" in xls.sheet_names else pd.DataFrame())
                ),
                "ssi_cov_vs_data": (
                    pd.read_excel(xlsx, sheet_name="11_COV_vs_DATA")
                    if "11_COV_vs_DATA" in xls.sheet_names else pd.DataFrame()
                ),
                "ssi_data_shapes_xyz": (
                    pd.read_excel(xlsx, sheet_name="12_SSI_DATA_shapes")
                    if "12_SSI_DATA_shapes" in xls.sheet_names else pd.DataFrame()
                ),
                "ssi_data_formas": [],
                "formas": [],
            }

            # Reconstruct SSI-DATA modal vectors when the workbook contains
            # exported X/Y/Z shapes. This enables threshold-only revalidation
            # without recalculating the raw SSI-DATA identification.
            data_shapes = result.get("ssi_data_shapes_xyz")
            if data_shapes is not None and len(data_shapes) and "Mode" in data_shapes.columns:
                for mode in sorted(pd.to_numeric(data_shapes["Mode"], errors="coerce").dropna().astype(int).unique()):
                    g = data_shapes[pd.to_numeric(data_shapes["Mode"], errors="coerce") == mode].copy()
                    if "Sensor" in g.columns:
                        g["_sensor_num"] = pd.to_numeric(g["Sensor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
                        g = g.sort_values("_sensor_num")
                    vals = []
                    for _, row in g.iterrows():
                        vals.extend([
                            float(pd.to_numeric(row.get("X"), errors="coerce")),
                            float(pd.to_numeric(row.get("Y"), errors="coerce")),
                            float(pd.to_numeric(row.get("Z"), errors="coerce")),
                        ])
                    result["ssi_data_formas"].append(np.asarray(vals, dtype=float))

            # Existing COV vectors are reconstructed immediately below. After
            # both vector sets are available, the comparison is recalculated
            # with the CURRENT GUI thresholds. Until then, keep a filtered
            # backward-compatible comparison as a safe fallback.
            comp = result.get("ssi_cov_vs_data")
            if comp is not None and len(comp):
                d = pd.to_numeric(comp.get("Frequency_Difference_%"), errors="coerce")
                m = pd.to_numeric(comp.get("MAC_COV_DATA"), errors="coerce")
                keep = (d <= float(cfg.ssi_data_match_freq_pct)) & (m >= float(cfg.ssi_data_match_mac))
                result["ssi_cov_vs_data"] = comp.loc[keep].copy().reset_index(drop=True)

            # New format: Mode, Frequency_Hz, Sensor, X, Y, Z
            if "07_Modal_Shapes_XYZ" in xls.sheet_names:
                shapes = pd.read_excel(xlsx, sheet_name="07_Modal_Shapes_XYZ")
                if len(shapes):
                    for mode in sorted(pd.to_numeric(shapes["Mode"], errors="coerce").dropna().astype(int).unique()):
                        g = shapes[pd.to_numeric(shapes["Mode"], errors="coerce") == mode].copy()
                        if "Sensor" in g.columns:
                            g["_sensor_num"] = pd.to_numeric(
                                g["Sensor"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
                            )
                            g = g.sort_values("_sensor_num")
                        vals = []
                        for _, row in g.iterrows():
                            vals.extend([
                                float(pd.to_numeric(row.get("X"), errors="coerce")),
                                float(pd.to_numeric(row.get("Y"), errors="coerce")),
                                float(pd.to_numeric(row.get("Z"), errors="coerce")),
                            ])
                        result["formas"].append(np.asarray(vals, dtype=float))
            elif "07_Formas_modales" in xls.sheet_names:
                # Backward compatibility with previous files. Labels are converted to X/Y/Z in the UI.
                shapes = pd.read_excel(xlsx, sheet_name="07_Formas_modales")
                mode_cols = [c for c in shapes.columns if str(c).startswith("Modo_")]
                for c in mode_cols:
                    result["formas"].append(pd.to_numeric(shapes[c], errors="coerce").to_numpy(float))

            # True smart revalidation: if both exported shape sets exist,
            # rematch COV↔DATA from scratch with current frequency/MAC limits.
            if (result.get("formas") and result.get("ssi_data_formas")
                    and result.get("modos") is not None and result.get("ssi_data_modos") is not None):
                try:
                    result["ssi_cov_vs_data"] = eng.comparar_ssicov_ssidata(
                        result.get("modos"), result.get("formas"),
                        result.get("ssi_data_modos"), result.get("ssi_data_formas"),
                        freq_tol_pct=cfg.ssi_data_match_freq_pct,
                        mac_min=cfg.ssi_data_match_mac,
                    )
                except Exception:
                    pass
            result["ssi_data_ordered"] = eng.tabla_ssi_data_validacion(
                result.get("modos"), result.get("ssi_data_modos"), result.get("ssi_cov_vs_data")
            )

            if not summary_only and out_dir is None:
                self._cache_result(rec, result)
            return result
        except Exception:
            return None

    def get_signals(self):
        rec = self.current_record()
        if rec in self.signal_cache:
            payload = self.signal_cache.pop(rec)
            self.signal_cache[rec] = payload
            return payload
        if not self.groups or rec < 1 or rec > len(self.groups):
            return None
        cfg = self.build_config()
        group = self.groups[rec-1]
        data = [eng.leer_txt_acelerometro(x["path"]) for x in group["items"]]
        t, matrix, fs, _, _ = eng.sincronizar_sensores(data, max_seconds=cfg.max_seconds)
        calibrated = eng.aplicar_sensibilidad(matrix, cfg.sensibilidades())
        filtered_local = eng.preparar_matriz_oma(calibrated, fs, cfg)
        raw_real = eng.corregir_orientacion_sensores(calibrated, cfg.corregir_orientacion_real, swap_sensors=cfg.sensores_swap())
        filt_real = eng.corregir_orientacion_sensores(filtered_local, cfg.corregir_orientacion_real, swap_sensors=cfg.sensores_swap())
        payload = (t, raw_real, filt_real, fs)
        self._cache_signal(rec, payload)
        return payload

    # PLOTS

    @staticmethod
    def _mac_value(phi_i, phi_j):
        a = np.asarray(phi_i, dtype=float).reshape(-1)
        b = np.asarray(phi_j, dtype=float).reshape(-1)
        if not components.same_support(a, b):
            return np.nan
        if len(a) == 0 or len(b) == 0:
            return np.nan
        n = min(len(a), len(b))
        a = a[:n]
        b = b[:n]
        mask = np.isfinite(a) & np.isfinite(b)
        if not np.any(mask):
            return np.nan
        a = a[mask]
        b = b[mask]
        den = float(np.dot(a, a) * np.dot(b, b))
        if den <= 0:
            return np.nan
        return float((np.dot(a, b) ** 2) / den)

    @staticmethod
    def _set_equal_3d_axes(ax, xyz, pad=0.15):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.size == 0:
            return
        mins = np.nanmin(xyz, axis=0)
        maxs = np.nanmax(xyz, axis=0)
        center = (mins + maxs) / 2.0
        span = np.nanmax(maxs - mins)
        span = 1.0 if not np.isfinite(span) or span <= 0 else span
        half = (1.0 + pad) * span / 2.0
        ax.set_xlim(center[0] - half, center[0] + half)
        ax.set_ylim(center[1] - half, center[1] + half)
        ax.set_zlim(center[2] - half, center[2] + half)

    def _compute_mac_matrix(self, result):
        formas = result.get("formas") or []
        if not formas:
            return None
        n = len(formas)
        mat = np.full((n, n), np.nan, dtype=float)
        for i in range(n):
            for j in range(n):
                mat[i, j] = self._mac_value(formas[i], formas[j])
        return mat

    def _mac_col_from_df(self, df):
        for c in ["MAC", "MAC_mediana", "MAC_media", "MAC median", "MAC Median"]:
            if c in df.columns:
                return c
        return None


    def axis_indices(self):
        axis = self.axis_var.get()
        if axis == "X":
            return [0, 3, 6, 9, 12]
        if axis == "Y":
            return [1, 4, 7, 10, 13]
        if axis == "Z":
            return [2, 5, 8, 11, 14]
        return list(range(15))

    def plot_filtering(self):
        try:
            sig = self.get_signals()
            if sig is None:
                messagebox.showinfo("Filtering", "Scan the data first.")
                return
            t, raw, filt, fs = sig
            sensor = int(self.filter_sensor.get().replace("S", "")) - 1
            offset = {"X": 0, "Y": 1, "Z": 2}.get(self.axis_var.get(), 0)
            ch = sensor*3 + offset

            ax = self.filter_plot.reset()
            ax.plot(t, raw[:, ch], lw=0.65, alpha=0.65, label="Raw/calibrated")
            ax.plot(t, filt[:, ch], lw=0.75, label="Filtered")
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Acceleration (m/s²)")
            cfg = self.build_config()
            shown_axis = directions.AXES[offset]
            ax.set_title(f"Record {self.current_record()} · {self.filter_sensor.get()} · {directions.channel_label(shown_axis, directions.mapping_from_config(cfg))} · {cfg.axis_direction_status} · fs={fs:.2f} Hz")
            ax.grid(alpha=0.25)
            ax.legend()
            self.filter_plot.draw()
            cfg = self.build_config()
            self.filter_info.set(
                f"Samples: {len(t)} | fs={fs:.2f} Hz | {eng.resumen_filtros(cfg)}"
            )
            self.filter_active_text.set(f"Active filters: {eng.resumen_filtros(cfg)}")
        except Exception as e:
            messagebox.showerror("Filtering", str(e))


    def calculate_fdd_video(self):
        """Compute sliding-window FDD-SVD in a background thread for playback and optional GIF export."""
        if self.fdd_video_calculating:
            self.fdd_video_status.set(
                "Time-varying FDD: a computation is already in progress."
            )
            return

        if not self.groups:
            messagebox.showinfo(
                "Time-varying FDD",
                "Scan the data in the DATA tab first."
            )
            return

        try:
            rec = self.current_record()
            if rec < 1 or rec > len(self.groups):
                raise RuntimeError("The selected record is not valid.")

            cfg = self.build_config()
            group = self.groups[rec - 1]

            window_s = float(
                self.fdd_video_window.get().replace(",", ".")
            )
            step_s = float(
                self.fdd_video_step.get().replace(",", ".")
            )
            if window_s <= 0 or step_s <= 0:
                raise ValueError(
                    "Window and step must be greater than zero."
                )
        except Exception as e:
            messagebox.showerror("Time-varying FDD", str(e))
            return

        self.pause_fdd_video()
        self.fdd_video_calculating = True
        self.fdd_video_frames = []
        self.fdd_video_rows = []
        self.fdd_video_record = None
        self.fdd_video_index = 0

        for item in self.fdd_video_tree.get_children():
            self.fdd_video_tree.delete(item)

        self.progress.start(10)
        self.status_var.set("Computing time-varying FDD...")
        self.fdd_video_status.set(
            "Time-varying FDD: preparing signals..."
        )

        def update_status(msg):
            self.fdd_video_status.set(msg)
            self.status_var.set(msg)

        def worker():
            try:
                archivos = [x["path"] for x in group["items"]]
                self.after(
                    0,
                    lambda: update_status(
                        "Time-varying FDD: reading accelerometers..."
                    )
                )

                lista = [
                    eng.leer_txt_acelerometro(p)
                    for p in archivos
                ]

                t, matriz, fs, _inicio, _fin = (
                    eng.sincronizar_sensores(
                        lista,
                        max_seconds=cfg.max_seconds
                    )
                )

                matriz = eng.aplicar_sensibilidad(
                    matriz,
                    cfg.sensibilidades()
                )
                y_local = eng.preparar_matriz_oma(
                    matriz, fs, cfg
                )
                y = eng.corregir_orientacion_sensores(
                    y_local,
                    cfg.corregir_orientacion_real,
                    swap_sensors=cfg.sensores_swap()
                )

                nwin = max(8, int(round(window_s * fs)))
                nstep = max(1, int(round(step_s * fs)))

                if len(y) < nwin:
                    duration = len(y) / max(fs, 1e-12)
                    raise RuntimeError(
                        f"The available record is approximately "
                        f"{duration:.1f} s long and the requested window is "
                        f"{window_s:.1f} s. Reduce the window length."
                    )

                starts = list(
                    range(0, len(y) - nwin + 1, nstep)
                )
                if not starts:
                    starts = [0]

                frames = []
                rows = []

                for k, i0 in enumerate(starts, start=1):
                    i1 = i0 + nwin
                    seg = components.select(y[i0:i1, :], cfg)

                    curvas, picos = eng.obtener_fdd_svd(
                        seg, fs, cfg
                    )

                    t0 = i0 / fs
                    t1 = (i1 - 1) / fs

                    # Store a compact self-contained frame snapshot.
                    frames.append({
                        "window": k,
                        "t0": float(t0),
                        "t1": float(t1),
                        "curves": curvas.copy(),
                        "peaks": picos.copy(),
                    })

                    if picos is not None and len(picos):
                        # Sort table by highest singular PSD first.
                        top = picos.sort_values(
                            "PSD_singular",
                            ascending=False
                        ).head(12)
                        for _, r in top.iterrows():
                            ff = float(
                                r["Frecuencia_FDD_Hz"]
                            )
                            rows.append({
                                "Ventana": k,
                                "Inicio_s": float(t0),
                                "Fin_s": float(t1),
                                "SV": str(
                                    r.get(
                                        "Valor_singular", ""
                                    )
                                ),
                                "Frecuencia_Hz": ff,
                                "Periodo_s": (
                                    float(
                                        r.get(
                                            "Periodo_s",
                                            1.0 / ff
                                            if ff > 0
                                            else np.nan
                                        )
                                    )
                                    if ff > 0 else np.nan
                                ),
                                "PSD": float(
                                    r.get(
                                        "PSD_singular",
                                        np.nan
                                    )
                                ),
                            })

                    pct = 100.0 * k / max(
                        1, len(starts)
                    )
                    self.after(
                        0,
                        lambda kk=k, nn=len(starts), pp=pct:
                            update_status(
                                f"Time-varying FDD: window "
                                f"{kk}/{nn} · {pp:.0f}%"
                            )
                    )

                self.after(
                    0,
                    lambda f=frames, r=rows, rr=rec:
                        self._apply_fdd_video_results(
                            rr, f, r
                        )
                )

            except Exception as e:
                self.after(
                    0,
                    lambda err=str(e):
                        self._fdd_video_failed(err)
                )
            finally:
                self.after(0, self.progress.stop)

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    def _apply_fdd_video_results(
        self, record, frames, rows
    ):
        self.fdd_video_calculating = False
        self.fdd_video_frames = frames
        self.fdd_video_rows = rows
        self.fdd_video_record = int(record)
        self.fdd_video_index = 0

        for item in self.fdd_video_tree.get_children():
            self.fdd_video_tree.delete(item)

        for idx, row in enumerate(rows):
            iid = f"fddv_{idx}"
            self.fdd_video_tree.insert(
                "", "end", iid=iid,
                values=(
                    int(row["Ventana"]),
                    f"{row['Inicio_s']:.1f}",
                    f"{row['Fin_s']:.1f}",
                    row["SV"],
                    f"{row['Frecuencia_Hz']:.4f}",
                    f"{row['Periodo_s']:.4f}"
                    if np.isfinite(
                        row["Periodo_s"]
                    ) else "—",
                    f"{row['PSD']:.6g}"
                    if np.isfinite(row["PSD"])
                    else "—",
                )
            )

        self.status_var.set(
            f"Time-varying FDD ready: "
            f"{len(frames)} windows"
        )
        self.fdd_video_status.set(
            f"Time-varying FDD ready · Record {record} · "
            f"{len(frames)} windows · "
            f"{len(rows)} tabulated peaks"
        )

        if frames:
            self.show_fdd_video_frame(0)

    def _fdd_video_failed(self, error_text):
        self.fdd_video_calculating = False
        self.status_var.set("Time-varying FDD error")
        self.fdd_video_status.set(
            "Time-varying FDD: error during computation."
        )
        messagebox.showerror(
            "Time-varying FDD", error_text
        )

    def show_fdd_video_frame(self, index=None):
        if not self.fdd_video_frames:
            self.fdd_video_status.set(
                "Time-varying FDD: first click "
                "'Compute time-varying FDD'."
            )
            return

        if (
            self.fdd_video_record is not None
            and self.current_record()
            != self.fdd_video_record
        ):
            self.fdd_video_status.set(
                "The computed windows belong to "
                f"Record {self.fdd_video_record}. "
                "Recompute them for the current record."
            )
            return

        if index is not None:
            self.fdd_video_index = int(index)

        self.fdd_video_index = max(
            0,
            min(
                self.fdd_video_index,
                len(self.fdd_video_frames) - 1
            )
        )

        frame = self.fdd_video_frames[
            self.fdd_video_index
        ]
        curves = frame["curves"]
        peaks = frame["peaks"]

        ax = self.fdd_video_plot.reset()

        if (
            curves is not None
            and len(curves)
            and "Frecuencia_Hz" in curves.columns
        ):
            f = pd.to_numeric(
                curves["Frecuencia_Hz"],
                errors="coerce"
            )
            sv_cols = [
                c for c in curves.columns
                if str(c).upper().startswith("SV")
            ]
            for c in sv_cols:
                y = pd.to_numeric(
                    curves[c],
                    errors="coerce"
                )
                ax.semilogy(
                    f, y, lw=1.15,
                    label=str(c)
                )

        peak_freqs = []
        if peaks is not None and len(peaks):
            top = peaks.sort_values(
                "PSD_singular",
                ascending=False
            ).head(8)

            for _, r in top.iterrows():
                ff = float(
                    r["Frecuencia_FDD_Hz"]
                )
                peak_freqs.append(ff)
                ax.axvline(
                    ff,
                    ls="--",
                    lw=1.0,
                    alpha=0.85
                )

            # Place peak labels at the top after setting axis curves.
            ymax = ax.get_ylim()[1]
            if np.isfinite(ymax) and ymax > 0:
                for ff in peak_freqs:
                    ax.text(
                        ff,
                        ymax,
                        f"{ff:.2f} Hz",
                        rotation=90,
                        va="top",
                        ha="right",
                        fontsize=8,
                        color=WARNING
                    )

        cfg = self.build_config()
        ax.set_xlim(cfg.fmin, cfg.fmax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Singular value / PSD")
        ax.set_title(
            f"Time-varying FDD · Record "
            f"{self.fdd_video_record} · "
            f"Window "
            f"{self.fdd_video_index + 1}/"
            f"{len(self.fdd_video_frames)} · "
            f"{frame['t0']:.1f}–"
            f"{frame['t1']:.1f} s"
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        self.fdd_video_plot.draw()

        # Highlight table rows belonging to the currently playing window.
        current_window = int(frame["window"])
        current_selection = self.fdd_video_tree.selection()
        if current_selection:
            self.fdd_video_tree.selection_remove(
                *current_selection
            )
        selected = []
        for item in self.fdd_video_tree.get_children():
            values = self.fdd_video_tree.item(
                item, "values"
            )
            try:
                if int(values[0]) == current_window:
                    selected.append(item)
            except Exception:
                pass

        if selected:
            self.fdd_video_tree.selection_set(
                selected
            )
            self.fdd_video_tree.see(selected[0])

        freq_text = (
            " | ".join(
                f"{f:.3f} Hz"
                for f in peak_freqs[:6]
            )
            if peak_freqs else
            "no peaks"
        )
        state = (
            "REPRODUCIENDO"
            if self.fdd_video_playing
            else "PAUSADO"
        )
        self.fdd_video_status.set(
            f"{state} · Window "
            f"{self.fdd_video_index + 1}/"
            f"{len(self.fdd_video_frames)} · "
            f"{frame['t0']:.1f}–"
            f"{frame['t1']:.1f} s · "
            f"Picos: {freq_text}"
        )

    def play_fdd_video(self):
        if not self.fdd_video_frames:
            messagebox.showinfo(
                "Time-varying FDD",
                "Compute the time-varying FDD first."
            )
            return

        if self.fdd_video_playing:
            return

        self.fdd_video_playing = True
        self.show_fdd_video_frame(
            self.fdd_video_index
        )

        try:
            fps = float(
                self.fdd_video_fps.get().replace(
                    ",", "."
                )
            )
        except Exception:
            fps = 2.0
        fps = min(20.0, max(0.2, fps))
        delay_ms = int(round(1000.0 / fps))

        self.fdd_video_job = self.after(
            delay_ms,
            self._advance_fdd_video
        )

    def _advance_fdd_video(self):
        if (
            not self.fdd_video_playing
            or not self.fdd_video_frames
        ):
            return

        try:
            fps = float(
                self.fdd_video_fps.get().replace(
                    ",", "."
                )
            )
        except Exception:
            fps = 2.0
        fps = min(20.0, max(0.2, fps))
        delay_ms = int(round(1000.0 / fps))

        next_index = self.fdd_video_index + 1
        if next_index >= len(
            self.fdd_video_frames
        ):
            next_index = 0

        self.fdd_video_index = next_index
        self.show_fdd_video_frame(
            self.fdd_video_index
        )
        self.fdd_video_job = self.after(
            delay_ms,
            self._advance_fdd_video
        )

    def pause_fdd_video(self):
        self.fdd_video_playing = False
        if self.fdd_video_job is not None:
            try:
                self.after_cancel(
                    self.fdd_video_job
                )
            except Exception:
                pass
            self.fdd_video_job = None

        if self.fdd_video_frames:
            self.show_fdd_video_frame(
                self.fdd_video_index
            )

    def export_fdd_video_gif(self):
        if not self.fdd_video_frames:
            messagebox.showinfo(
                "Time-varying FDD",
                "Compute the time-varying FDD first."
            )
            return

        out = filedialog.asksaveasfilename(
            defaultextension=".gif",
            filetypes=[
                ("GIF animado", "*.gif")
            ]
        )
        if not out:
            return

        try:
            fps = float(
                self.fdd_video_fps.get().replace(
                    ",", "."
                )
            )
        except Exception:
            fps = 2.0
        fps = min(20.0, max(0.2, fps))

        cfg = self.build_config()
        frames = list(
            self.fdd_video_frames
        )
        rec = self.fdd_video_record

        self.progress.start(10)
        self.status_var.set(
            "Exporting time-varying FDD GIF..."
        )

        def worker():
            try:
                fig = Figure(
                    figsize=(9, 5.5),
                    dpi=110
                )
                ax = fig.add_subplot(111)

                def render(frame_idx):
                    ax.clear()
                    frame = frames[frame_idx]
                    curves = frame["curves"]
                    peaks = frame["peaks"]

                    if (
                        curves is not None
                        and len(curves)
                    ):
                        f = pd.to_numeric(
                            curves[
                                "Frecuencia_Hz"
                            ],
                            errors="coerce"
                        )
                        for c in [
                            x for x
                            in curves.columns
                            if str(x).upper()
                            .startswith("SV")
                        ]:
                            y = pd.to_numeric(
                                curves[c],
                                errors="coerce"
                            )
                            ax.semilogy(
                                f, y,
                                lw=1.1,
                                label=str(c)
                            )

                    if (
                        peaks is not None
                        and len(peaks)
                    ):
                        top = peaks.sort_values(
                            "PSD_singular",
                            ascending=False
                        ).head(8)
                        for _, r in top.iterrows():
                            ff = float(
                                r[
                                    "Frecuencia_FDD_Hz"
                                ]
                            )
                            ax.axvline(
                                ff,
                                ls="--",
                                lw=1.0
                            )

                    ax.set_xlim(
                        cfg.fmin,
                        cfg.fmax
                    )
                    ax.set_xlabel(
                        "Frequency (Hz)"
                    )
                    ax.set_ylabel(
                        "Singular value / PSD"
                    )
                    ax.set_title(
                        f"Time-varying FDD · "
                        f"Record {rec} · "
                        f"{frame['t0']:.1f}–"
                        f"{frame['t1']:.1f} s"
                    )
                    ax.grid(alpha=0.25)
                    ax.legend(fontsize=8)

                ani = FuncAnimation(
                    fig,
                    render,
                    frames=len(frames),
                    interval=1000.0 / fps
                )
                ani.save(
                    out,
                    writer=PillowWriter(
                        fps=fps
                    )
                )

                self.after(
                    0,
                    lambda: messagebox.showinfo(
                        "Time-varying FDD",
                        f"GIF saved:\n{out}"
                    )
                )
                self.after(
                    0,
                    lambda: self.status_var.set(
                        "Time-varying FDD GIF exported"
                    )
                )
            except Exception as e:
                self.after(
                    0,
                    lambda err=str(e):
                        messagebox.showerror(
                            "Time-varying FDD",
                            err
                        )
                )
            finally:
                self.after(
                    0,
                    self.progress.stop
                )

        threading.Thread(
            target=worker,
            daemon=True
        ).start()

    # SSI-COV TIME EVOLUTION

    def calculate_ssi_time_evolution(self):
        """Compute SSI-COV in sliding windows for the current record.

        The full signal is filtered/oriented once and then split into time
        windows.  Each window gets its own SSI-COV stabilization diagram,
        DBSCAN/HDBSCAN modal summary, and time-frequency rows.
        """
        if self.ssi_time_calculating:
            self.ssi_time_status.set(
                "SSI-COV time evolution: a computation is already in progress."
            )
            return

        if not self.groups:
            messagebox.showinfo(
                "SSI-COV time evolution",
                "Scan the data in the DATA tab first."
            )
            return

        try:
            rec = self.current_record()
            if rec < 1 or rec > len(self.groups):
                raise RuntimeError("The selected record is not valid.")
            cfg = self.build_config()
            group = self.groups[rec - 1]
            window_s = float(self.ssi_time_window.get().replace(",", "."))
            step_s = float(self.ssi_time_step.get().replace(",", "."))
            if window_s <= 0 or step_s <= 0:
                raise ValueError("Window and step must be greater than zero.")
            if step_s > window_s:
                # Allowed, but gaps would exist; make it explicit to the user.
                if not messagebox.askyesno(
                    "SSI-COV time evolution",
                    "Step is larger than the window, so some time intervals will not be analysed. Continue?"
                ):
                    return
        except Exception as e:
            messagebox.showerror("SSI-COV time evolution", str(e))
            return

        self.pause_ssi_time()
        self.ssi_time_calculating = True
        self.ssi_time_frames = []
        self.ssi_time_rows = []
        self.ssi_time_record = None
        self.ssi_time_index = 0
        for item in self.ssi_time_tree.get_children():
            self.ssi_time_tree.delete(item)

        self.progress.start(10)
        self.status_var.set("Computing time-varying SSI-COV...")
        self.ssi_time_status.set("SSI-COV time evolution: preparing signals...")

        def update_status(msg):
            self.ssi_time_status.set(msg)
            self.status_var.set(msg)

        def worker():
            try:
                files = [x["path"] for x in group["items"]]
                self.after(0, lambda: update_status(
                    "SSI-COV time evolution: reading accelerometers..."
                ))
                lista = [eng.leer_txt_acelerometro(fp) for fp in files]
                t, matriz, fs, _inicio, _fin = eng.sincronizar_sensores(
                    lista, max_seconds=cfg.max_seconds
                )
                matriz = eng.aplicar_sensibilidad(matriz, cfg.sensibilidades())
                y_local = eng.preparar_matriz_oma(matriz, fs, cfg)
                y = eng.corregir_orientacion_sensores(
                    y_local,
                    cfg.corregir_orientacion_real,
                    swap_sensors=cfg.sensores_swap(),
                )

                nwin = max(8, int(round(window_s * fs)))
                nstep = max(1, int(round(step_s * fs)))
                min_samples = max(2 * int(cfg.br) + 10, 20)
                if nwin < min_samples:
                    raise RuntimeError(
                        f"The selected window has only {nwin} samples, but the current "
                        f"SSI-COV BR={cfg.br} requires at least about {min_samples} samples. "
                        "Increase the window length or reduce BR."
                    )
                if len(y) < nwin:
                    duration = len(y) / max(fs, 1e-12)
                    raise RuntimeError(
                        f"The available record is approximately {duration:.1f} s long and "
                        f"the requested window is {window_s:.1f} s. Reduce the window length."
                    )

                starts = list(range(0, len(y) - nwin + 1, nstep))
                if not starts:
                    starts = [0]
                # Always include the last complete window so the end of the
                # record is represented even when step does not land on it.
                last_start = len(y) - nwin
                if starts[-1] != last_start:
                    starts.append(last_start)
                starts = sorted(set(starts))

                frames = []
                rows = []
                pole_rows = []

                for k, i0 in enumerate(starts, start=1):
                    i1 = i0 + nwin
                    seg = components.select(y[i0:i1, :], cfg)
                    poles, pole_vectors = eng.construir_estabilizacion(seg, fs, cfg)
                    stable, modes, mode_vectors = eng.agrupar_polos_estables(
                        poles, pole_vectors, cfg
                    )

                    t0 = i0 / fs
                    t1 = (i1 - 1) / fs
                    tc = 0.5 * (t0 + t1)
                    frames.append({
                        "window": k,
                        "t0": float(t0),
                        "t1": float(t1),
                        "tc": float(tc),
                        "poles": poles.copy() if poles is not None else pd.DataFrame(),
                        "modes": modes.copy() if modes is not None else pd.DataFrame(),
                    })

                    if poles is not None and len(poles):
                        pexp = poles.copy()
                        pexp.insert(0, "Window", k)
                        pexp.insert(1, "Start_s", float(t0))
                        pexp.insert(2, "End_s", float(t1))
                        pexp.insert(3, "Center_s", float(tc))
                        pole_rows.append(pexp)

                    if modes is not None and len(modes):
                        mm = modes.sort_values("Frecuencia_Hz").reset_index(drop=True)
                        for local_mode, (_, r) in enumerate(mm.iterrows(), start=1):
                            ff = float(r.get("Frecuencia_Hz", np.nan))
                            if not np.isfinite(ff) or ff <= 0:
                                continue
                            rows.append({
                                "Window": k,
                                "Start_s": float(t0),
                                "End_s": float(t1),
                                "Center_s": float(tc),
                                "Mode": local_mode,
                                "Frequency_Hz": ff,
                                "Period_s": float(r.get("Periodo_s", 1.0 / ff)),
                                "Damping_%": float(r.get("Amortiguamiento_%", np.nan)),
                                "Median_MAC": float(r.get("MAC_mediana", np.nan)),
                                "Poles": int(r.get("Polos", 0)) if pd.notna(r.get("Polos", 0)) else 0,
                                "Cluster": int(r.get("Cluster", -1)) if pd.notna(r.get("Cluster", -1)) else -1,
                            })

                    pct = 100.0 * k / max(1, len(starts))
                    self.after(0, lambda kk=k, nn=len(starts), pp=pct: update_status(
                        f"SSI-COV time evolution: window {kk}/{nn} · {pp:.0f}%"
                    ))

                all_poles = pd.concat(pole_rows, ignore_index=True) if pole_rows else pd.DataFrame()
                rows_df = pd.DataFrame(rows)

                # Automatic traceable export to the record folder.
                auto_xlsx = ""
                auto_csv = ""
                try:
                    out_root = str(cfg.out_dir or "").strip()
                    if out_root:
                        record_dir = Path(out_root) / f"REGISTRO_{rec:03d}"
                        record_dir.mkdir(parents=True, exist_ok=True)
                        auto_xlsx = str(record_dir / "SSI_COV_TIME_EVOLUTION.xlsx")
                        auto_csv = str(record_dir / "SSI_COV_TIME_MODES.csv")
                        rows_df.to_csv(auto_csv, index=False, encoding="utf-8-sig")
                        with pd.ExcelWriter(auto_xlsx, engine="openpyxl") as writer:
                            pd.DataFrame([{
                                "Record": rec,
                                "Window_s": window_s,
                                "Step_s": step_s,
                                "fs_Hz": fs,
                                "FMIN_Hz": cfg.fmin,
                                "FMAX_Hz": cfg.fmax,
                                "BR": cfg.br,
                                "ORDMIN": cfg.ordmin,
                                "ORDMAX": cfg.ordmax,
                                "EPS_FREQ": cfg.eps_freq,
                                "EPS_DAMP": cfg.eps_damp,
                                "Stable_MAC": cfg.mac_estable,
                                "Damping_min": cfg.damping_min,
                                "Damping_max": cfg.damping_max,
                                "Cluster_method": cfg.cluster_method,
                            }]).to_excel(writer, sheet_name="00_Settings", index=False)
                            rows_df.to_excel(writer, sheet_name="01_Time_Modes", index=False)
                            if len(all_poles):
                                all_poles.to_excel(writer, sheet_name="02_All_Poles", index=False)
                        eng.formato_excel(auto_xlsx)
                except Exception:
                    # Viewing should still succeed if automatic export fails.
                    auto_xlsx = ""
                    auto_csv = ""

                self.after(0, lambda f=frames, r=rows, rr=rec, xp=auto_xlsx, cp=auto_csv:
                           self._apply_ssi_time_results(rr, f, r, xp, cp))

            except Exception as e:
                self.after(0, lambda err=str(e): self._ssi_time_failed(err))
            finally:
                self.after(0, self.progress.stop)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_ssi_time_results(self, record, frames, rows, auto_xlsx="", auto_csv=""):
        self.ssi_time_calculating = False
        self.ssi_time_frames = frames
        self.ssi_time_rows = rows
        self.ssi_time_record = int(record)
        self.ssi_time_index = 0

        for item in self.ssi_time_tree.get_children():
            self.ssi_time_tree.delete(item)
        for idx, row in enumerate(rows):
            self.ssi_time_tree.insert(
                "", "end", iid=f"ssit_{idx}",
                values=(
                    int(row["Window"]),
                    f"{row['Start_s']:.1f}",
                    f"{row['End_s']:.1f}",
                    int(row["Mode"]),
                    f"{row['Frequency_Hz']:.4f}",
                    f"{row['Period_s']:.4f}" if np.isfinite(row["Period_s"]) else "—",
                    f"{row['Damping_%']:.3f}" if np.isfinite(row["Damping_%"]) else "—",
                    f"{row['Median_MAC']:.3f}" if np.isfinite(row["Median_MAC"]) else "—",
                    int(row["Poles"]),
                    int(row["Cluster"]),
                )
            )

        self._draw_ssi_time_map()
        if frames:
            self.show_ssi_time_frame(0)
        else:
            ax = self.ssi_time_stab_plot.reset()
            ax.text(0.5, 0.5, "No SSI-COV windows were generated.", ha="center", va="center", transform=ax.transAxes)
            self.ssi_time_stab_plot.draw()

        export_msg = ""
        if auto_xlsx:
            export_msg = f" · saved to {Path(auto_xlsx).name}"
        self.status_var.set(f"SSI-COV time evolution ready: {len(frames)} windows")
        self.ssi_time_status.set(
            f"SSI-COV time evolution ready · Record {record} · "
            f"{len(frames)} windows · {len(rows)} identified mode rows{export_msg}"
        )

    def _ssi_time_failed(self, error_text):
        self.ssi_time_calculating = False
        self.status_var.set("SSI-COV time evolution error")
        self.ssi_time_status.set("SSI-COV time evolution: error during computation.")
        messagebox.showerror("SSI-COV time evolution", error_text)

    def _draw_ssi_time_map(self):
        ax = self.ssi_time_map_plot.reset()
        if not self.ssi_time_rows:
            ax.text(
                0.5, 0.5,
                "No sliding-window SSI-COV modes are available.",
                ha="center", va="center", transform=ax.transAxes
            )
            self.ssi_time_map_plot.draw()
            return

        df = pd.DataFrame(self.ssi_time_rows)
        x = pd.to_numeric(df["Center_s"], errors="coerce")
        y = pd.to_numeric(df["Frequency_Hz"], errors="coerce")
        poles = pd.to_numeric(df.get("Poles", 1), errors="coerce").fillna(1.0)
        sizes = np.clip(14.0 + 3.0 * poles.to_numpy(float), 18.0, 90.0)
        valid = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[valid], y[valid], s=sizes[valid], alpha=0.75, label="Identified SSI-COV modes")

        cfg = self.build_config()
        ax.set_ylim(cfg.fmin, cfg.fmax)
        ax.set_xlabel("Time (s) · window center")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(
            f"SSI-COV Time Evolution · Record {self.ssi_time_record} · "
            f"{len(self.ssi_time_frames)} windows"
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")
        self.ssi_time_map_plot.draw()

    def show_ssi_time_frame(self, index=None):
        if not self.ssi_time_frames:
            self.ssi_time_status.set(
                "SSI-COV time evolution: first click 'Compute time-varying SSI-COV'."
            )
            return
        if self.ssi_time_record is not None and self.current_record() != self.ssi_time_record:
            self.ssi_time_status.set(
                f"The computed windows belong to Record {self.ssi_time_record}. "
                "Recompute them for the current record."
            )
            return

        if index is not None:
            self.ssi_time_index = int(index)
        self.ssi_time_index = max(0, min(self.ssi_time_index, len(self.ssi_time_frames) - 1))
        frame = self.ssi_time_frames[self.ssi_time_index]
        poles = frame.get("poles", pd.DataFrame())
        modes = frame.get("modes", pd.DataFrame())

        # Global map with the current window highlighted.
        self._draw_ssi_time_map()
        axm = self.ssi_time_map_plot.ax
        try:
            axm.axvspan(frame["t0"], frame["t1"], alpha=0.12)
            self.ssi_time_map_plot.draw()
        except Exception:
            pass

        ax = self.ssi_time_stab_plot.reset()
        cfg = self.build_config()
        if poles is None or len(poles) == 0:
            ax.text(0.5, 0.5, "No SSI-COV poles in this window.", ha="center", va="center", transform=ax.transAxes)
        else:
            p = poles.copy()
            p["Frecuencia_Hz"] = pd.to_numeric(p["Frecuencia_Hz"], errors="coerce")
            p["Orden"] = pd.to_numeric(p["Orden"], errors="coerce")
            if "Estable" in p.columns:
                stable_mask = p["Estable"].astype(str).str.lower().isin(["true", "1"])
                stable = p[stable_mask]
                unstable = p[~stable_mask]
            else:
                stable = pd.DataFrame()
                unstable = p
            if len(unstable):
                ax.scatter(unstable["Frecuencia_Hz"], unstable["Orden"], s=7, alpha=0.20, label="Unstable")
            if len(stable):
                ax.scatter(stable["Frecuencia_Hz"], stable["Orden"], s=17, alpha=0.90, label="Stable")

            if modes is not None and len(modes):
                for _, r in modes.sort_values("Frecuencia_Hz").iterrows():
                    ff = float(r["Frecuencia_Hz"])
                    ax.axvline(ff, ls="--", lw=1.0, alpha=0.75)
                    ax.text(
                        ff, 0.98, f"{ff:.3f} Hz",
                        transform=ax.get_xaxis_transform(), rotation=90,
                        va="top", ha="center", fontsize=7, clip_on=True
                    )

        ax.set_xlim(cfg.fmin, cfg.fmax)
        ax.set_ylim(0, cfg.ordmax + 2)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Order")
        ax.set_title(
            f"SSI-COV · Record {self.ssi_time_record} · Window "
            f"{self.ssi_time_index + 1}/{len(self.ssi_time_frames)} · "
            f"{frame['t0']:.1f}–{frame['t1']:.1f} s"
        )
        ax.grid(alpha=0.25)
        try:
            ax.legend(fontsize=8, loc="best")
        except Exception:
            pass
        self.ssi_time_stab_plot.draw()

        current_window = int(frame["window"])
        sel = self.ssi_time_tree.selection()
        if sel:
            self.ssi_time_tree.selection_remove(*sel)
        selected = []
        for item in self.ssi_time_tree.get_children():
            values = self.ssi_time_tree.item(item, "values")
            try:
                if int(values[0]) == current_window:
                    selected.append(item)
            except Exception:
                pass
        if selected:
            self.ssi_time_tree.selection_set(selected)
            self.ssi_time_tree.see(selected[0])

        freq_text = "no summarized modes"
        if modes is not None and len(modes):
            vals = sorted(pd.to_numeric(modes["Frecuencia_Hz"], errors="coerce").dropna().tolist())
            freq_text = " | ".join(f"{v:.3f} Hz" for v in vals[:10])
        state = "PLAYING" if self.ssi_time_playing else "PAUSED"
        self.ssi_time_status.set(
            f"{state} · Window {self.ssi_time_index + 1}/{len(self.ssi_time_frames)} · "
            f"{frame['t0']:.1f}–{frame['t1']:.1f} s · Modes: {freq_text}"
        )

    def play_ssi_time(self):
        if not self.ssi_time_frames:
            messagebox.showinfo(
                "SSI-COV time evolution",
                "Compute the time-varying SSI-COV first."
            )
            return
        if self.ssi_time_playing:
            return
        self.ssi_time_playing = True
        self.show_ssi_time_frame(self.ssi_time_index)
        try:
            fps = float(self.ssi_time_fps.get().replace(",", "."))
        except Exception:
            fps = 2.0
        fps = min(20.0, max(0.2, fps))
        self.ssi_time_job = self.after(int(round(1000.0 / fps)), self._advance_ssi_time)

    def _advance_ssi_time(self):
        if not self.ssi_time_playing or not self.ssi_time_frames:
            return
        try:
            fps = float(self.ssi_time_fps.get().replace(",", "."))
        except Exception:
            fps = 2.0
        fps = min(20.0, max(0.2, fps))
        self.ssi_time_index = (self.ssi_time_index + 1) % len(self.ssi_time_frames)
        self.show_ssi_time_frame(self.ssi_time_index)
        self.ssi_time_job = self.after(int(round(1000.0 / fps)), self._advance_ssi_time)

    def pause_ssi_time(self):
        self.ssi_time_playing = False
        if self.ssi_time_job is not None:
            try:
                self.after_cancel(self.ssi_time_job)
            except Exception:
                pass
            self.ssi_time_job = None
        if self.ssi_time_frames:
            self.show_ssi_time_frame(self.ssi_time_index)

    def export_ssi_time_results(self):
        if not self.ssi_time_rows:
            messagebox.showinfo(
                "SSI-COV time evolution",
                "Compute the time-varying SSI-COV first."
            )
            return
        out = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel workbook", "*.xlsx"), ("CSV", "*.csv")],
            initialfile=f"SSI_COV_TIME_EVOLUTION_RECORD_{int(self.ssi_time_record or 0):03d}.xlsx"
        )
        if not out:
            return
        try:
            rows_df = pd.DataFrame(self.ssi_time_rows)
            if out.lower().endswith(".csv"):
                rows_df.to_csv(out, index=False, encoding="utf-8-sig")
            else:
                pole_frames = []
                for frame in self.ssi_time_frames:
                    pp = frame.get("poles")
                    if pp is not None and len(pp):
                        px = pp.copy()
                        px.insert(0, "Window", frame["window"])
                        px.insert(1, "Start_s", frame["t0"])
                        px.insert(2, "End_s", frame["t1"])
                        px.insert(3, "Center_s", frame["tc"])
                        pole_frames.append(px)
                all_poles = pd.concat(pole_frames, ignore_index=True) if pole_frames else pd.DataFrame()
                with pd.ExcelWriter(out, engine="openpyxl") as writer:
                    rows_df.to_excel(writer, sheet_name="01_Time_Modes", index=False)
                    if len(all_poles):
                        all_poles.to_excel(writer, sheet_name="02_All_Poles", index=False)
            if str(out).lower().endswith(".xlsx"):
                eng.formato_excel(out)
            messagebox.showinfo("SSI-COV time evolution", f"Table saved:\n{out}")
        except Exception as e:
            messagebox.showerror("SSI-COV time evolution", str(e))

    def plot_fdd(self):
        result = self.load_result_from_excel()
        ax = self.fdd_plot.reset()

        for item in self.fdd_tree.get_children():
            self.fdd_tree.delete(item)
        for item in self.fdd_compare_tree.get_children():
            self.fdd_compare_tree.delete(item)

        if not result:
            ax.text(
                0.5, 0.5, "No results are available for this record.",
                ha="center", va="center", transform=ax.transAxes
            )
            self.fdd_plot.draw()
            return

        peaks = result.get("fdd")
        curves = result.get("fdd_curvas")
        modos = result.get("modos")

        # Curvas SVD
        if curves is not None and len(curves) and "Frecuencia_Hz" in curves.columns:
            f = pd.to_numeric(curves["Frecuencia_Hz"], errors="coerce")
            sv_cols = [
                c for c in curves.columns
                if str(c).upper().startswith("SV")
            ]
            for c in sv_cols:
                y = pd.to_numeric(curves[c], errors="coerce")
                ax.semilogy(f, y, lw=1.1, label=str(c))
        else:
            ax.text(
                0.5, 0.5,
                "FDD-SVD curve data are not available. Reprocess this record or reload its Excel workbook.",
                ha="center", va="center", transform=ax.transAxes
            )

        # FDD peaks
        fdd_freqs = []
        if peaks is not None and len(peaks):
            for _, r in peaks.iterrows():
                try:
                    ff = float(r["Frecuencia_FDD_Hz"])
                except Exception:
                    continue
                fdd_freqs.append(ff)
                self.fdd_tree.insert("", "end", values=(
                    str(r.get("Valor_singular", "")),
                    f"{ff:.4f}",
                    f"{float(r.get('Periodo_s', np.nan)):.4f}"
                    if pd.notna(r.get("Periodo_s", np.nan)) else "—",
                    f"{float(r.get('PSD_singular', np.nan)):.6g}"
                    if pd.notna(r.get("PSD_singular", np.nan)) else "—",
                ))

        cfg = self.build_config()
        ax.set_xlim(cfg.fmin, cfg.fmax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Singular value / PSD")
        ax.set_title(
            f"FDD · Registro {self.current_record()}"
        )
        ax.grid(alpha=0.25)
        if curves is not None and len(curves):
            ax.legend(fontsize=8)
        if self._v("fdd_label_peaks", True).get():
            try:
                count = int(self._v("fdd_peak_label_count", "12").get())
            except ValueError:
                count = 12
            fdd_labels.label_peaks(ax, curves, peaks, max_labels=max(0, count))
        self.fdd_plot.draw()
        fdd_labels.layout_labels(self.fdd_plot.fig)
        self.fdd_plot.canvas.draw_idle()

        # FDD vs SSI-COV comparison
        comp = result.get("fdd_vs_ssi")
        if comp is None or len(comp) == 0:
            rows = []
            if peaks is not None and len(peaks):
                for _, r in peaks.iterrows():
                    try:
                        f_fdd = float(r["Frecuencia_FDD_Hz"])
                    except Exception:
                        continue
                    if modos is not None and len(modos):
                        fm = pd.to_numeric(
                            modos["Frecuencia_Hz"], errors="coerce"
                        )
                        valid = fm.dropna()
                        if len(valid):
                            idx = (valid - f_fdd).abs().idxmin()
                            f_ssi = float(modos.loc[idx, "Frecuencia_Hz"])
                            mode = int(modos.loc[idx, "Modo"])
                            dif = abs(f_ssi - f_fdd) / max(f_fdd, 1e-12) * 100
                        else:
                            f_ssi, mode, dif = np.nan, np.nan, np.nan
                    else:
                        f_ssi, mode, dif = np.nan, np.nan, np.nan
                    rows.append({
                        "Frecuencia_FDD_Hz": f_fdd,
                        "Valor_singular": r.get("Valor_singular", ""),
                        "Modo_SSI": mode,
                        "Frecuencia_SSI_Hz": f_ssi,
                        "Diferencia_%": dif,
                    })
            comp = pd.DataFrame(rows)

        axc = self.fdd_compare_plot.reset()
        if comp is not None and len(comp):
            xf = pd.to_numeric(
                comp["Frecuencia_FDD_Hz"], errors="coerce"
            )
            xs = pd.to_numeric(
                comp["Frecuencia_SSI_Hz"], errors="coerce"
            )

            valid = xf.notna() & xs.notna()
            if valid.any():
                axc.scatter(
                    xf[valid], xs[valid], s=42,
                    label="FDD vs SSI-COV"
                )
                low = min(float(xf[valid].min()), float(xs[valid].min()))
                high = max(float(xf[valid].max()), float(xs[valid].max()))
                axc.plot(
                    [low, high], [low, high],
                    ls="--", lw=1.0, label="Coincidencia 1:1"
                )

            axc.set_xlabel("FDD Frequency (Hz)")
            axc.set_ylabel("SSI-COV Frequency (Hz)")
            axc.set_title(
                f"FDD vs SSI-COV comparison · Record {self.current_record()}"
            )
            axc.grid(alpha=0.25)
            axc.legend(fontsize=8)
            self.fdd_compare_plot.draw()

            for _, r in comp.iterrows():
                try:
                    dif = float(r.get("Diferencia_%", np.nan))
                except Exception:
                    dif = np.nan
                coincidence = (
                    "≤ 1 %" if np.isfinite(dif) and dif <= 1.0
                    else "≤ 5 %" if np.isfinite(dif) and dif <= 5.0
                    else "> 5 %" if np.isfinite(dif)
                    else "—"
                )
                self.fdd_compare_tree.insert("", "end", values=(
                    f"{float(r['Frecuencia_FDD_Hz']):.4f}"
                    if pd.notna(r.get("Frecuencia_FDD_Hz")) else "—",
                    str(r.get("Valor_singular", "")),
                    int(r["Modo_SSI"])
                    if pd.notna(r.get("Modo_SSI")) else "—",
                    f"{float(r['Frecuencia_SSI_Hz']):.4f}"
                    if pd.notna(r.get("Frecuencia_SSI_Hz")) else "—",
                    f"{dif:.3f}" if np.isfinite(dif) else "—",
                    coincidence,
                ))
        else:
            axc.text(
                0.5, 0.5,
                "No FDD vs SSI-COV comparison is available.",
                ha="center", va="center", transform=axc.transAxes
            )
            self.fdd_compare_plot.draw()

        if hasattr(self, "fdd_note"):
            if fdd_freqs:
                txt = " | ".join(f"{x:.3f} Hz" for x in fdd_freqs[:15])
                self.fdd_note.set(
                    f"Detected FDD modal frequencies: {txt}"
                )
            else:
                self.fdd_note.set(
                    "FDD: no peaks were detected with the current settings."
                )

    def plot_ssi(self):
        from plot_export import draw_stabilization
        result = self.load_result_from_excel()
        tree = getattr(self, 'ssi_modes_tree', None)
        if tree is not None:
            for item in tree.get_children():
                tree.delete(item)
        if not result or result.get('polos') is None or len(result['polos']) == 0:
            self.ssi_plot._renderer = None
            ax = self.ssi_plot.reset()
            ax.text(0.5, 0.5, 'No SSI-COV poles are available for this record.',
                    ha='center', va='center', transform=ax.transAxes)
            self.ssi_plot.draw()
            if hasattr(self, 'ssi_line_value'):
                self.ssi_line_value.set('SSI-COV frequencies: no saved results for this record.')
        else:
            modes = result.get('modos')
            if tree is not None and modes is not None:
                for _, r in modes.iterrows():
                    try:
                        frequency = float(r['Frecuencia_Hz'])
                    except (TypeError, ValueError, KeyError):
                        continue
                    tree.insert('', 'end', values=(
                        int(r.get('Modo', 0)), f'{frequency:.4f}',
                        f"{float(r.get('Periodo_s',np.nan)):.4f}" if pd.notna(r.get('Periodo_s', np.nan)) else '—',
                        f"{float(r.get('Amortiguamiento_%',np.nan)):.3f}" if pd.notna(r.get('Amortiguamiento_%', np.nan)) else '—',
                        f"{float(r.get('MAC_mediana',np.nan)):.3f}" if pd.notna(r.get('MAC_mediana', np.nan)) else '—',
                        int(r.get('Polos', 0)) if pd.notna(r.get('Polos', np.nan)) else '—',
                        int(r.get('Cluster', 0)) if pd.notna(r.get('Cluster', np.nan)) else '—'))
            if hasattr(self, 'ssi_line_value'):
                count = 0 if modes is None else len(modes)
                self.ssi_line_value.set(f'{count} SSI-COV frequencies · Hover over points or frequency guides for exact values.')
            cfg = self.build_config()
            record = self.current_record()
            order = int(self.order_var.get())
            # The same renderer redraws labels for the enlarged window.
            self.ssi_plot.render(lambda panel: draw_stabilization(panel,
                result['polos'], modes, result.get('fdd'), record, order, cfg.fmin, cfg.fmax,
                analysis_components=cfg.analysis_components))
        self.plot_ssi_3d(result)
        self.plot_ssi_data(result)
        self.plot_ssi_cov_vs_data(result)

    def plot_ssi_3d(self, result=None):
        ax = self.ssi3d_plot.reset(projection="3d")
        result = result or self.load_result_from_excel()
        if not result or result.get("stable") is None or len(result.get("stable")) == 0:
            ax.text2D(0.18, 0.50, "No clustered stable poles are available for the 3D view.", transform=ax.transAxes)
            self.ssi3d_plot.draw()
            return

        st = result["stable"].copy()
        st["Cluster"] = pd.to_numeric(st.get("Cluster", -1), errors="coerce").fillna(-1).astype(int)
        mac_col = self._mac_col_from_df(st)
        if mac_col is None:
            st["MAC_VIEW"] = 0.0
            mac_col = "MAC_VIEW"
        st[mac_col] = pd.to_numeric(st[mac_col], errors="coerce").fillna(0.0)
        st["Frecuencia_Hz"] = pd.to_numeric(st["Frecuencia_Hz"], errors="coerce")
        st["Amortiguamiento_%"] = pd.to_numeric(st["Amortiguamiento_%"], errors="coerce")
        st = st.dropna(subset=["Frecuencia_Hz", "Amortiguamiento_%"])
        if len(st) == 0:
            ax.text2D(0.18, 0.50, "No valid frequency/damping data are available.", transform=ax.transAxes)
            self.ssi3d_plot.draw()
            return

        cmap = matplotlib.colormaps["tab20"]
        clusters = sorted(st["Cluster"].unique())
        for i, cl in enumerate(clusters):
            g = st[st["Cluster"] == cl]
            color = DARK_MUTED if cl == -1 else cmap(i % 20)
            label = "Noise (-1)" if cl == -1 else f"Cluster {cl}"
            ax.scatter(g["Frecuencia_Hz"], g["Amortiguamiento_%"], g[mac_col], s=28 if cl != -1 else 16, color=color, alpha=0.88, label=label)
            if cl != -1 and len(g):
                cf = float(g["Frecuencia_Hz"].median())
                cd = float(g["Amortiguamiento_%"].median())
                cm = float(g[mac_col].median())
                ax.text(cf, cd, cm, f"{cf:.2f} Hz")

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Damping (%)")
        ax.set_zlabel("MAC")
        ax.set_title(f"3D Stabilization + {self.vars['cluster_method'].get().upper()} · Record {self.current_record()}")
        ax.grid(alpha=0.25)
        try:
            ax.legend(fontsize=8, loc="upper left")
        except Exception:
            pass
        self.ssi3d_plot.draw()

    def plot_ssi_data(self, result=None):
        ax = self.ssi_data_plot.reset()
        for x in self.ssi_data_modes_tree.get_children():
            self.ssi_data_modes_tree.delete(x)

        result = result or self.load_result_from_excel()
        if not result:
            ax.text(0.5, 0.5, "No SSI-DATA results are available.", ha="center", va="center", transform=ax.transAxes)
            self.ssi_data_plot.draw()
            return

        poles = result.get("ssi_data_polos")
        modes = result.get("ssi_data_modos")
        if poles is None or len(poles) == 0:
            ax.text(
                0.5, 0.5,
                "SSI-DATA is disabled or this record was processed with an older version.",
                ha="center", va="center", transform=ax.transAxes
            )
            self.ssi_data_plot.draw()
            return

        p = poles.copy()
        p["Frecuencia_Hz"] = pd.to_numeric(p["Frecuencia_Hz"], errors="coerce")
        p["Orden"] = pd.to_numeric(p["Orden"], errors="coerce")
        if "Estable" in p.columns:
            stable_mask = p["Estable"].astype(str).str.lower().isin(["true", "1"])
            stable = p[stable_mask]
            unstable = p[~stable_mask]
        else:
            stable = pd.DataFrame()
            unstable = p

        if len(unstable):
            ax.scatter(unstable["Frecuencia_Hz"], unstable["Orden"], s=8, alpha=0.30, label="Unstable")
        if len(stable):
            ax.scatter(stable["Frecuencia_Hz"], stable["Orden"], s=18, alpha=0.9, label="Stable")

        if modes is not None and len(modes):
            # Keep the stabilization diagram visually clean: modal frequencies
            # are represented by unobtrusive vertical reference lines only.
            # The exact frequency, period, damping, MAC, poles and cluster are
            # already reported in the SSI-DATA results table below the plot.
            for i, (_, r) in enumerate(modes.sort_values("Frecuencia_Hz").iterrows(), start=1):
                f = float(r["Frecuencia_Hz"])
                ax.axvline(
                    f,
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.45,
                    zorder=1,
                )
                self.ssi_data_modes_tree.insert("", "end", values=(
                    int(r.get("Modo", i)), f"{f:.4f}",
                    f"{float(r.get('Periodo_s', 1.0/f)):.4f}",
                    f"{float(r.get('Amortiguamiento_%', np.nan)):.3f}",
                    f"{float(r.get('MAC_mediana', np.nan)):.3f}",
                    int(r.get("Polos", 0)), int(r.get("Cluster", -1)),
                ))

        cfg = self.build_config()
        ax.set_xlim(cfg.fmin, cfg.fmax)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Order")
        ax.set_title(f"SSI-DATA · Record {self.current_record()}")
        ax.grid(alpha=0.25)
        if len(stable) or len(unstable):
            ax.legend(loc="best")
        self.ssi_data_plot.draw()

    def plot_ssi_cov_vs_data(self, result=None):
        ax = self.ssi_compare_plot.reset()
        for x in self.ssi_compare_tree.get_children():
            self.ssi_compare_tree.delete(x)

        result = result or self.load_result_from_excel()
        comp = result.get("ssi_cov_vs_data") if result else None
        if comp is None or len(comp) == 0:
            ax.text(
                0.5, 0.5,
                "No SSI-COV vs SSI-DATA comparison is available.",
                ha="center", va="center", transform=ax.transAxes
            )
            self.ssi_compare_plot.draw()
            return

        x = pd.to_numeric(comp["SSI_COV_Frequency_Hz"], errors="coerce")
        y = pd.to_numeric(comp["SSI_DATA_Frequency_Hz"], errors="coerce")
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.any():
            ax.scatter(x[valid], y[valid], s=36, label="Matched modes")
            lo = max(0.0, min(float(x[valid].min()), float(y[valid].min())) * 0.95)
            hi = max(float(x[valid].max()), float(y[valid].max())) * 1.05
            ax.plot([lo, hi], [lo, hi], linestyle="--", alpha=0.7, label="1:1")
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
        ax.set_xlabel("SSI-COV frequency (Hz)")
        ax.set_ylabel("SSI-DATA frequency (Hz)")
        ax.set_title(f"SSI-COV vs SSI-DATA · Record {self.current_record()}")
        ax.grid(alpha=0.25)
        if valid.any():
            ax.legend(loc="best")

        for _, r in comp.iterrows():
            self.ssi_compare_tree.insert("", "end", values=(
                int(r.get("SSI_COV_Mode", 0)), int(r.get("SSI_DATA_Mode", 0)),
                f"{float(r.get('SSI_COV_Frequency_Hz', np.nan)):.4f}",
                f"{float(r.get('SSI_DATA_Frequency_Hz', np.nan)):.4f}",
                f"{float(r.get('Frequency_Difference_%', np.nan)):.3f}",
                f"{float(r.get('SSI_COV_Damping_%', np.nan)):.3f}",
                f"{float(r.get('SSI_DATA_Damping_%', np.nan)):.3f}",
                f"{float(r.get('MAC_COV_DATA', np.nan)):.3f}",
            ))
        self.ssi_compare_plot.draw()

    def start_ssi_animation(self):
        self.animating = True
        self._animate_order(2)

    def _animate_order(self, order):
        if not self.animating:
            return
        cfg = self.build_config()
        if order > cfg.ordmax:
            order = cfg.ordmin
        self.order_var.set(order)
        self.plot_ssi()
        self.anim_job = self.after(250, lambda: self._animate_order(order+2))

    def stop_ssi_animation(self):
        self.animating = False
        if self.anim_job:
            try:
                self.after_cancel(self.anim_job)
            except Exception:
                pass
            self.anim_job = None
        self.current_project_file = ""

    def export_ssi_gif(self):
        result = self.load_result_from_excel()
        if not result or result.get("polos") is None or len(result["polos"]) == 0:
            messagebox.showinfo("SSI-COV", "No poles are available to export.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".gif", filetypes=[("GIF", "*.gif")])
        if not out:
            return
        df = result["polos"].copy()
        cfg = self.build_config()

        fig = Figure(figsize=(8, 5), dpi=100)
        ax = fig.add_subplot(111)

        orders = list(range(cfg.ordmin, cfg.ordmax+1, 2))
        def frame(ordmax):
            ax.clear()
            d = df[pd.to_numeric(df["Orden"], errors="coerce") <= ordmax]
            stable = d[d["Estable"].astype(str).str.lower().isin(["true", "1"])] if d["Estable"].dtype == object else d[d["Estable"] == True]
            non = d.drop(stable.index)
            if len(non):
                ax.scatter(non["Frecuencia_Hz"], non["Orden"], s=8, alpha=0.2)
            if len(stable):
                ax.scatter(stable["Frecuencia_Hz"], stable["Orden"], s=16)
            ax.set_xlim(cfg.fmin, cfg.fmax)
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Order")
            ax.set_title(f"SSI-COV · Order {ordmax}")
            ax.grid(alpha=0.25)

        ani = FuncAnimation(fig, frame, frames=orders, interval=180)
        ani.save(out, writer=PillowWriter(fps=5))
        messagebox.showinfo("Export", f"GIF saved:\n{out}")


    def plot_mode3d(self):
        result = self.load_result_from_excel()
        ax = self.mode_plot.reset(projection="3d")
        if not result or not result.get("formas"):
            ax.text2D(0.15, 0.5, "No mode shapes are available.", transform=ax.transAxes)
            self.mode_plot.draw()
            if hasattr(self, "mode_info"):
                self.mode_info.set("3D mode: no mode shapes are available for this record.")
            return

        k = max(1, int(self.mode_var.get())) - 1
        if k >= len(result["formas"]):
            k = len(result["formas"]) - 1
        phi = np.asarray(result["formas"][k], dtype=float)
        if len(phi) < 3:
            ax.text2D(0.1, 0.5, "The mode shape does not have enough channels.", transform=ax.transAxes)
            self.mode_plot.draw()
            return

        geo_path = self.vars["geometry_path"].get().strip()
        if geo_path and os.path.exists(geo_path):
            n_sensors = len(phi) // 3
            geo = pd.read_csv(geo_path).iloc[:n_sensors]
            xyz = geo[["X", "Y", "Z"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            if np.any(~np.isfinite(xyz)):
                xyz = np.column_stack([np.arange(n_sensors), np.zeros(n_sensors), np.zeros(n_sensors)])
        else:
            n_sensors = len(phi) // 3
            xyz = np.column_stack([np.arange(n_sensors), np.zeros(n_sensors), np.zeros(n_sensors)])

        cfg = self.build_config()
        try:
            disp = directions.global_displacements(phi, directions.mapping_from_config(cfg))
        except ValueError as exc:
            ax.text2D(0.05, 0.5, str(exc), transform=ax.transAxes, wrap=True)
            self.mode_plot.draw()
            if hasattr(self, "mode_info"):
                self.mode_info.set(str(exc))
            return
        scale = float(self.mode_scale.get())
        maxd = np.max(np.linalg.norm(disp, axis=1)) if len(disp) else 0.0
        span = max(np.ptp(xyz[:, 0]), np.ptp(xyz[:, 1]), np.ptp(xyz[:, 2]), 1.0)
        if maxd > 0:
            disp = disp / maxd * (0.18 * span * scale)
        defo = xyz + disp

        ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2], "o--", lw=1.2, label="Reference")
        ax.plot(defo[:, 0], defo[:, 1], defo[:, 2], "o-", lw=2.0, label="Deformed mode")
        for i in range(n_sensors):
            ax.plot([xyz[i, 0], defo[i, 0]], [xyz[i, 1], defo[i, 1]], [xyz[i, 2], defo[i, 2]], lw=1.0, alpha=0.7)
            ax.text(defo[i, 0], defo[i, 1], defo[i, 2], f"S{i+1}")

        freq = np.nan
        modos = result.get("modos")
        if modos is not None and len(modos) > k:
            try:
                freq = float(modos.iloc[k]["Frecuencia_Hz"])
            except Exception:
                freq = np.nan
        ax.set_title(f"Mode {k+1}" + (f" · {freq:.3f} Hz" if np.isfinite(freq) else "") + f" · {cfg.axis_direction_status}")
        ax.set_xlabel("X global · Longitudinal")
        ax.set_ylabel("Y global · Transversal")
        ax.set_zlabel("Z global · Vertical")
        self._set_equal_3d_axes(ax, np.vstack([xyz, defo]), pad=0.20)
        ax.legend()

        disp_mag = np.linalg.norm(disp, axis=1) if len(disp) else np.array([0.0])
        info = (
            f"Sensors: {n_sensors} | Mode: {k+1}"
            + (f" | Frequency: {freq:.3f} Hz" if np.isfinite(freq) else "")
            + f" | Max. relative amplitude: {np.nanmax(disp_mag):.4f}"
        )
        ax.text2D(0.02, 0.98, info, transform=ax.transAxes, va="top")
        self.mode_plot.draw()
        if hasattr(self, "mode_info"):
            self.mode_info.set(info)

    def plot_mac(self):
        result = self.load_result_from_excel()
        ax = self.mac_plot.reset()
        for x in getattr(self, "mac_tree", ttk.Treeview()).get_children():
            self.mac_tree.delete(x)

        if not result or not result.get("formas"):
            ax.text(0.5, 0.5, "No mode shapes are available to calculate MAC.", ha="center", va="center", transform=ax.transAxes)
            self.mac_plot.draw()
            if hasattr(self, "mac_note"):
                self.mac_note.set("Modal MAC: no mode shapes are available in the selected record.")
            return

        mac = self._compute_mac_matrix(result)
        if mac is None or mac.size == 0:
            ax.text(0.5, 0.5, "The MAC matrix could not be constructed.", ha="center", va="center", transform=ax.transAxes)
            self.mac_plot.draw()
            return

        modos = result.get("modos")
        n = mac.shape[0]
        freqs = []
        labels = []
        for i in range(n):
            f = np.nan
            if modos is not None and len(modos) > i and "Frecuencia_Hz" in modos.columns:
                try:
                    f = float(modos.iloc[i]["Frecuencia_Hz"])
                except Exception:
                    f = np.nan
            freqs.append(f)
            labels.append(f"M{i+1}\n{f:.2f} Hz" if np.isfinite(f) else f"M{i+1}")

        from mac_plots import draw_mac
        draw_mac(self.mac_plot, mac, freqs, self.current_record())

        pair_rows = []
        for i in range(n):
            for j in range(i + 1, n):
                val = float(mac[i, j]) if np.isfinite(mac[i, j]) else np.nan
                pair_rows.append((f"P{i+1}-{j+1}", i+1, j+1, freqs[i], freqs[j], val))
        pair_rows.sort(key=lambda x: (-1 if not np.isfinite(x[-1]) else -x[-1], x[1], x[2]))
        for par, mi, mj, fi, fj, mv in pair_rows:
            self.mac_tree.insert("", "end", values=(
                par,
                mi,
                mj,
                f"{fi:.4f}" if np.isfinite(fi) else "—",
                f"{fj:.4f}" if np.isfinite(fj) else "—",
                f"{mv:.4f}" if np.isfinite(mv) else "—",
            ))
        if hasattr(self, "mac_note"):
            off = [r for r in pair_rows if np.isfinite(r[-1])]
            best = off[0] if off else None
            if best is None:
                self.mac_note.set(f"MAC modal: {n} mode(s) available.")
            else:
                self.mac_note.set(
                    f"MAC modal: {n} mode(s). Highest off-diagonal MAC = {best[-1]:.4f} between Mode {best[1]} and Mode {best[2]}."
                )

    def plot_ia(self):
        result = self.load_result_from_excel()
        self.ia_method_label.set(self.vars["cluster_method"].get().upper())
        for x in self.ia_tree.get_children():
            self.ia_tree.delete(x)

        ax = self.ia_plot.reset()
        if not result or result.get("stable") is None or len(result["stable"]) == 0:
            ax.text(0.5, 0.5, "No clustered stable poles are available.", ha="center", va="center", transform=ax.transAxes)
            self.ia_plot.draw()
            return

        st = result["stable"].copy()
        st["Cluster"] = pd.to_numeric(st["Cluster"], errors="coerce").fillna(-1).astype(int)

        clusters = sorted(st["Cluster"].unique())
        cmap = matplotlib.colormaps["tab20"]
        for i, cl in enumerate(clusters):
            g = st[st["Cluster"] == cl]
            if cl == -1:
                ax.scatter(g["Frecuencia_Hz"], g["Amortiguamiento_%"], s=18, marker="x", label="Noise -1")
            else:
                ax.scatter(g["Frecuencia_Hz"], g["Amortiguamiento_%"], s=24, color=cmap(i % 20), label=f"Cluster {cl}")

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Damping (%)")
        ax.set_title(f"{self.vars['cluster_method'].get().upper()} · stable poles · Record {self.current_record()}")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        self.ia_plot.draw()

        for _, r in st.sort_values(["Cluster", "Frecuencia_Hz"]).iterrows():
            state = "NOISE" if int(r["Cluster"]) == -1 else "CLUSTERED"
            self.ia_tree.insert("", "end", values=(
                int(r["Cluster"]), state,
                f"{float(r['Frecuencia_Hz']):.4f}",
                f"{float(r['Amortiguamiento_%']):.3f}",
                f"{float(r.get('MAC',0)):.3f}",
                int(r["Orden"])
            ))

    def recluster_current(self):
        rec = self.current_record()
        result = self.load_result_from_excel(rec)
        if not result or result.get("polos") is None:
            messagebox.showinfo("AI", "Process the record first.")
            return

        # Reprocess the full record so the selected clustering method updates all outputs.
        if not self.groups or rec > len(self.groups):
            messagebox.showinfo("AI", "Scan the data first.")
            return
        self.data_tree.selection_set(str(rec))
        self.start_processing("selected")

    def plot_history(self):
        cfg = None
        try:
            cfg = self.build_config()
        except Exception:
            return

        rows = []
        paths = sorted(glob.glob(os.path.join(cfg.out_dir, "REGISTRO_*", "RESULTS_REGISTRO_*.xlsx")))
        if not paths:
            paths = sorted(glob.glob(os.path.join(cfg.out_dir, "REGISTRO_*", "RESULTADOS_REGISTRO_*.xlsx")))
        for p in paths:
            try:
                rec = int(Path(p).parent.name.split("_")[-1])
                df = pd.read_excel(p, sheet_name="05_Modos")
                for _, r in df.iterrows():
                    rows.append({
                        "Registro": rec,
                        "Frecuencia_Hz": float(r["Frecuencia_Hz"]),
                        "Damping_%": float(r["Amortiguamiento_%"]),
                    })
            except Exception:
                pass

        ax = self.history_plot.reset()
        if not rows:
            ax.text(0.5, 0.5, "No historical results are available yet.", ha="center", va="center", transform=ax.transAxes)
            self.history_plot.draw()
            self.m_modes.set("0")
            return

        df = pd.DataFrame(rows)
        ax.scatter(df["Registro"], df["Frecuencia_Hz"], s=28, alpha=0.8)
        for rec, g in df.groupby('Registro'):
            ax.plot([rec]*len(g), g["Frecuencia_Hz"], alpha=0.2)
        ax.set_xlabel("Record")
        ax.set_ylabel("Modal frequency (Hz)")
        ax.set_title("History of identified frequencies")
        ax.grid(alpha=0.25)
        self.history_plot.draw()
        self.m_modes.set(str(len(df)))

    def _clear_results_tables(self, trees=None):
        targets = trees if trees is not None else self.total_result_tables
        for tree in targets.values():
            tree.delete(*tree.get_children())

    def _processed_result_records(self, summary_only=False, out_dir=None):
        """Return processed records; summary mode skips pole/Welch sheets to save RAM."""
        cfg = self.build_config()
        directory = out_dir or cfg.out_dir
        paths = sorted(glob.glob(os.path.join(directory, "REGISTRO_*", "RESULTS_REGISTRO_*.xlsx")))
        if not paths:
            paths = sorted(glob.glob(os.path.join(directory, "REGISTRO_*", "RESULTADOS_REGISTRO_*.xlsx")))
        out = []
        seen = set()
        for p in paths:
            try:
                rec = int(Path(p).parent.name.split("_")[-1])
            except Exception:
                continue
            if rec in seen:
                continue
            result = self.load_result_from_excel(rec, summary_only=summary_only, out_dir=out_dir)
            if result:
                out.append((rec, result))
                seen.add(rec)
        return out

    def _shape_rows(self, result):
        """Standardized modal-shape rows using only X/Y/Z."""
        rows = []
        shapes = result.get("formas") or []
        modes = result.get("modos")
        modes = modes.copy() if modes is not None else pd.DataFrame()

        for k, phi in enumerate(shapes, start=1):
            phi = np.asarray(phi, dtype=float).reshape(-1)
            if len(phi) < 3:
                continue
            freq = np.nan
            if len(modes):
                try:
                    if "Modo" in modes.columns:
                        hit = modes[pd.to_numeric(modes["Modo"], errors="coerce") == k]
                        if len(hit):
                            freq = float(hit.iloc[0]["Frecuencia_Hz"])
                        elif len(modes) >= k:
                            freq = float(modes.iloc[k-1]["Frecuencia_Hz"])
                    elif len(modes) >= k:
                        freq = float(modes.iloc[k-1]["Frecuencia_Hz"])
                except Exception:
                    pass
            n_sensors = len(phi) // 3
            for sensor_idx in range(n_sensors):
                base = sensor_idx * 3
                rows.append({
                    "Mode": k,
                    "Frequency_Hz": freq,
                    "Sensor": f"S{sensor_idx+1}",
                    "X": float(phi[base+0]),
                    "Y": float(phi[base+1]),
                    "Z": float(phi[base+2]),
                })
        return pd.DataFrame(rows)

    def _populate_results_collection(self, collection, scope_label="", global_df=None, definitive_df=None, definitive_shapes_df=None, trees=None, note=None):
        """Populate Results tables from one or many result dictionaries."""
        trees = self.total_result_tables if trees is None else trees
        note = self.result_note if note is None else note
        self._clear_results_tables(trees)
        total_modes = 0
        total_data_modes = 0
        total_fdd = 0
        total_shapes = 0

        for rec_label, result in collection:
            rec_label = directions.table_scope_label(rec_label, self._axis_mapping())
            # SSI-COV modes
            df = result.get("modos")
            if df is not None and len(df):
                df = df.copy().sort_values("Frecuencia_Hz").reset_index(drop=True)
                for i, (_, r) in enumerate(df.iterrows(), start=1):
                    trees["results_tree"].insert("", "end", values=(
                        rec_label,
                        int(r.get("Modo", i)) if pd.notna(r.get("Modo", i)) else i,
                        f"{float(r['Frecuencia_Hz']):.4f}",
                        f"{float(r.get('Periodo_s', 1.0/float(r['Frecuencia_Hz']))):.4f}",
                        f"{float(r['Amortiguamiento_%']):.3f}",
                        f"{float(r.get('MAC_mediana', np.nan)):.3f}",
                        int(r.get("Polos", 0)),
                        int(r.get("Cluster", -1)),
                    ))
                total_modes += len(df)

            # SSI-DATA modes
            data_df = result.get("ssi_data_modos")
            if data_df is not None and len(data_df):
                data_df = data_df.copy().sort_values("Frecuencia_Hz").reset_index(drop=True)
                for i, (_, r) in enumerate(data_df.iterrows(), start=1):
                    trees["results_data_tree"].insert("", "end", values=(
                        rec_label,
                        int(r.get("Modo", i)) if pd.notna(r.get("Modo", i)) else i,
                        f"{float(r['Frecuencia_Hz']):.4f}",
                        f"{float(r.get('Periodo_s', 1.0/float(r['Frecuencia_Hz']))):.4f}",
                        f"{float(r['Amortiguamiento_%']):.3f}",
                        f"{float(r.get('MAC_mediana', np.nan)):.3f}",
                        int(r.get("Polos", 0)),
                        int(r.get("Cluster", -1)),
                    ))
                total_data_modes += len(data_df)

            # SSI-DATA structural validation summary
            ordered_df = result.get("ssi_data_ordered")
            if ordered_df is None or len(ordered_df) == 0 or "Structural_Mode" not in ordered_df.columns:
                ordered_df = eng.tabla_ssi_data_validacion(
                    result.get("modos"), result.get("ssi_data_modos"), result.get("ssi_cov_vs_data")
                )
            if ordered_df is not None and len(ordered_df):
                ordered_df = ordered_df.copy().sort_values("COV_Frequency_Hz").reset_index(drop=True)

                def _odata(value, fmt=".4f"):
                    try:
                        value = float(value)
                        return format(value, fmt) if np.isfinite(value) else "—"
                    except Exception:
                        return "—"

                for i, (_, r) in enumerate(ordered_df.iterrows(), start=1):
                    trees["results_data_ordered_tree"].insert("", "end", values=(
                        rec_label,
                        int(r.get("Structural_Mode", i)) if pd.notna(r.get("Structural_Mode", i)) else i,
                        _odata(r.get("COV_Frequency_Hz"), ".4f"),
                        _odata(r.get("DATA_Frequency_Hz"), ".4f"),
                        _odata(r.get("Frequency_Difference_%"), ".3f"),
                        _odata(r.get("MAC_COV_DATA"), ".3f"),
                        str(r.get("Result", "Not identified")),
                        _odata(r.get("COV_Damping_%"), ".3f"),
                        _odata(r.get("DATA_Damping_%"), ".3f"),
                        int(r.get("DATA_Poles", 0)) if pd.notna(r.get("DATA_Poles", np.nan)) else "—",
                        int(r.get("DATA_Cluster", -1)) if pd.notna(r.get("DATA_Cluster", np.nan)) else "—",
                    ))

            # FDD peaks
            fdd = result.get("fdd")
            if fdd is not None and len(fdd):
                fdd = fdd.copy().sort_values("Frecuencia_FDD_Hz").reset_index(drop=True)
                for i, (_, r) in enumerate(fdd.iterrows(), start=1):
                    freq = float(r["Frecuencia_FDD_Hz"])
                    trees["results_fdd_tree"].insert("", "end", values=(
                        rec_label,
                        int(r.get("FDD_Mode", i)) if pd.notna(r.get("FDD_Mode", i)) else i,
                        str(r.get("Valor_singular", "")),
                        f"{freq:.4f}",
                        f"{(1.0/freq if freq > 0 else np.nan):.4f}",
                        f"{float(r.get('PSD_singular', np.nan)):.6e}",
                    ))
                total_fdd += len(fdd)

            # Modal shapes
            shapes_df = self._shape_rows(result)
            if len(shapes_df):
                for _, r in shapes_df.sort_values(["Mode", "Sensor"]).iterrows():
                    trees["results_shapes_tree"].insert("", "end", values=(
                        rec_label,
                        int(r["Mode"]),
                        f"{float(r['Frequency_Hz']):.4f}" if np.isfinite(float(r['Frequency_Hz'])) else "—",
                        str(r["Sensor"]),
                        f"{float(r['X']):.6f}" if np.isfinite(float(r['X'])) else "",
                        f"{float(r['Y']):.6f}" if np.isfinite(float(r['Y'])) else "",
                        f"{float(r['Z']):.6f}" if np.isfinite(float(r['Z'])) else "",
                    ))
                total_shapes += len(shapes_df)

        if global_df is not None and len(global_df):
            for _, r in global_df.iterrows():
                def _fmt_optional(value, fmt=".4f"):
                    try:
                        value = float(value)
                        return format(value, fmt) if np.isfinite(value) else "—"
                    except Exception:
                        return "—"

                trees["results_global_tree"].insert("", "end", values=(
                    int(r["Modo_global"]),
                    f"{float(r['Frecuencia_mediana_Hz']):.4f}",
                    f"{float(r['Periodo_s']):.4f}",
                    f"{float(r['Amortiguamiento_mediana_%']):.3f}",
                    int(r["Registros_soporte"]),
                    f"{float(r.get('Persistencia_%', np.nan)):.1f}",
                    int(r["Observaciones"]),
                    f"{float(r['Std_f_Hz']):.4f}",
                    _fmt_optional(r.get("CV_f_%"), ".3f"),
                    f"{float(r['MAC_mediana']):.3f}",
                    _fmt_optional(r.get("MAC_entre_registros"), ".3f"),
                    int(r.get("FDD_soporte", 0)),
                    _fmt_optional(r.get("FDD_mediana_Hz"), ".4f"),
                    _fmt_optional(r.get("Error_FDD_SSI_%"), ".3f"),
                    int(r["Polos_total"]),
                ))

        if definitive_df is not None and len(definitive_df):
            def _dfmt(v, fmt=".4f"):
                try:
                    v = float(v)
                    return format(v, fmt) if np.isfinite(v) else "—"
                except Exception:
                    return "—"
            for _, r in definitive_df.iterrows():
                trees["results_definitive_tree"].insert("", "end", values=(
                    f"M{int(r.get('Structural_Mode', 0))}",
                    _dfmt(r.get("Median_Frequency_Hz"), ".4f"),
                    _dfmt(r.get("Period_s"), ".4f"),
                    _dfmt(r.get("Median_Damping_%"), ".3f"),
                    int(r.get("Records_Support", 0)),
                    _dfmt(r.get("Persistence_%"), ".2f"),
                    _dfmt(r.get("CV_f_%"), ".3f"),
                    _dfmt(r.get("Cross_Record_MAC"), ".4f"),
                    int(r.get("FDD_SV1_SV2_Support", 0)),
                    _dfmt(r.get("FDD_Validation_%"), ".1f"),
                    int(r.get("SSI_DATA_Validated", 0)),
                    _dfmt(r.get("SSI_DATA_Validation_%"), ".1f"),
                    str(r.get("Status", "")),
                    int(r.get("Original_Global_Mode", 0)),
                ))

        if definitive_shapes_df is not None and len(definitive_shapes_df):
            for _, r in definitive_shapes_df.sort_values(["Structural_Mode", "Sensor"]).iterrows():
                trees["results_definitive_shapes_tree"].insert("", "end", values=(
                    f"M{int(r.get('Structural_Mode', 0))}",
                    _dfmt(r.get("Frequency_Hz"), ".4f"),
                    str(r.get("Sensor", "")),
                    _dfmt(r.get("X"), ".6f"),
                    _dfmt(r.get("Y"), ".6f"),
                    _dfmt(r.get("Z"), ".6f"),
                    int(r.get("Shape_Records", 0)),
                    int(r.get("Original_Global_Mode", 0)),
                ))

        note.set(
            f"{scope_label} · {total_modes} SSI-COV mode row(s) · {total_data_modes} SSI-DATA mode row(s) · "
            f"{total_fdd} FDD peak row(s) · {total_shapes} modal-shape sensor row(s)."
        )

    def _prepare_time_window(self, rec, start_s, end_s, cfg):
        """Synchronize, calibrate and filter once for the identical four inputs."""
        if not self.groups or rec < 1 or rec > len(self.groups):
            raise RuntimeError("Scan the DATA tab first so the raw files for this record are available.")
        if start_s < 0 or end_s <= start_s:
            raise ValueError("End time must be greater than start time.")
        if end_s - start_s < 5.0:
            raise ValueError("Use a time window of at least 5 s. Longer windows are recommended for OMA.")

        group = self.groups[rec - 1]
        files = [x["path"] for x in group["items"]]
        lista = [eng.leer_txt_acelerometro(p) for p in files]

        # Read only as far as the requested end time; cfg.max_seconds does not
        # restrict an explicit Results-window request.
        t, matriz, fs, inicio, fin = eng.sincronizar_sensores(lista, max_seconds=float(end_s))
        t = np.asarray(t, dtype=float)
        if not len(t):
            raise RuntimeError("The synchronized record is empty.")
        if start_s >= float(t[-1]):
            raise ValueError(f"Start time {start_s:.2f} s is outside the available synchronized duration ({t[-1]:.2f} s).")

        i0 = int(np.searchsorted(t, start_s, side="left"))
        i1 = int(np.searchsorted(t, end_s, side="right"))
        i1 = min(i1, len(t))
        min_br = max(cfg.br, cfg.ssi_data_br if cfg.usar_ssi_data else cfg.br)
        if i1 - i0 < max(32, 2 * min_br + 4):
            raise RuntimeError("The selected window contains too few samples for the configured SSI analysis.")

        tseg = t[i0:i1] - t[i0]
        matriz = matriz[i0:i1, : ]
        matriz = eng.aplicar_sensibilidad(matriz, cfg.sensibilidades())
        y_local = eng.preparar_matriz_oma(matriz, fs, cfg)
        y = eng.corregir_orientacion_sensores(
            y_local, cfg.corregir_orientacion_real, swap_sensors=cfg.sensores_swap()
        )
        return t, y, fs, inicio, fin, i0, i1, tseg

    def _calculate_time_window_result(self, rec, start_s, end_s, cfg=None, prepared=None):
        """Identify one component set of a finite interval and export it."""
        cfg = cfg or self.build_config()
        t, y, fs, inicio, fin, i0, i1, tseg = prepared or self._prepare_time_window(rec, start_s, end_s, cfg)
        channel_indices = components.indices(cfg)
        y = components.select(y, cfg)
        names = [eng.nombres_canales(cfg.num_sensors)[j] for j in channel_indices]

        df_w = eng.obtener_welch(y, fs, names, cfg)
        df_fdd_curves, df_fdd = eng.obtener_fdd_svd(y, fs, cfg)
        df_poles, pole_vectors = eng.construir_estabilizacion(y, fs, cfg)
        df_stable, df_modes, mode_vectors = eng.agrupar_polos_estables(df_poles, pole_vectors, cfg)
        df_comp = eng.comparar_fdd_ssi(df_fdd, df_modes)
        # Expand only after independent COV/DATA matching below.
        shapes_xyz = pd.DataFrame()

        data_poles = pd.DataFrame()
        data_stable = pd.DataFrame()
        data_modes = pd.DataFrame()
        data_vectors = []
        cov_vs_data = pd.DataFrame()
        data_shapes = pd.DataFrame()
        if cfg.usar_ssi_data:
            data_poles, data_pole_vectors = eng.construir_estabilizacion_ssidata(y, fs, cfg)
            data_stable, data_modes, data_vectors = eng.agrupar_polos_estables(data_poles, data_pole_vectors, cfg)
            cov_vs_data = eng.comparar_ssicov_ssidata(
                df_modes, mode_vectors, data_modes, data_vectors,
                freq_tol_pct=cfg.ssi_data_match_freq_pct,
                mac_min=cfg.ssi_data_match_mac,
            )
        mode_vectors = components.expand_vectors(mode_vectors, cfg)
        data_vectors = components.expand_vectors(data_vectors, cfg)
        shapes_xyz = eng.tabla_formas_modales_xyz(mode_vectors, df_modes)
        data_shapes = eng.tabla_formas_modales_xyz(data_vectors, data_modes)

        # Export a self-contained window result workbook.
        folder = os.path.join(cfg.out_dir, f"REGISTRO_{rec:03d}", "TIME_WINDOWS")
        os.makedirs(folder, exist_ok=True)
        s0 = f"{start_s:.2f}".replace(".", "p")
        s1 = f"{end_s:.2f}".replace(".", "p")
        xlsx = os.path.join(folder, f"RESULTS_REGISTRO_{rec:03d}_T{s0}_T{s1}.xlsx")

        window_info = pd.DataFrame([{
            "Record": rec,
            "Requested_Start_s": float(start_s),
            "Requested_End_s": float(end_s),
            "Actual_Start_s": float(t[i0]),
            "Actual_End_s": float(t[i1-1]),
            "Window_Duration_s": float(tseg[-1]) if len(tseg) else 0.0,
            "fs_Hz": float(fs),
            "Samples": int(len(tseg)),
            "Analysis_components": components.label(cfg.analysis_components),
            "Analysis_channel_count": len(channel_indices),
            "Common_Start_Timestamp": datetime.fromtimestamp(inicio),
            "Common_End_Timestamp": datetime.fromtimestamp(fin),
        }])

        with pd.ExcelWriter(xlsx, engine="openpyxl") as writer:
            window_info.to_excel(writer, sheet_name="00_Time_Window", index=False)
            eng.tabla_config(cfg).to_excel(writer, sheet_name="00_Configuracion", index=False)
            eng.tabla_direcciones(cfg).to_excel(writer, sheet_name="00_Axis_Directions", index=False)
            df_w.to_excel(writer, sheet_name="01_Welch", index=False)
            df_fdd.to_excel(writer, sheet_name="02_FDD_picos", index=False)
            df_fdd_curves.to_excel(writer, sheet_name="02B_FDD_curvas", index=False)
            df_poles.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="03_SSI_polos", index=False)
            df_stable.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="04_Clusters_IA", index=False)
            df_modes.to_excel(writer, sheet_name="05_Modos", index=False)
            df_comp.to_excel(writer, sheet_name="06_FDD_vs_SSI", index=False)
            if len(shapes_xyz):
                shapes_xyz.to_excel(writer, sheet_name="07_Modal_Shapes_XYZ", index=False)
            if cfg.usar_ssi_data:
                data_poles.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="08_SSI_DATA_poles", index=False)
                data_stable.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="09_SSI_DATA_clusters", index=False)
                data_modes.to_excel(writer, sheet_name="10_SSI_DATA_modes", index=False)
                data_ordered = eng.tabla_ssi_data_validacion(df_modes, data_modes, cov_vs_data)
                data_ordered.to_excel(writer, sheet_name="10B_SSI_DATA_Validation", index=False)
                cov_vs_data.to_excel(writer, sheet_name="11_COV_vs_DATA", index=False)
                if len(data_shapes):
                    data_shapes.to_excel(writer, sheet_name="12_SSI_DATA_shapes", index=False)
        try:
            eng.formato_excel(xlsx)
        except Exception:
            pass

        return {
            "registro": rec,
            "welch": df_w,
            "fdd": df_fdd,
            "fdd_curvas": df_fdd_curves,
            "fdd_vs_ssi": df_comp,
            "polos": df_poles,
            "stable": df_stable,
            "modos": df_modes,
            "formas": mode_vectors,
            "analysis_components": cfg.analysis_components,
            "modal_shapes_xyz": shapes_xyz,
            "ssi_data_polos": data_poles,
            "ssi_data_stable": data_stable,
            "ssi_data_modos": data_modes,
            "ssi_data_ordered": eng.tabla_ssi_data_validacion(df_modes, data_modes, cov_vs_data),
            "ssi_data_formas": data_vectors,
            "ssi_data_shapes_xyz": data_shapes,
            "ssi_cov_vs_data": cov_vs_data,
            "window_start_s": float(start_s),
            "window_end_s": float(end_s),
            "window_excel": xlsx,
            "excel": xlsx,
        }

    def calculate_four_time_window(self):
        try:
            rec = self.current_record()
            start_s = float(self.results_start_s.get().replace(",", "."))
            end_s = float(self.results_end_s.get().replace(",", "."))
        except Exception:
            messagebox.showerror("Results", "Enter valid Start and End times in seconds.")
            return
        self.results_scope.set("Time window")
        self._show_time_window_async(rec, start_s, end_s)

    def _display_four_results(self, collection, cfg, scope):
        self._four_results = collection
        results_panel.populate(self, collection, cfg, scope)
        for method, panel in self.component_overview_plots.items():
            panel.render(lambda target, method=method: components.overview(target, collection, method, cfg))

    def _total_results_directory(self):
        root = self._v("component_output_root", "").get().strip()
        joint = Path(root) / components.folder("XYZ") if root else None
        return str(joint) if joint and joint.is_dir() else None

    def browse_saved_analyses(self):
        if self.processing_active or getattr(self, "results_window_active", False):
            messagebox.showinfo("Results", "Wait for the active calculation to finish.")
            return
        directory = filedialog.askdirectory(title="Select the folder containing the four saved analyses")
        if not directory:
            return
        try:
            root = results_panel.resolve_root(directory)
            records = results_panel.saved_records(root)
            if not records:
                raise ValueError("No per-record result workbooks were found in this folder.")
            self._v("component_output_root", "").set(str(root))
            self.record_combo["values"] = [str(record) for record in records]
            if self.current_record() not in records:
                self.record_var.set(str(records[0]))
            self.results_scope.set("Current record (full)")
            self.show_four_saved_results()
            self.results_views_nb.select(self.total_results_tab)
        except Exception as exc:
            messagebox.showerror("Saved results", str(exc))

    def show_four_saved_results(self):
        root = self._v("component_output_root", "").get().strip()
        if not root:
            self.result_note.set("Calculate the four component sets first, or load their project configuration.")
            return
        rec = self.current_record()
        collection = []
        for selected in components.PLAN:
            result = self.load_result_from_excel(rec=rec, out_dir=str(Path(root)/components.folder(selected)))
            collection.append((f"R{rec} · {components.label(selected)}", result or {}))
        self._display_four_results(collection, self.build_config(), f"Record {rec} · four independent input sets")

    def _show_time_window_async(self, rec, start_s, end_s):
        from dataclasses import replace
        if self.processing_active or getattr(self, "results_window_active", False):
            messagebox.showinfo("Results", "Wait for the active calculation to finish.")
            return
        try:
            cfg = replace(self.build_config(), usar_ssi_data=True)
            cfg.normalizar()
            if not self.groups or not 1 <= rec <= len(self.groups):
                raise ValueError("Scan the DATA tab first.")
            if start_s < 0 or end_s-start_s < 5:
                raise ValueError("Choose a finite time window of at least 5 seconds.")
            root = Path(cfg.out_dir)/("FOUR_TIME_WINDOW_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
            root.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            messagebox.showerror("Time-window results", str(exc))
            return
        self.results_window_active = True
        self.progress.start(10)
        self.status_var.set(f"Calculating C1 / C2 / C3 / Joint: {start_s:.1f}-{end_s:.1f} s")
        self.result_note.set("Four independent analyses running for the same interval...")

        def completed(collection, failures):
            self.results_window_active = False
            self.progress.stop()
            self._display_four_results(collection, cfg, f"Record {rec} · {start_s:.1f}-{end_s:.1f} s · output: {root}")
            self.status_var.set("Four results ready" if not failures else "Four analyses completed with warnings")
            if failures:
                messagebox.showwarning("Component analyses", "\n".join(failures))

        def failed(error):
            self.results_window_active = False
            self.progress.stop()
            self.result_note.set("Time-window calculation failed: " + error)
            messagebox.showerror("Time-window results", error)

        def worker():
            try:
                prepared = self._prepare_time_window(rec, start_s, end_s, cfg)
                collection, failures = [], []
                for selected in components.PLAN:
                    scope = f"R{rec} · {components.label(selected)}"
                    self.after(0, lambda selected=selected: self.status_var.set("Calculating " + components.label(selected)))
                    try:
                        subcfg = replace(cfg, analysis_components=selected, out_dir=str(root/components.folder(selected)))
                        result = self._calculate_time_window_result(rec, start_s, end_s, cfg=subcfg, prepared=prepared)
                    except Exception as exc:
                        failures.append(scope + ": " + str(exc))
                        result = {}
                    collection.append((scope, result))
                components.write_window_summary(root, collection)
                self.after(0, lambda: completed(collection, failures))
            except Exception as exc:
                self.after(0, lambda error=str(exc): failed(error))
        threading.Thread(target=worker, daemon=True).start()

    def export_all_processed_results(self, notify=True, out_dir=None):
        """Create one workbook joining every already processed record."""
        try:
            cfg = self.build_config()
            if out_dir is not None:
                from dataclasses import replace
                cfg = replace(cfg, out_dir=out_dir, analysis_components="XYZ")
            else:
                self._auto_save_project_config(out_dir=cfg.out_dir)
            # Consolidation/global modes do not require raw pole clouds or Welch sheets.
            # Skip those heavy sheets to keep the 131-record export memory-safe.
            collection = self._processed_result_records(summary_only=True, out_dir=out_dir)
            if not collection:
                raise RuntimeError("No processed record Excel files were found.")

            mode_frames = []
            fdd_frames = []
            fdd_curve_frames = []
            fdd_compare_frames = []
            data_mode_frames = []
            data_ordered_frames = []
            cov_data_compare_frames = []
            data_shape_frames = []
            shape_frames = []
            time_frames = []
            engine_results = []

            for rec, result in collection:
                engine_results.append(result)
                modes = result.get("modos")
                if modes is not None and len(modes):
                    g = modes.copy()
                    g.insert(0, "Record", rec)
                    mode_frames.append(g)

                data_modes = result.get("ssi_data_modos")
                if data_modes is not None and len(data_modes):
                    g = data_modes.copy()
                    g.insert(0, "Record", rec)
                    data_mode_frames.append(g)

                ordered_data = result.get("ssi_data_ordered")
                if ordered_data is None or len(ordered_data) == 0 or "Structural_Mode" not in ordered_data.columns:
                    ordered_data = eng.tabla_ssi_data_validacion(
                        result.get("modos"), result.get("ssi_data_modos"), result.get("ssi_cov_vs_data")
                    )
                if ordered_data is not None and len(ordered_data):
                    g = ordered_data.copy().sort_values("COV_Frequency_Hz").reset_index(drop=True)
                    g.insert(0, "Record", rec)
                    data_ordered_frames.append(g)

                cov_data = result.get("ssi_cov_vs_data")
                if cov_data is not None and len(cov_data):
                    g = cov_data.copy()
                    g.insert(0, "Record", rec)
                    cov_data_compare_frames.append(g)

                data_shapes = result.get("ssi_data_shapes_xyz")
                if data_shapes is not None and len(data_shapes):
                    g = data_shapes.copy()
                    g.insert(0, "Record", rec)
                    data_shape_frames.append(g)

                fdd = result.get("fdd")
                if fdd is not None and len(fdd):
                    g = fdd.copy()
                    g.insert(0, "Record", rec)
                    fdd_frames.append(g)

                fdd_curves = result.get("fdd_curvas")
                if fdd_curves is not None and len(fdd_curves):
                    g = fdd_curves.copy()
                    g.insert(0, "Record", rec)
                    fdd_curve_frames.append(g)

                fdd_comp = result.get("fdd_vs_ssi")
                if fdd_comp is not None and len(fdd_comp):
                    g = fdd_comp.copy()
                    g.insert(0, "Record", rec)
                    fdd_compare_frames.append(g)

                shapes = self._shape_rows(result)
                if len(shapes):
                    shapes.insert(0, "Record", rec)
                    shape_frames.append(shapes)

                folder = os.path.join(cfg.out_dir, f"REGISTRO_{rec:03d}")
                p = os.path.join(folder, f"RESULTS_REGISTRO_{rec:03d}.xlsx")
                if not os.path.exists(p):
                    p = os.path.join(folder, f"RESULTADOS_REGISTRO_{rec:03d}.xlsx")
                try:
                    tm = pd.read_excel(p, sheet_name="00_Tiempo")
                    tm.insert(0, "Source_Record", rec)
                    time_frames.append(tm)
                except Exception:
                    pass

            all_modes = pd.concat(mode_frames, ignore_index=True) if mode_frames else pd.DataFrame()
            all_fdd = pd.concat(fdd_frames, ignore_index=True) if fdd_frames else pd.DataFrame()
            all_fdd_curves = pd.concat(fdd_curve_frames, ignore_index=True) if fdd_curve_frames else pd.DataFrame()
            all_fdd_compare = pd.concat(fdd_compare_frames, ignore_index=True) if fdd_compare_frames else pd.DataFrame()
            all_data_modes = pd.concat(data_mode_frames, ignore_index=True) if data_mode_frames else pd.DataFrame()
            all_data_ordered = pd.concat(data_ordered_frames, ignore_index=True) if data_ordered_frames else pd.DataFrame()
            if len(all_data_ordered):
                all_data_ordered = all_data_ordered.sort_values(["Record", "COV_Frequency_Hz"]).reset_index(drop=True)
            all_cov_data = pd.concat(cov_data_compare_frames, ignore_index=True) if cov_data_compare_frames else pd.DataFrame()
            all_data_shapes = pd.concat(data_shape_frames, ignore_index=True) if data_shape_frames else pd.DataFrame()
            all_shapes = pd.concat(shape_frames, ignore_index=True) if shape_frames else pd.DataFrame()
            all_times = pd.concat(time_frames, ignore_index=True) if time_frames else pd.DataFrame()
            duration_detail_df, duration_summary_df = eng.resumir_duraciones_registros(all_times)
            global_members_df, global_df = eng.agrupar_modos_globales(engine_results, cfg)
            definitive_df, definitive_shapes_df, definitive_audit_df = eng.construir_modos_definitivos(
                engine_results, cfg, global_members_df=global_members_df, global_df=global_df
            )

            path = os.path.join(cfg.out_dir, "RESULTS_ALL_PROCESSED.xlsx")
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                eng.tabla_config(cfg).to_excel(writer, sheet_name="00_Configuracion", index=False)
                eng.tabla_direcciones(cfg).to_excel(writer, sheet_name="00_Axis_Directions", index=False)
                pd.DataFrame([{
                    "Processed_Records": len(collection),
                    "Created": datetime.now(),
                    "Description": "Consolidated results from all per-record result workbooks found in the output folder.",
                }]).to_excel(writer, sheet_name="00_Summary", index=False)
                if len(all_times):
                    all_times.to_excel(writer, sheet_name="00_Record_Times", index=False)
                if duration_summary_df is not None and len(duration_summary_df):
                    duration_summary_df.to_excel(writer, sheet_name="00A_Duration_Summary", index=False)
                if duration_detail_df is not None and len(duration_detail_df):
                    duration_detail_df.to_excel(writer, sheet_name="00B_Duration_Audit", index=False)
                if len(all_modes):
                    all_modes.to_excel(writer, sheet_name="01_SSI_COV_All", index=False)
                if len(all_fdd):
                    all_fdd.to_excel(writer, sheet_name="02_FDD_All", index=False)
                if len(all_fdd_curves):
                    all_fdd_curves.to_excel(writer, sheet_name="02B_FDD_Curves_All", index=False)
                if len(all_fdd_compare):
                    all_fdd_compare.to_excel(writer, sheet_name="02C_FDD_vs_SSI_All", index=False)
                if len(all_shapes):
                    all_shapes.to_excel(writer, sheet_name="03_Modal_Shapes_XYZ_All", index=False)
                if len(all_data_modes):
                    all_data_modes.to_excel(writer, sheet_name="05_SSI_DATA_All", index=False)
                if len(all_data_ordered):
                    all_data_ordered.to_excel(writer, sheet_name="05D_SSI_DATA_Validation", index=False)
                if len(all_cov_data):
                    all_cov_data.to_excel(writer, sheet_name="05B_COV_vs_DATA_All", index=False)
                if len(all_data_shapes):
                    all_data_shapes.to_excel(writer, sheet_name="05C_DATA_Shapes_All", index=False)
                if global_df is not None and len(global_df):
                    global_df.to_excel(writer, sheet_name="04_Global_Modes", index=False)
                if global_members_df is not None and len(global_members_df):
                    global_members_df.to_excel(writer, sheet_name="04B_Global_Mode_Members", index=False)
                if definitive_audit_df is not None and len(definitive_audit_df):
                    definitive_audit_df.to_excel(writer, sheet_name="04C_Definitive_Audit", index=False)
                if definitive_df is not None and len(definitive_df):
                    definitive_df.to_excel(writer, sheet_name="04D_Definitive_Modes", index=False)
                if definitive_shapes_df is not None and len(definitive_shapes_df):
                    definitive_shapes_df.to_excel(writer, sheet_name="04E_Definitive_Shapes", index=False)
            try:
                eng.formato_excel(path)
            except Exception:
                pass

            if notify:
                messagebox.showinfo("Total results", f"Combined workbook created:\n{path}")
            return path, collection, global_df, definitive_df, definitive_shapes_df
        except Exception as e:
            if notify:
                messagebox.showerror("Total results", str(e))
                return None
            raise

    def show_results(self):
        scope = self.results_scope.get().strip() if hasattr(self, "results_scope") else "Current record (full)"

        if scope == "Time window":
            try:
                rec = self.current_record()
                start_s = float(self.results_start_s.get().replace(",", "."))
                end_s = float(self.results_end_s.get().replace(",", "."))
            except Exception:
                messagebox.showerror("Results", "Enter valid Start and End times in seconds.")
                return
            self._show_time_window_async(rec, start_s, end_s)
            return

        if scope == "All processed records":
            try:
                _path, collection, global_df, definitive_df, definitive_shapes_df = self.export_all_processed_results(notify=False, out_dir=self._total_results_directory())
                self.results_views_nb.select(self.total_results_tab)
                self._populate_results_collection(
                    collection,
                    scope_label=f"All processed records ({len(collection)})",
                    global_df=global_df,
                    definitive_df=definitive_df,
                    definitive_shapes_df=definitive_shapes_df,
                )
            except Exception as e:
                messagebox.showerror("Results", str(e))
            return

        if self._v("component_output_root", "").get().strip():
            self.show_four_saved_results()
            return

        result = self.load_result_from_excel()
        if not result:
            self._clear_results_tables()
            self.result_note.set("No results are available for the selected record.")
            return
        rec = self.current_record()
        self._four_results = [(rec, result)]
        results_panel.populate(self, self._four_results, self.build_config(), f"Record {rec} · full processed interval")

    # OPTIONAL ADVANCED AI - ACCIONES

    def _require_groups(self):
        if not self.groups:
            raise RuntimeError(
                "No records have been detected. Go to DATA and click "
                "'Scan / refresh' y espera a que termine el escaneo."
            )

    def train_autoencoder_ui(self):
        try:
            self._require_groups()
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            records = aicfg.baseline_list()
            if not records:
                raise RuntimeError("Enter training records, for example: 1-40.")
            self.progress.start(10)
            self.status_var.set("Training Autoencoder...")

            def worker():
                try:
                    meta = ai.train_autoencoder(
                        eng, self.groups, cfg, aicfg, records,
                        logger=self._set_status_thread
                    )
                    self.after(0, lambda: self.ae_status.set(
                        f"Autoencoder trained. Warning={meta['threshold']:.6g}; "
                        f"critical={meta.get('critical_threshold', float('nan')):.6g}; "
                        f"train windows={meta['trained_windows']}; threshold source={meta.get('threshold_source','')}; "
                        f"validation windows={meta.get('threshold_windows',0)}."
                    ))
                    self.after(0, lambda: messagebox.showinfo(
                        "Autoencoder", "Training completed."
                    ))
                except Exception as e:
                    self.after(0, lambda error=str(e): messagebox.showerror("Autoencoder", error))
                finally:
                    self.after(0, self.progress.stop)

            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Autoencoder", str(e))

    def analyze_ai_current(self):
        try:
            self._require_groups()
            rec = self.current_record()
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            if not aicfg.enabled:
                raise RuntimeError("Enable 'INCLUDE ADVANCED AI IN THE ANALYSIS'.")
            if not aicfg.use_autoencoder:
                raise RuntimeError("Enable the Autoencoder module.")
            self.progress.start(10)

            def worker():
                try:
                    folder = os.path.join(cfg.out_dir, f"REGISTRO_{rec:03d}")
                    _, summary = ai.analyze_autoencoder_record(
                        eng, self.groups[rec-1], rec, cfg, aicfg, folder,
                        logger=self._set_status_thread
                    )
                    self.after(0, self.plot_autoencoder_result)
                    self.after(0, lambda: self.ae_status.set(
                        f"Record {rec}: global={summary['Estado_global_IA']} · "
                        f"max event={summary.get('Estado_global_IA_max', '—')} · "
                        f"P95={summary.get('Indice_P95', float('nan')):.3f} · "
                        f"max={summary['Indice_max']:.3f} · peaks={summary.get('Detected_peaks', 0)}"
                    ))
                except Exception as e:
                    self.after(0, lambda error=str(e): messagebox.showerror("Autoencoder", error))
                finally:
                    self.after(0, self.progress.stop)

            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Autoencoder", str(e))

    def _load_or_detect_autoencoder_peaks(self, df, rec, cfg, aicfg):
        folder = os.path.join(cfg.out_dir, f"REGISTRO_{rec:03d}")
        peaks_path = os.path.join(folder, "IA_AUTOENCODER_PEAKS.xlsx")
        if os.path.exists(peaks_path):
            try:
                peaks = pd.read_excel(peaks_path)
            except Exception:
                peaks = pd.DataFrame()
        else:
            peaks = pd.DataFrame()
        # Recalculate from current UI settings so Refresh immediately reflects
        # changes in prominence/distance/threshold-only controls.
        if bool(aicfg.detect_peaks):
            try:
                peaks = ai.detect_autoencoder_peaks(df, aicfg)
            except Exception:
                pass
        return peaks

    def _populate_autoencoder_peak_table(self, peaks):
        tree = getattr(self, "ae_peak_tree", None)
        if tree is None:
            return
        for item in tree.get_children():
            tree.delete(item)
        if peaks is None or peaks.empty:
            return
        for _, row in peaks.iterrows():
            def _fnum(v, digits=2):
                try:
                    v = float(v)
                    return f"{v:.{digits}f}" if np.isfinite(v) else "—"
                except Exception:
                    return "—"
            tree.insert("", "end", values=(
                int(row.get("Peak", 0)),
                _fnum(row.get("Time_s"), 2),
                _fnum(row.get("Anomaly_Index"), 3),
                str(row.get("Level", "")),
                str(row.get("Dominant_Sensor", "—") or "—"),
                str(row.get("Dominant_Axis", "—") or "—"),
                _fnum(row.get("Dominant_Sensor_Contribution_%"), 1),
                _fnum(row.get("Dominant_Axis_Contribution_%"), 1),
                _fnum(row.get("Prominence"), 3),
                _fnum(row.get("Start_s"), 2),
                _fnum(row.get("End_s"), 2),
            ))

    def plot_autoencoder_result(self):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            rec = self.current_record()
            p = os.path.join(cfg.out_dir, f"REGISTRO_{rec:03d}", "IA_AUTOENCODER.xlsx")
            ax = self.ae_plot.reset()
            if not os.path.exists(p):
                ax.text(0.5, 0.5, "No Autoencoder result is available for this record.", ha="center", va="center", transform=ax.transAxes)
                self._populate_autoencoder_peak_table(pd.DataFrame())
                self.ae_plot.draw()
                return
            df = pd.read_excel(p)
            x = 0.5*(df["time_start_s"] + df["time_end_s"])
            y = pd.to_numeric(df["Indice_anomalia"], errors="coerce")
            ax.plot(x, y, marker="o", ms=3, lw=1.0, label="Anomaly index")
            ax.axhline(1.0, ls="--", lw=1.0, label="Warning threshold")
            crit_ratio = 1.5
            if "Critical_Ratio" in df.columns:
                vals = pd.to_numeric(df["Critical_Ratio"], errors="coerce").dropna()
                if len(vals):
                    crit_ratio = float(vals.median())
            ax.axhline(crit_ratio, ls=":", lw=1.0, label="Calibrated critical threshold")

            peaks = self._load_or_detect_autoencoder_peaks(df, rec, cfg, aicfg)
            self._populate_autoencoder_peak_table(peaks)
            if aicfg.detect_peaks and peaks is not None and not peaks.empty:
                alert = peaks[peaks["Level"].astype(str).str.upper().eq("ALERT")]
                critical = peaks[peaks["Level"].astype(str).str.upper().eq("CRITICAL")]
                normal = peaks[peaks["Level"].astype(str).str.upper().eq("NORMAL")]
                for subset, label, marker in ((normal, "Detected peaks", "^"), (alert, "Alert peaks", "^"), (critical, "Critical peaks", "D")):
                    if subset.empty:
                        continue
                    ax.scatter(subset["Time_s"], subset["Anomaly_Index"], marker=marker, s=45, zorder=5, label=label)
                for j, (_, row) in enumerate(peaks.iterrows()):
                    tx = float(row["Time_s"])
                    ty = float(row["Anomaly_Index"])
                    level = str(row.get("Level", ""))
                    sensor = str(row.get("Dominant_Sensor", ""))
                    axis = str(row.get("Dominant_Axis", ""))
                    loc = f" | {sensor}-{axis}" if sensor and axis and sensor != "nan" and axis != "nan" else ""
                    ax.annotate(
                        f"{tx:.0f} s | {ty:.2f} | {level}{loc}",
                        xy=(tx, ty), xytext=(0, 9 + 8*(j % 2)),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, rotation=0, clip_on=True
                    )

            ax.set_xlabel("Time (s)")
            ax.set_ylabel("MSE / threshold")
            ax.set_title(f"Autoencoder · Record {rec}")
            ax.grid(alpha=0.25)
            ax.legend()
            self.ae_plot.draw()
        except Exception as e:
            messagebox.showerror("Autoencoder", str(e))

    def analyze_ai_range(self):
        try:
            self._require_groups()
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            if not aicfg.enabled:
                raise RuntimeError("Enable 'INCLUDE ADVANCED AI IN THE ANALYSIS'.")
            if not aicfg.use_autoencoder:
                raise RuntimeError("Enable the Autoencoder module.")
            records = aicfg.analysis_list()
            records = [r for r in records if 1 <= r <= len(self.groups)]
            if not records:
                raise RuntimeError("Enter a valid analysis range, for example 52-131.")

            self.progress.start(10)
            self.status_var.set(f"Autoencoder global analysis: {len(records)} records...")

            def worker():
                try:
                    df, paths = ai.analyze_autoencoder_range(
                        eng, self.groups, cfg, aicfg, records=records,
                        logger=self._set_status_thread
                    )
                    self.after(0, self.plot_autoencoder_global_result)
                    self.after(0, lambda: self.ae_results_nb.select(1))
                    self.after(0, lambda: self.ae_status.set(
                        f"Global Autoencoder completed: R{records[0]}-R{records[-1]} · "
                        f"NORMAL={(df['Estado_global_IA'].astype(str).str.upper()=='NORMAL').sum()} · "
                        f"ALERT={(df['Estado_global_IA'].astype(str).str.upper()=='ALERT').sum()} · "
                        f"CRITICAL={(df['Estado_global_IA'].astype(str).str.upper()=='CRITICAL').sum()}"
                    ))
                    self.after(0, lambda: messagebox.showinfo(
                        "Autoencoder range",
                        f"Range analysis completed.\n\nExcel:\n{paths['excel']}\n\nChart:\n{paths['png']}"
                    ))
                except Exception as e:
                    self.after(0, lambda: messagebox.showerror("Autoencoder range", str(e)))
                finally:
                    self.after(0, self.progress.stop)

            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            messagebox.showerror("Autoencoder range", str(e))

    def _populate_autoencoder_global_table(self, df):
        tree = getattr(self, "ae_global_tree", None)
        if tree is None:
            return
        for item in tree.get_children():
            tree.delete(item)
        if df is None or df.empty:
            return

        def _fmt(v, digits=2):
            try:
                v = float(v)
                return f"{v:.{digits}f}" if np.isfinite(v) else "—"
            except Exception:
                return "—"

        for _, row in df.iterrows():
            tree.insert("", "end", values=(
                int(row.get('Registro', 0)),
                _fmt(row.get("Indice_P95"), 3),
                _fmt(row.get("Indice_max"), 3),
                _fmt(row.get("Pct_ventanas_alerta_critico"), 1),
                _fmt(row.get("Pct_ventanas_critical"), 1),
                str(row.get("Estado_global_IA", "")),
                str(row.get("Estado_global_IA_max", "")),
                str(row.get("Dominant_Sensor_at_Max", "—")),
                str(row.get("Dominant_Axis_at_Max", "—")),
                int(row.get("Detected_peaks", 0) or 0),
            ))

    def plot_autoencoder_global_result(self):
        try:
            cfg = self.build_config()
            path = os.path.join(cfg.out_dir, "IA_AUTOENCODER_GLOBAL.xlsx")
            ax = self.ae_global_plot.reset()
            if not os.path.exists(path):
                ax.text(0.5, 0.5, "No global Autoencoder result is available.\nUse 'Analyze records range'.",
                        ha="center", va="center", transform=ax.transAxes)
                self._populate_autoencoder_global_table(pd.DataFrame())
                self.ae_global_plot.draw()
                return

            df = pd.read_excel(path, sheet_name="Resumen_global")
            self._populate_autoencoder_global_table(df)
            if df.empty:
                ax.text(0.5, 0.5, "Global Autoencoder summary is empty.", ha="center", va="center", transform=ax.transAxes)
                self.ae_global_plot.draw()
                return

            x = pd.to_numeric(df["Registro"], errors="coerce")
            p95 = pd.to_numeric(df["Indice_P95"], errors="coerce")
            vmax = pd.to_numeric(df["Indice_max"], errors="coerce")
            crit_ratio = pd.to_numeric(df.get("Critical_Ratio", pd.Series([1.5])), errors="coerce").median()
            if not np.isfinite(crit_ratio):
                crit_ratio = 1.5

            ax.plot(x, p95, marker="o", ms=3, lw=1.2, label="P95 anomaly index")
            ax.plot(x, vmax, lw=0.8, alpha=0.45, label="Maximum index")
            ax.axhline(1.0, ls="--", lw=1.0, label="Warning threshold")
            ax.axhline(float(crit_ratio), ls=":", lw=1.0, label="Critical threshold")

            for state, marker_style in (("NORMAL", "o"), ("ALERT", "s"), ("CRITICAL", "^")):
                mask = df["Estado_global_IA"].astype(str).str.upper().eq(state)
                if mask.any():
                    ax.scatter(x[mask], p95[mask], marker=marker_style, s=42, label=state, zorder=4)

            ax.set_xlabel("Record")
            ax.set_ylabel("MSE / warning threshold")
            ax.set_title("Autoencoder · global range summary (robust P95 criterion)")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, ncol=2)
            self.ae_global_plot.draw()
        except Exception as e:
            messagebox.showerror("Autoencoder global summary", str(e))

    def export_autoencoder_peaks_ui(self):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            rec = self.current_record()
            folder = os.path.join(cfg.out_dir, f"REGISTRO_{rec:03d}")
            result_path = os.path.join(folder, "IA_AUTOENCODER.xlsx")
            if not os.path.exists(result_path):
                raise RuntimeError("Analyze the current record with the Autoencoder first.")
            df = pd.read_excel(result_path)
            peaks = ai.detect_autoencoder_peaks(df, aicfg) if aicfg.detect_peaks else pd.DataFrame()
            if peaks.empty:
                messagebox.showinfo("Autoencoder peaks", "No peaks satisfy the current detection criteria.")
                return
            initial = os.path.join(folder, f"IA_AUTOENCODER_PEAKS_RECORD_{rec:03d}.xlsx")
            path = filedialog.asksaveasfilename(
                title="Export Autoencoder Peaks",
                defaultextension=".xlsx",
                filetypes=[("Excel workbook", "*.xlsx"), ("All files", "*.*")],
                initialdir=os.path.dirname(initial),
                initialfile=os.path.basename(initial),
            )
            if not path:
                return
            from excel_formatting import write_report
            write_report(path, {"Picos": peaks})
            csv_path = os.path.splitext(path)[0] + ".csv"
            peaks.to_csv(csv_path, index=False, encoding="utf-8-sig")
            messagebox.showinfo("Autoencoder peaks", f"Peaks exported to:\n{path}\n{csv_path}")
        except Exception as e:
            messagebox.showerror("Autoencoder peaks", str(e))

    def train_lstm_ui(self):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            self.progress.start(10)
            self.status_var.set("Training LSTM...")

            def worker():
                try:
                    ai.train_lstm(cfg.out_dir, aicfg, logger=self._set_status_thread)
                    self.after(0, self.plot_lstm_result)
                    self.after(0, lambda: messagebox.showinfo("LSTM", "Training completed."))
                except Exception as e:
                    self.after(0, lambda error=str(e): messagebox.showerror("LSTM", error))
                finally:
                    self.after(0, self.progress.stop)
            threading.Thread(target=worker, daemon=True).start()
        except Exception as e:
            messagebox.showerror("LSTM", str(e))

    def predict_lstm_ui(self):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            ai.predict_next_lstm(cfg.out_dir, aicfg, logger=self._set_status_thread)
            self.plot_lstm_result()
        except Exception as e:
            messagebox.showerror("LSTM", str(e))

    def plot_lstm_result(self):
        try:
            cfg = self.build_config()
            hist = ai.collect_modal_history(cfg.out_dir)
            ax = self.lstm_plot.reset()
            if len(hist) == 0:
                ax.text(0.5, 0.5, "No modal history is available.", ha="center", va="center", transform=ax.transAxes)
                self.lstm_plot.draw()
                return
            ax.plot(hist["Registro"], hist["f1"], marker="o", label="observed f1")

            # Label the latest observed f1 directly on the graph.
            last_row = hist.iloc[-1]
            last_rec = int(last_row["Registro"])
            last_f1 = float(last_row["f1"])
            ax.annotate(
                f"Observed R{last_rec}: {last_f1:.4f} Hz",
                xy=(last_rec, last_f1),
                xytext=(-10, -24),
                textcoords="offset points",
                ha="right", va="top",
                fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.30", alpha=0.80),
                arrowprops=dict(arrowstyle="->", lw=0.8),
                zorder=8,
            )

            p = os.path.join(cfg.out_dir, "IA_LSTM_PREDICCION.xlsx")
            if os.path.exists(p):
                pred = pd.read_excel(p).iloc[0]
                next_rec = int(pred["Ultimo_registro"]) + 1
                pred_f1 = float(pred["Frecuencia_f1_predicha_siguiente_Hz"])
                current_f1 = float(pred["Frecuencia_f1_actual_Hz"])
                ax.scatter([next_rec], [pred_f1], marker="*", s=130, label="predicted f1", zorder=7)
                ax.plot([int(pred["Ultimo_registro"]), next_rec],
                        [current_f1, pred_f1],
                        ls="--")
                # Label the predicted next f1 directly beside the star.
                ax.annotate(
                    f"Predicted R{next_rec}: {pred_f1:.4f} Hz",
                    xy=(next_rec, pred_f1),
                    xytext=(10, 18),
                    textcoords="offset points",
                    ha="left", va="bottom",
                    fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.30", alpha=0.80),
                    arrowprops=dict(arrowstyle="->", lw=0.8),
                    zorder=8,
                )
            ax.set_xlabel("Record")
            ax.set_ylabel("First modal frequency (Hz)")
            ax.set_title("LSTM · f1 time evolution")
            ax.grid(alpha=0.25)
            ax.legend()
            self.lstm_plot.draw()
        except Exception as e:
            messagebox.showerror("LSTM", str(e))

    # ACTIVE TAB / OPEN FILES

    def _on_tab_changed(self, _event=None):
        """Debounce rapid tab switches so only the final tab triggers a redraw."""
        if self.tab_refresh_job is not None:
            try:
                self.after_cancel(self.tab_refresh_job)
            except Exception:
                pass

        self.tab_refresh_job = self.after(180, self._apply_light_tab_refresh)

    def _selected_tab_key(self):
        try:
            selected_widget = self.nb.select()
            for key, frame in self.tab.items():
                if str(frame) == selected_widget:
                    return key
        except Exception:
            pass
        return None

    def _apply_light_tab_refresh(self):
        """Update lightweight summary widgets on tab switches without disk I/O."""
        self.tab_refresh_job = None
        key = self._selected_tab_key()
        self.last_selected_tab = key

        if key == "procesamiento":
            try:
                self.update_processing_summary()
                self.update_processing_matrix_preview()
            except Exception:
                pass
        elif key == "filtrado":
            try:
                self._filter_config_changed()
            except Exception:
                pass
        elif key == "ia":
            try:
                self.ia_method_label.set(
                    self.vars.get("cluster_method", tk.StringVar(value="DBSCAN")).get().upper()
                )
            except Exception:
                pass

        # Keep status bar informative during background processing without blocking UI.
        if self.scanning_active:
            self.status_var.set("Scanning in background")
        elif self.processing_active and self.pause_active:
            self.status_var.set("Processing SAFELY PAUSED")

    def refresh_active_tab(self):
        """Schedule a lightweight refresh of the active notebook tab."""
        self._on_tab_changed()

    def open_output(self):
        try:
            cfg = self.build_config()
            os.makedirs(cfg.out_dir, exist_ok=True)
            if os.name == "nt":
                os.startfile(cfg.out_dir)
            else:
                messagebox.showinfo("Output", cfg.out_dir)
        except Exception as e:
            messagebox.showerror("Output", str(e))

    def open_record_excel(self):
        try:
            folder = self._record_folder()
            rec = self.current_record()
            candidates = [
                os.path.join(folder, f"RESULTS_REGISTRO_{rec:03d}.xlsx"),
                os.path.join(folder, f"RESULTADOS_REGISTRO_{rec:03d}.xlsx"),
            ]
            p = next((x for x in candidates if os.path.exists(x)), None)
            if not p:
                raise FileNotFoundError(candidates[0])
            os.startfile(p)
        except Exception as e:
            messagebox.showerror("Excel", str(e))

    def open_global_excel(self):
        try:
            cfg = self.build_config()
            candidates = [
                os.path.join(cfg.out_dir, "RESULTS_ALL_PROCESSED.xlsx"),
                os.path.join(cfg.out_dir, "RESUMEN_GLOBAL_V2_3.xlsx"),
            ]
            p = next((x for x in candidates if os.path.exists(x)), None)
            if not p:
                messagebox.showinfo("History", "A global Excel file does not exist yet.")
                return
            os.startfile(p)
        except Exception as e:
            messagebox.showerror("Excel", str(e))


class BridgeOMAApp(ResultsLayoutMixin, _BaseOMAApp):
    """Main Tkinter application window for Bridge Vibration Analysis."""
    def _style(self):
        super()._style()
        name = 'Dark · Cyan' if os.environ.get('BRIDGE_THEME', '').lower() == 'dark' else 'Light · Ocean blue'
        configure_styles(self, name)

    def __init__(self):
        super().__init__()
        install_theme_control(self)
        try:
            self.state('zoomed')
        except tk.TclError:
            pass

    def _build_parametros(self):
        page = self.tab['parametros']
        scroll = ScrollPage(page)
        self.tab['parametros'] = scroll.content
        try:
            super()._build_parametros()
        finally:
            self.tab['parametros'] = page


if __name__ == "__main__":
    app = BridgeOMAApp()
    app.mainloop()
