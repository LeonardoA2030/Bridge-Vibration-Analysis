# -*- coding: utf-8 -*-
"""Operational Modal Analysis (OMA) numerical engine for multi-sensor bridge monitoring.

Implements signal synchronization, optional denoising and bandpass filtering,
Welch PSD estimation, Frequency Domain Decomposition (FDD-SVD), Covariance-Driven
and Data-Driven Stochastic Subspace Identification (SSI-COV, SSI-DATA),
stabilization filtering, density-based pole clustering (DBSCAN/HDBSCAN),
MAC correlation, cross-record modal consolidation, and Excel/figure export.
"""

from __future__ import annotations

import os
import re
import glob
import math
import json
import gc
import threading
import traceback
from dataclasses import dataclass, asdict
import channel_mapping as directions
import component_selection as components
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt, detrend, welch, csd, find_peaks, savgol_filter, decimate
from scipy.linalg import svd, eig, pinv
try:
    import pywt
    PYWT_DISPONIBLE = True
except Exception:
    pywt = None
    PYWT_DISPONIBLE = False

from sklearn.cluster import DBSCAN
try:
    from sklearn.cluster import HDBSCAN
    HDBSCAN_DISPONIBLE = True
except Exception:
    HDBSCAN = None
    HDBSCAN_DISPONIBLE = False

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# CONSTANTS AND FILE FORMATS

def build_sensor_folders(num_sensors: int):
    return [f"SENSOR {i} - DATOS EN BRUTO" for i in range(1, int(num_sensors) + 1)]


def resolve_sensor_folder(base_dir: str, sensor_index: int) -> str:
    """Resolve the raw-data directory for sensor ``sensor_index`` across naming conventions."""
    i = int(sensor_index)
    candidatos = [
        f"SENSOR {i} - DATOS EN BRUTO",
        f"SENSOR {i}",
        f"SENSOR_{i}",
        f"Sensor {i}",
        f"S{i}",
        f"LARA {i}",
        f"LARA_{i}",
        f"NODO {i}",
        f"NODO_{i}",
    ]
    for nombre in candidatos:
        ruta = os.path.join(base_dir, nombre)
        if os.path.isdir(ruta):
            return ruta
    return os.path.join(base_dir, candidatos[0])


def detectar_numero_sensores(base_dir: str, max_sensors: int=128) -> int:
    """Detect how many consecutive sensor directories containing TXT files exist in ``base_dir``."""
    if not base_dir or not os.path.isdir(base_dir):
        return 0
    count = 0
    for i in range(1, int(max_sensors) + 1):
        ruta = resolve_sensor_folder(base_dir, i)
        if os.path.isdir(ruta) and glob.glob(os.path.join(ruta, "*.txt")):
            count = i
        else:
            break
    return count

PATRON_TIEMPO = re.compile(
    r"(\d{2}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)"
)
PATRON_DATA = re.compile(
    r"b'\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
)

MG_A_MS2 = 9.80665 / 1000.0


# CONFIGURATION

@dataclass
class Config:
    base_dir: str = ""
    out_dir: str = ""
    fmin: float = 0.50
    fmax: float = 20.0

    br: int = 100
    ordmin: int = 2
    ordmax: int = 120

    # SSI-DATA for independent validation of SSI-COV (output-only projection)
    usar_ssi_data: bool = True
    ssi_data_br: int = 120
    ssi_data_max_columns: int = 6000
    ssi_data_eps_damp: float = 0.08
    ssi_data_match_freq_pct: float = 2.5
    ssi_data_match_mac: float = 0.90

    traslape_min_seg: float = 10.0
    max_registros: int = 0  # 0 = all records
    max_seconds: float = 0.0  # 0 = full overlap

    # OPTIONAL FILTERING
    # Fixed application order:
    # Detrend -> Wavelet -> Savitzky-Golay -> Kalman -> MCKF -> Butterworth
    usar_detrend: bool = True
    usar_wavelet: bool = False
    usar_savgol: bool = False
    usar_kalman: bool = False
    usar_mckf: bool = False
    usar_butterworth: bool = True

    butter_order: int = 4
    decimation_factor: int = 1  # 1 = disabled; >1 applies zero-phase anti-aliased decimation before SSI

    wavelet_name: str = "db4"
    wavelet_level: int = 0  # 0 = automatic
    wavelet_threshold_scale: float = 1.0

    savgol_window: int = 11  # samples; forced odd
    savgol_polyorder: int = 3

    # 1D Kalman filter: Q and R scaled by channel variance.
    kalman_q_factor: float = 1e-4
    kalman_r_factor: float = 5e-2

    # Robust scalar MCKF with Gaussian correntropy kernel.
    mckf_q_factor: float = 1e-4
    mckf_r_factor: float = 5e-2
    mckf_sigma_factor: float = 2.0
    mckf_iterations: int = 3

    damping_min: float = 0.0
    damping_max: float = 0.06
    eps_freq: float = 0.01
    eps_damp: float = 0.05
    mac_estable: float = 0.95

    fdd_n_singulares: int = 3
    fdd_prominence_factor: float = 0.025
    fdd_min_separacion_hz: float = 0.10

    dbscan_eps_local: float = 0.20
    dbscan_min_samples: int = 3
    dbscan_peso_frecuencia: float = 2.0
    dbscan_peso_mac: float = 1.0

    # Stable-pole clustering
    cluster_method: str = "DBSCAN"  # DBSCAN | HDBSCAN
    hdbscan_min_cluster_size: int = 3
    hdbscan_min_samples: int = 3
    hdbscan_cluster_selection_epsilon: float = 0.0

    # Global modal association across records
    global_frequency_rule: str = "RELATIVE"  # RELATIVE | ABSOLUTE | BOTH
    tolerancia_agrupamiento_modal_hz: float = 0.30
    tolerancia_agrupamiento_modal_pct: float = 2.5
    mac_agrupamiento_global: float = 0.90
    usar_mac_agrupamiento_global: bool = True
    un_modo_por_registro_global: bool = True

    # Criteria for selecting definitive structural modes
    definitive_min_persistence_pct: float = 50.0
    definitive_min_cross_record_mac: float = 0.98
    definitive_min_ssi_data_validation_pct: float = 70.0
    definitive_min_fdd_validation_pct: float = 70.0
    definitive_max_cv_f_pct: float = 1.5

    # General sensor layout (supports 1 to N triaxial sensors)
    num_sensors: int = 4
    sensor_factors_text: str = ""
    orientation_swap_sensors: str = ""
    corregir_orientacion_real: bool = False
    axis_x_direction: str = "Vertical"
    axis_y_direction: str = "Transversal"
    axis_z_direction: str = "Longitudinal"
    axis_direction_status: str = "Asumida"
    axis_direction_note: str = "User-assigned labels: C1=Z, C2=Y, C3=X."
    analysis_components: str = "XYZ"

    def sensibilidades(self):
        raw = str(self.sensor_factors_text).replace(";", ",")
        vals = []
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            vals.append(float(part))
        if len(vals) < int(self.num_sensors):
            vals.extend([1.0] * (int(self.num_sensors) - len(vals)))
        return vals[:int(self.num_sensors)]

    def sensores_swap(self):
        vals = []
        raw = str(self.orientation_swap_sensors).replace(";", ",")
        for part in raw.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                i = int(part)
                if 1 <= i <= int(self.num_sensors):
                    vals.append(i)
            except Exception:
                pass
        return sorted(set(vals))

    def normalizar(self):
        directions.validate_mapping(directions.mapping_from_config(self), self.axis_direction_status)
        if not self.out_dir:
            self.out_dir = os.path.join(self.base_dir, "AnalisisModal_V2_3")
        self.num_sensors = max(1, int(self.num_sensors))
        self.ordmin = max(2, int(self.ordmin))
        self.ordmax = max(self.ordmin + 2, int(self.ordmax))
        self.br = max(5, int(self.br))
        self.ssi_data_br = max(5, int(self.ssi_data_br))
        self.ssi_data_max_columns = max(200, int(self.ssi_data_max_columns))
        self.ssi_data_eps_damp = max(0.0, float(self.ssi_data_eps_damp))
        self.ssi_data_match_freq_pct = max(0.0, float(self.ssi_data_match_freq_pct))
        self.ssi_data_match_mac = min(1.0, max(0.0, float(self.ssi_data_match_mac)))
        self.analysis_components = components.normalize(self.analysis_components)
        self.fdd_n_singulares = max(1, int(self.fdd_n_singulares))
        self.dbscan_min_samples = max(2, int(self.dbscan_min_samples))
        self.cluster_method = str(self.cluster_method).upper().strip()
        if self.cluster_method not in {"DBSCAN", "HDBSCAN"}:
            self.cluster_method = "DBSCAN"
        self.hdbscan_min_cluster_size = max(2, int(self.hdbscan_min_cluster_size))
        self.hdbscan_min_samples = max(1, int(self.hdbscan_min_samples))
        self.hdbscan_cluster_selection_epsilon = max(0.0, float(self.hdbscan_cluster_selection_epsilon))

        # Cross-record/global modal grouping
        self.global_frequency_rule = str(self.global_frequency_rule).upper().strip()
        if self.global_frequency_rule not in {"RELATIVE", "ABSOLUTE", "BOTH"}:
            self.global_frequency_rule = "RELATIVE"
        self.tolerancia_agrupamiento_modal_hz = max(0.0, float(self.tolerancia_agrupamiento_modal_hz))
        self.tolerancia_agrupamiento_modal_pct = max(0.0, float(self.tolerancia_agrupamiento_modal_pct))
        self.mac_agrupamiento_global = float(self.mac_agrupamiento_global)
        if not (0.0 <= self.mac_agrupamiento_global <= 1.0):
            raise ValueError("Global cross-record MAC must be between 0 and 1.")

        # Definitive structural-mode criteria.
        self.definitive_min_persistence_pct = min(100.0, max(0.0, float(self.definitive_min_persistence_pct)))
        self.definitive_min_cross_record_mac = min(1.0, max(0.0, float(self.definitive_min_cross_record_mac)))
        self.definitive_min_ssi_data_validation_pct = min(100.0, max(0.0, float(self.definitive_min_ssi_data_validation_pct)))
        self.definitive_min_fdd_validation_pct = min(100.0, max(0.0, float(self.definitive_min_fdd_validation_pct)))
        self.definitive_max_cv_f_pct = max(0.0, float(self.definitive_max_cv_f_pct))

        # Normalize filtering parameters
        self.butter_order = max(1, int(self.butter_order))
        self.wavelet_name = str(self.wavelet_name).strip() or "db4"
        self.wavelet_level = max(0, int(self.wavelet_level))
        self.wavelet_threshold_scale = max(0.0, float(self.wavelet_threshold_scale))

        self.savgol_window = max(3, int(self.savgol_window))
        if self.savgol_window % 2 == 0:
            self.savgol_window += 1
        self.savgol_polyorder = max(1, int(self.savgol_polyorder))
        if self.savgol_polyorder >= self.savgol_window:
            self.savgol_polyorder = max(1, self.savgol_window - 2)

        self.kalman_q_factor = max(1e-12, float(self.kalman_q_factor))
        self.kalman_r_factor = max(1e-12, float(self.kalman_r_factor))

        self.mckf_q_factor = max(1e-12, float(self.mckf_q_factor))
        self.mckf_r_factor = max(1e-12, float(self.mckf_r_factor))
        self.mckf_sigma_factor = max(1e-6, float(self.mckf_sigma_factor))
        self.mckf_iterations = max(1, int(self.mckf_iterations))

        if self.usar_wavelet and not PYWT_DISPONIBLE:
            raise RuntimeError(
                "Wavelet Denoising is enabled, but PyWavelets is not installed."
            )

        for i, s in enumerate(self.sensibilidades(), start=1):
            if not np.isfinite(s) or s <= 0:
                raise ValueError(f"Invalid sensitivity/factor S{i}: {s}")
        if self.fmin <= 0 or self.fmax <= self.fmin:
            raise ValueError("Invalid FMIN/FMAX range.")
        if not (0 < self.mac_estable <= 1):
            raise ValueError("Stable MAC must be between 0 and 1.")


# UTILITIES

def logprint(logger, msg):
    if logger:
        logger(str(msg))


def parse_time(txt: str) -> float:
    dt = datetime.strptime(txt, "%y-%m-%d %H:%M:%S.%f")
    return dt.timestamp()


def liberar_memoria_temporal():
    """Release Python-owned temporary objects between records.

    NumPy arrays are released as soon as their last reference disappears;
    gc.collect() cleans reference cycles.  It does not delete exported results
    or modal vectors still referenced by the application.
    """
    return gc.collect()


def archivo_intervalo(path: str):
    """
    Extract the first and last timestamp of a TXT file without scanning the full file.
    Reads the head lines and the last ~256 KB, falling back to a full scan only if needed.
    """
    primero = None
    ultimo = None

    # 1) First timestamp from the file header.
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(500):
                line = f.readline()
                if not line:
                    break
                m = PATRON_TIEMPO.search(line)
                if m:
                    primero = parse_time(m.group(1))
                    break
    except Exception:
        primero = None

    # 2) Last timestamp from the tail chunk of the file.
    try:
        tail_bytes = 256 * 1024
        with open(path, "rb") as fb:
            fb.seek(0, os.SEEK_END)
            size = fb.tell()
            start = max(0, size - tail_bytes)
            fb.seek(start, os.SEEK_SET)
            data = fb.read().decode("utf-8", errors="ignore")

        matches = list(PATRON_TIEMPO.finditer(data))
        if matches:
            ultimo = parse_time(matches[-1].group(1))
    except Exception:
        ultimo = None

    # 3) Full-file scan when fast head/tail lookup does not match.
    if primero is None or ultimo is None:
        primero = None
        ultimo = None
        n = 0
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = PATRON_TIEMPO.search(line)
                if not m:
                    continue
                t = parse_time(m.group(1))
                if primero is None:
                    primero = t
                ultimo = t
                n += 1
        if primero is None or ultimo is None:
            raise ValueError(f"No valid timestamps were found in {path}")
    else:
        n = None  # line count not required for pairing files

    return {
        "path": path,
        "inicio": primero,
        "fin": ultimo,
        "n_timestamps": n,
        "duracion": max(0.0, ultimo - primero),
    }


def listar_archivos_sensores(base_dir: str, logger=None, num_sensors: int=0):
    n = int(num_sensors) if int(num_sensors) > 0 else detectar_numero_sensores(base_dir)
    if n < 1:
        raise FileNotFoundError(
            f"No sensor folders containing .txt files were found in: {base_dir}"
        )
    sensores = []
    for i in range(1, n + 1):
        ruta = resolve_sensor_folder(base_dir, i)
        if not os.path.isdir(ruta):
            raise FileNotFoundError(f"Sensor {i} folder does not exist: {ruta}")
        files = sorted(glob.glob(os.path.join(ruta, "*.txt")))
        if not files:
            raise FileNotFoundError(f"No TXT files were found in: {ruta}")
        logprint(logger, f"Reading timestamps for SENSOR {i}: {len(files)} files")
        meta = []
        for p in files:
            try:
                meta.append(archivo_intervalo(p))
            except Exception as e:
                logprint(logger, f"[WARNING] {os.path.basename(p)}: {e}")
        meta.sort(key=lambda x: x["inicio"])
        sensores.append(meta)
    return sensores


def traslape_grupo(items):
    inicio = max(x["inicio"] for x in items)
    fin = min(x["fin"] for x in items)
    return inicio, fin, fin - inicio


def emparejar_archivos(sensores, min_overlap=10.0, logger=None):
    """
    Anchor on each Sensor 1 file and pair it with the unused file from every
    other sensor that maximizes the common time overlap.
    """
    n_sensors = len(sensores)
    usados = [set() for _ in range(n_sensors)]
    grupos = []

    for i0, a0 in enumerate(sensores[0]):
        if i0 in usados[0]:
            continue

        grupo = [a0]
        indices = [i0]
        ok = True

        for s in range(1, n_sensors):
            mejor = None
            mejor_idx = None
            mejor_ov = -1.0

            for j, cand in enumerate(sensores[s]):
                if j in usados[s]:
                    continue
                temp = grupo + [cand]
                _, _, ov = traslape_grupo(temp)
                if ov > mejor_ov:
                    mejor_ov = ov
                    mejor = cand
                    mejor_idx = j

            if mejor is None or mejor_ov < min_overlap:
                ok = False
                break

            grupo.append(mejor)
            indices.append(mejor_idx)

        if ok:
            ini, fin, ov = traslape_grupo(grupo)
            if ov >= min_overlap:
                grupos.append({
                    "items": grupo,
                    "inicio": ini,
                    "fin": fin,
                    "overlap": ov,
                })
                for s, idx in enumerate(indices):
                    usados[s].add(idx)

    grupos.sort(key=lambda g: g["inicio"])
    logprint(logger, f"Groups with overlap >= {min_overlap:.1f} s: {len(grupos)}")
    return grupos


def leer_txt_acelerometro(path: str):
    """Parse raw triaxial LARA TXT log (timestamp + mg readings) into SI ``(ts, m/s^2)`` arrays."""
    day_cache = {}
    tiempos, x, y, z = [], [], [], []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Fast path for standard fixed-layout LARA lines: "YY-MM-DD HH:MM:SS.ffffff\tb' x y z"
            idx_b = line.find("b'")
            if idx_b >= 20:
                ts_part = line[:idx_b].strip()
                if (
                    len(ts_part) >= 19
                    and ts_part[2] == "-"
                    and ts_part[5] == "-"
                    and ts_part[8] == " "
                    and ts_part[11] == ":"
                    and ts_part[14] == ":"
                ):
                    day_key = ts_part[:8]
                    base = day_cache.get(day_key)
                    if base is None:
                        try:
                            base = datetime.strptime(day_key, "%y-%m-%d").timestamp()
                            day_cache[day_key] = base
                        except ValueError:
                            base = None
                    if base is not None:
                        try:
                            hh = int(ts_part[9:11])
                            mm = int(ts_part[12:14])
                            ss = float(ts_part[15:])
                            parts = line[idx_b + 2:].split()
                            if len(parts) >= 3:
                                xv = float(parts[0])
                                yv = float(parts[1])
                                zv = float(parts[2])
                                tiempos.append(base + hh * 3600.0 + mm * 60.0 + ss)
                                x.append(xv)
                                y.append(yv)
                                z.append(zv)
                                continue
                        except ValueError:
                            pass

            mt = PATRON_TIEMPO.search(line)
            md = PATRON_DATA.search(line)
            if mt and md:
                tiempos.append(parse_time(mt.group(1)))
                x.append(float(md.group(1)))
                y.append(float(md.group(2)))
                z.append(float(md.group(3)))

    if len(x) < 100:
        raise ValueError(f"Too few data points in {path}")

    ts = np.asarray(tiempos, dtype=float)
    data = np.column_stack([x, y, z]).astype(float)

    valid = np.isfinite(ts) & np.all(np.isfinite(data), axis=1)
    ts, data = ts[valid], data[valid]

    order = np.argsort(ts)
    ts, data = ts[order], data[order]
    ts, unique_idx = np.unique(ts, return_index=True)
    data = data[unique_idx]

    if len(ts) < 100:
        raise ValueError(f"Too few valid data points in {path}")

    # Convert from mg to m/s^2
    data *= MG_A_MS2
    return ts, data


def estimar_fs(lista_ts_data):
    fs_vals = []
    for ts, _ in lista_ts_data:
        dt = np.diff(ts)
        dt = dt[(dt > 0) & np.isfinite(dt)]
        if len(dt):
            med = np.median(dt)
            if med > 0:
                fs_vals.append(1.0 / med)
    if not fs_vals:
        raise ValueError("Unable to estimate the sampling frequency.")
    return float(np.median(fs_vals))


def sincronizar_sensores(lista_ts_data, max_seconds=0.0):
    """Synchronize N triaxial accelerometer records over their common time overlap."""
    if not lista_ts_data:
        raise ValueError("At least one sensor is required for synchronization.")
    inicio = max(ts[0] for ts, _ in lista_ts_data)
    fin = min(ts[-1] for ts, _ in lista_ts_data)
    if fin <= inicio:
        raise ValueError("No common time overlap was found between sensors.")

    if max_seconds and max_seconds > 0:
        fin = min(fin, inicio + float(max_seconds))

    fs = estimar_fs(lista_ts_data)
    n = int(np.floor((fin - inicio) * fs)) + 1
    if n < 100:
        raise ValueError("Too few samples after time synchronization.")

    t_abs = inicio + np.arange(n) / fs
    t_abs = t_abs[t_abs <= fin]

    channels = []
    for ts, data in lista_ts_data:
        for j in range(3):
            channels.append(np.interp(t_abs, ts, data[:, j]))

    matriz = np.column_stack(channels)
    return t_abs - t_abs[0], matriz, fs, inicio, fin


sincronizar_5_sensores = sincronizar_sensores


def aplicar_sensibilidad(matriz, factores):
    m = np.asarray(matriz, dtype=float).copy()
    n_sensors = len(factores)
    expected = 3 * n_sensors
    if m.ndim != 2 or m.shape[1] != expected:
        raise ValueError(f"Expected matrix N x {expected}; got {m.shape}")
    for s, factor in enumerate(factores):
        if factor <= 0 or not np.isfinite(factor):
            raise ValueError(f"Factor S{s+1} invalid: {factor}")
        c = 3 * s
        m[:, c:c+3] *= factor
    return m


def _safe_variance(x):
    v = float(np.nanvar(np.asarray(x, dtype=float)))
    return max(v, 1e-12)


def wavelet_denoise_1d(x, wavelet="db4", level=0, threshold_scale=1.0):
    """Apply universal soft-threshold wavelet denoising to a 1D signal."""
    if not PYWT_DISPONIBLE:
        raise RuntimeError("PyWavelets is not available.")
    x = np.asarray(x, dtype=float)
    if len(x) < 16:
        return x.copy()

    wav = pywt.Wavelet(wavelet)
    max_level = pywt.dwt_max_level(len(x), wav.dec_len)
    if max_level <= 0:
        return x.copy()

    use_level = max_level if int(level) <= 0 else min(int(level), max_level)
    coeffs = pywt.wavedec(x, wav, level=use_level, mode="symmetric")

    if len(coeffs) < 2 or len(coeffs[-1]) == 0:
        return x.copy()

    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    sigma = max(float(sigma), 1e-12)
    threshold = float(threshold_scale) * sigma * np.sqrt(2.0 * np.log(max(len(x), 2)))

    out = [coeffs[0]]
    out.extend(pywt.threshold(c, threshold, mode="soft") for c in coeffs[1:])
    rec = pywt.waverec(out, wav, mode="symmetric")
    return np.asarray(rec[:len(x)], dtype=float)


def savgol_denoise_1d(x, window=11, polyorder=3):
    x = np.asarray(x, dtype=float)
    if len(x) < 5:
        return x.copy()

    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    if w > len(x):
        w = len(x) if len(x) % 2 == 1 else len(x) - 1
    if w < 3:
        return x.copy()

    p = max(1, min(int(polyorder), w - 1))
    return savgol_filter(x, window_length=w, polyorder=p, mode="interp")


def kalman_filter_1d(x, q_factor=1e-4, r_factor=5e-2):
    """Scalar random-walk Kalman filter with Q and R scaled by channel variance."""
    z = np.asarray(x, dtype=float)
    if len(z) < 2:
        return z.copy()

    var = _safe_variance(z)
    q = max(var * float(q_factor), 1e-15)
    r = max(var * float(r_factor), 1e-15)

    out = np.empty_like(z)
    xhat = float(z[0])
    p = var
    out[0] = xhat

    for k in range(1, len(z)):
        # Predict
        xpred = xhat
        ppred = p + q

        # Update
        gain = ppred / (ppred + r)
        xhat = xpred + gain * (float(z[k]) - xpred)
        p = max((1.0 - gain) * ppred, 1e-15)
        out[k] = xhat

    return out


def mckf_filter_1d(
    x,
    q_factor=1e-4,
    r_factor=5e-2,
    sigma_factor=2.0,
    iterations=3,
):
    """
    Robust 1D Maximum Correntropy Kalman Filter (MCKF) using a Gaussian kernel.
    Large innovations receive lower correntropy weights, inflating effective R
    and attenuating impulsive spikes.
    """
    z = np.asarray(x, dtype=float)
    if len(z) < 2:
        return z.copy()

    var = _safe_variance(z)
    std = np.sqrt(var)
    q = max(var * float(q_factor), 1e-15)
    r0 = max(var * float(r_factor), 1e-15)
    sigma = max(float(sigma_factor) * std, 1e-12)
    niter = max(1, int(iterations))

    out = np.empty_like(z)
    xhat = float(z[0])
    p = var
    out[0] = xhat

    for k in range(1, len(z)):
        xpred = xhat
        ppred = p + q
        xiter = xpred
        gain = ppred / (ppred + r0)
        r_eff = r0

        for _ in range(niter):
            residual = float(z[k]) - xiter
            weight = np.exp(-0.5 * (residual / sigma) ** 2)
            weight = max(float(weight), 1e-6)

            # Lower correntropy weight increases effective measurement noise variance.
            r_eff = r0 / weight
            gain = ppred / (ppred + r_eff)
            xnew = xpred + gain * (float(z[k]) - xpred)

            if abs(xnew - xiter) <= 1e-12 * max(1.0, abs(xiter)):
                xiter = xnew
                break
            xiter = xnew

        xhat = xiter
        p = max((1.0 - gain) * ppred, 1e-15)
        out[k] = xhat

    return out


def butterworth_bandpass_1d(x, fs, fmin, fmax, order=3):
    x = np.asarray(x, dtype=float)
    nyq = fs / 2.0
    hi = min(float(fmax), nyq * 0.95)
    lo = max(0.001, float(fmin))
    if hi <= lo:
        return x.copy()

    b, a = butter(int(order), [lo / nyq, hi / nyq], btype="bandpass")
    if len(x) <= 3 * max(len(a), len(b)):
        return x.copy()
    return filtfilt(b, a, x)


def resumen_filtros(cfg):
    activos = []
    if cfg.usar_detrend:
        activos.append("Detrend")
    if cfg.usar_wavelet:
        activos.append(f"Wavelet({cfg.wavelet_name})")
    if cfg.usar_savgol:
        activos.append("Savitzky-Golay")
    if cfg.usar_kalman:
        activos.append("Kalman")
    if cfg.usar_mckf:
        activos.append("MCKF")
    if cfg.usar_butterworth:
        activos.append(f"Butterworth(order={cfg.butter_order})")
    return " + ".join(activos) if activos else "No optional filters (centering only)"


def filtrar_senal(x, fs, cfg):
    """Apply active signal filters in the fixed processing sequence."""
    y = np.asarray(x, dtype=float).copy()

    if cfg.usar_detrend:
        y = detrend(y, type="linear")

    if cfg.usar_wavelet:
        y = wavelet_denoise_1d(
            y,
            wavelet=cfg.wavelet_name,
            level=cfg.wavelet_level,
            threshold_scale=cfg.wavelet_threshold_scale,
        )

    if cfg.usar_savgol:
        y = savgol_denoise_1d(
            y,
            window=cfg.savgol_window,
            polyorder=cfg.savgol_polyorder,
        )

    if cfg.usar_kalman:
        y = kalman_filter_1d(
            y,
            q_factor=cfg.kalman_q_factor,
            r_factor=cfg.kalman_r_factor,
        )

    if cfg.usar_mckf:
        y = mckf_filter_1d(
            y,
            q_factor=cfg.mckf_q_factor,
            r_factor=cfg.mckf_r_factor,
            sigma_factor=cfg.mckf_sigma_factor,
            iterations=cfg.mckf_iterations,
        )

    if cfg.usar_butterworth:
        y = butterworth_bandpass_1d(
            y,
            fs,
            cfg.fmin,
            cfg.fmax,
            cfg.butter_order,
        )

    # Final zero-mean centering, kept even when all optional filters are off.
    return y - np.mean(y)


def preparar_matriz_oma(matriz, fs, cfg):
    y = np.asarray(matriz, dtype=float).copy()
    for j in range(y.shape[1]):
        y[:, j] = filtrar_senal(y[:, j], fs, cfg)
    y -= np.mean(y, axis=0)
    return y


def decimar_matriz_oma(y, fs, factor=1, fmax=20.0):
    """Apply zero-phase anti-aliased decimation to a multichannel matrix."""
    q = int(factor)
    if q <= 1:
        return np.asarray(y, dtype=float), float(fs)
    fs_new = float(fs) / q
    if fs_new <= 2.2 * float(fmax):
        raise ValueError(
            f"Decimation factor {q} yields fs={fs_new:.2f} Hz, too close to Nyquist for fmax={fmax} Hz."
        )
    y_dec = decimate(np.asarray(y, dtype=float), q=q, ftype="iir", axis=0, zero_phase=True)
    y_dec -= np.mean(y_dec, axis=0, keepdims=True)
    return y_dec, fs_new


def corregir_orientacion_sensores(y_local, activar=True, swap_sensors=None, inplace=False):
    """
    Converts each local sensor triplet [X,Y,Z] into corrected structural [X,Y,Z].
    By default corrected Y=local Y and corrected Z=local Z. For sensors listed
    in swap_sensors, corrected Y=local Z and corrected Z=local Y.

    ``inplace=True`` is reserved for internal performance paths where the
    caller has finished using ``y_local``.  It avoids one full N×channels copy
    and therefore does not alter the numerical values or orientation rule.
    """
    arr = np.asarray(y_local)
    if arr.ndim != 2 or arr.shape[1] % 3 != 0:
        raise ValueError("Physical orientation correction requires 3 channels per sensor.")

    if not activar:
        return arr if inplace else arr.copy()

    n_sensors = arr.shape[1] // 3
    swap = set(swap_sensors or [])

    if inplace:
        y_real = arr
        for s in range(1, n_sensors + 1):
            if s not in swap:
                continue
            base = 3 * (s - 1)
            tmp = y_real[:, base + 1].copy()
            y_real[:, base + 1] = y_real[:, base + 2]
            y_real[:, base + 2] = tmp
        return y_real

    y_real = np.empty_like(arr)
    for s in range(1, n_sensors + 1):
        base = 3 * (s - 1)
        y_real[:, base + 0] = arr[:, base + 0]  # Existing channel X; physical meaning is configurable
        if s in swap:
            y_real[:, base + 1] = arr[:, base + 2]  # corrected Y <- local Z
            y_real[:, base + 2] = arr[:, base + 1]  # corrected Z <- local Y
        else:
            y_real[:, base + 1] = arr[:, base + 1]  # corrected Y <- local Y
            y_real[:, base + 2] = arr[:, base + 2]  # corrected Z <- local Z
    return y_real


def nombres_canales(num_sensors=5):
    nombres = []
    for s in range(1, int(num_sensors)+1):
        nombres += [f"S{s}_X", f"S{s}_Y", f"S{s}_Z"]
    return nombres


def mac(phi1, phi2):
    a = np.asarray(phi1, dtype=complex).ravel()
    b = np.asarray(phi2, dtype=complex).ravel()
    if not components.same_support(a, b):
        return np.nan
    keep = np.isfinite(a)
    a, b = a[keep], b[keep]
    den = np.vdot(a, a).real * np.vdot(b, b).real
    return float(abs(np.vdot(a, b))**2 / den) if den > 1e-20 else 0.0


def rotar_modo_real(phi):
    v = np.asarray(phi, dtype=complex).copy()
    if np.all(np.abs(v) < 1e-20):
        return np.real(v)
    x, y = np.real(v), np.imag(v)
    theta = 0.5 * np.arctan2(
        2.0 * np.sum(x * y),
        np.sum(x * x - y * y) + 1e-20,
    )
    v = v * np.exp(-1j * theta)
    vr = np.real(v)
    if np.max(np.abs(vr)) > 0:
        vr /= np.max(np.abs(vr))
    return vr


# WELCH / FDD

def obtener_welch(y, fs, nombres, cfg):
    filas = []
    nperseg = min(4096, len(y))
    noverlap = nperseg // 2

    for j in range(y.shape[1]):
        f, pxx = welch(
            y[:, j], fs=fs, window="hann",
            nperseg=nperseg, noverlap=noverlap
        )
        mask = (f >= cfg.fmin) & (f <= min(cfg.fmax, fs / 2 - 0.1))
        f2, p2 = f[mask], pxx[mask]
        if not len(f2):
            continue

        prom = max(np.max(p2) * 0.05, 1e-30)
        if len(f2) > 1:
            df = f2[1] - f2[0]
            dist = max(2, int(0.10 / max(df, 1e-12)))
        else:
            dist = 2

        peaks, _ = find_peaks(p2, prominence=prom, distance=dist)
        if len(peaks) == 0:
            peaks = np.array([int(np.argmax(p2))])

        peaks = peaks[np.argsort(p2[peaks])[::-1]][:5]
        for rank, p in enumerate(peaks, start=1):
            filas.append({
                "Canal": nombres[j],
                "Pico_rank": rank,
                "Frecuencia_Welch_Hz": float(f2[p]),
                "PSD": float(p2[p]),
            })

    return pd.DataFrame(filas)


def obtener_fdd_svd(y, fs, cfg):
    n_ch = y.shape[1]
    n_sv = min(cfg.fdd_n_singulares, n_ch)
    nperseg = min(4096, len(y))
    noverlap = nperseg // 2

    f_ref, _ = welch(
        y[:, 0], fs=fs, window="hann",
        nperseg=nperseg, noverlap=noverlap
    )
    mask = (f_ref >= cfg.fmin) & (f_ref <= min(cfg.fmax, fs / 2 - 0.1))
    freqs = f_ref[mask]
    if len(freqs) == 0:
        return pd.DataFrame(), pd.DataFrame()

    G = np.zeros((len(freqs), n_ch, n_ch), dtype=complex)

    for i in range(n_ch):
        for j in range(i, n_ch):
            f, Pij = csd(
                y[:, i], y[:, j],
                fs=fs, window="hann",
                nperseg=nperseg, noverlap=noverlap
            )
            Pij = Pij[mask]
            G[:, i, j] = Pij
            if i != j:
                G[:, j, i] = np.conj(Pij)

    sv = np.zeros((len(freqs), n_sv))
    vectors = []
    for k in range(len(freqs)):
        U, S, _ = svd(G[k], full_matrices=False)
        sv[k, : ] = np.real(S[:n_sv])
        vectors.append(U[:, :n_sv])

    df_curvas = pd.DataFrame({"Frecuencia_Hz": freqs})
    for r in range(n_sv):
        df_curvas[f"SV{r+1}"] = sv[:, r]

    filas = []
    if len(freqs) > 1:
        dfreq = freqs[1] - freqs[0]
        distancia = max(
            2,
            int(cfg.fdd_min_separacion_hz / max(dfreq, 1e-12))
        )
    else:
        distancia = 2

    for r in range(n_sv):
        serie = sv[:, r]
        if np.max(serie) <= 0:
            continue
        prom = np.max(serie) * cfg.fdd_prominence_factor
        peaks, _ = find_peaks(
            serie, prominence=prom, distance=distancia
        )
        for p in peaks:
            filas.append({
                "Valor_singular": f"SV{r+1}",
                "Frecuencia_FDD_Hz": float(freqs[p]),
                "PSD_singular": float(serie[p]),
                "Periodo_s": float(1.0 / freqs[p]) if freqs[p] > 0 else np.nan,
            })

    df_peaks = pd.DataFrame(filas)
    if len(df_peaks):
        df_peaks = df_peaks.sort_values(
            ["Frecuencia_FDD_Hz", "Valor_singular"], ascending=[True, True]
        ).reset_index(drop=True)
        df_peaks.insert(0, "FDD_Mode", np.arange(1, len(df_peaks) + 1))

    return df_curvas, df_peaks


# SSI-COV

def covarianzas_salida(y, max_lag):
    y = np.asarray(y, dtype=float)
    y = y - np.mean(y, axis=0)
    N, l = y.shape
    Rs = []
    for k in range(max_lag + 1):
        if N - k <= 1:
            Rs.append(np.zeros((l, l)))
        else:
            Rs.append((y[k:].T @ y[:N-k]) / (N-k))
    return Rs


def preparar_ssicov(y, br):
    """Precompute the block covariance matrix SVD for Covariance-Driven SSI (SSI-COV)."""
    y = np.asarray(y, dtype=float)
    n_ch = y.shape[1]
    max_lag = 2 * br + 1
    R = covarianzas_salida(y, max_lag)

    # Block Hankel matrix of output covariances
    T = np.zeros((br * n_ch, br * n_ch), dtype=float)
    for i in range(br):
        for j in range(br):
            lag = i + j + 1
            T[
                i*n_ch:(i+1)*n_ch,
                j*n_ch:(j+1)*n_ch
            ] = R[lag]

    U, S, Vh = svd(T, full_matrices=False)
    del Vh, T, R
    return {"U": U, "S": S, "n_ch": n_ch, "br": br}


def extraer_ssicov_desde_svd(precomp, fs, order, cfg):
    U = precomp["U"]
    S = precomp["S"]
    n_ch = precomp["n_ch"]

    order = int(min(order, len(S), U.shape[1]))
    if order < 2:
        return np.array([]), np.array([]), np.empty((n_ch, 0), complex)

    Obs = U[:, :order] @ np.diag(np.sqrt(np.maximum(S[:order], 0)))
    C = Obs[:n_ch, : ]

    O_up = Obs[:-n_ch, : ]
    O_down = Obs[n_ch:, : ]
    A = pinv(O_up) @ O_down

    eigvals, eigvecs = eig(A)
    with np.errstate(divide="ignore", invalid="ignore"):
        poles = np.log(eigvals) * fs

    wn = np.abs(poles)
    freq = wn / (2.0 * np.pi)
    damping = np.where(wn > 0, -np.real(poles) / wn, np.nan)
    modes = C @ eigvecs

    # Keep positive-frequency branch only to avoid conjugate duplicates.
    valid = (
        np.isfinite(freq) &
        np.isfinite(damping) &
        (np.imag(poles) > 0) &
        (freq >= cfg.fmin) &
        (freq <= min(cfg.fmax, fs/2 - 0.1)) &
        (damping >= cfg.damping_min) &
        (damping <= cfg.damping_max)
    )

    return freq[valid], damping[valid], modes[:, valid]


def construir_estabilizacion(y, fs, cfg):
    precomp = preparar_ssicov(y, cfg.br)
    max_order = min(cfg.ordmax, len(precomp["S"]) - 1)

    filas = []
    vectores = []

    prev_f = None
    prev_d = None
    prev_m = None

    for order in range(cfg.ordmin, max_order + 1, 2):
        try:
            f, d, m = extraer_ssicov_desde_svd(
                precomp, fs, order, cfg
            )
        except Exception:
            continue

        for i in range(len(f)):
            stable = False
            mac_val = 0.0
            df_rel = np.nan
            dd_rel = np.nan

            if prev_f is not None and len(prev_f):
                k = int(np.argmin(np.abs(prev_f - f[i])))
                df_rel = abs(prev_f[k] - f[i]) / max(f[i], 1e-12)
                dd_rel = abs(prev_d[k] - d[i]) / max(abs(d[i]), 1e-6)
                mac_val = mac(prev_m[:, k], m[:, i])

                stable = (
                    df_rel <= cfg.eps_freq and
                    dd_rel <= cfg.eps_damp and
                    mac_val >= cfg.mac_estable
                )

            filas.append({
                "Orden": int(order),
                "Frecuencia_Hz": float(f[i]),
                "Amortiguamiento_%": float(d[i] * 100.0),
                "MAC": float(mac_val),
                "Delta_f_rel": float(df_rel) if np.isfinite(df_rel) else np.nan,
                "Delta_damp_rel": float(dd_rel) if np.isfinite(dd_rel) else np.nan,
                "Estable": bool(stable),
                "_vector_idx": len(vectores),
            })
            vectores.append(m[:, i].copy())

        prev_f, prev_d, prev_m = f, d, m

    return pd.DataFrame(filas), vectores


# SSI-DATA (OUTPUT-ONLY / PROJECTION-BASED)

def preparar_ssidata(y, br, max_columns=4000):
    """Precompute output-only Data-Driven SSI (SSI-DATA) via block QR orthogonal projection."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 2:
        raise ValueError("SSI-DATA requires a 2D samples x channels matrix.")

    y = y - np.mean(y, axis=0, keepdims=True)
    n_samples, n_ch = y.shape
    br = int(br)
    if br < 2:
        raise ValueError("SSI-DATA block rows (br) must be >= 2.")

    n_possible = n_samples - 2 * br + 1
    if n_possible < max(20, 2 * n_ch):
        raise ValueError(
            f"Insufficient samples for SSI-DATA: N={n_samples}, br={br}."
        )

    n_cols = min(int(max_columns), int(n_possible))
    if n_cols < n_possible:
        starts = np.linspace(0, n_possible - 1, n_cols, dtype=int)
        starts = np.unique(starts)
    else:
        starts = np.arange(n_possible, dtype=int)
    n_cols = len(starts)

    rows = br * n_ch

    # Base ortonormal QR de bloques pasados
    Yp = np.empty((rows, n_cols), dtype=float)
    for k in range(br):
        sl = slice(k*n_ch, (k+1)*n_ch)
        Yp[sl, : ] = y[starts + k, : ].T
    Yp -= np.mean(Yp, axis=1, keepdims=True)
    Q, _Rqr = np.linalg.qr(Yp.T, mode="reduced")
    del Yp, _Rqr

    # Project future blocks onto Q without keeping the full Yf matrix in RAM
    projected_compact = np.empty((rows, Q.shape[1]), dtype=float)
    for k in range(br):
        sl = slice(k*n_ch, (k+1)*n_ch)
        block = y[starts + br + k, : ].T.astype(float, copy=False)
        block = block - np.mean(block, axis=1, keepdims=True)
        projected_compact[sl, : ] = block @ Q
        del block
    del Q, y, starts

    U, S, Vh = svd(projected_compact, full_matrices=False)
    del Vh, projected_compact
    return {
        "U": U, "S": S,
        "n_ch": n_ch, "br": br, "n_columns": n_cols,
    }


def extraer_ssidata_desde_svd(precomp, fs, order, cfg):
    U = precomp["U"]
    S = precomp["S"]
    n_ch = precomp["n_ch"]

    order = int(min(order, len(S), U.shape[1]))
    if order < 2:
        return np.array([]), np.array([]), np.empty((n_ch, 0), complex)

    Obs = U[:, :order] @ np.diag(np.sqrt(np.maximum(S[:order], 0)))
    C = Obs[:n_ch, : ]
    O_up = Obs[:-n_ch, : ]
    O_down = Obs[n_ch:, : ]
    A = pinv(O_up) @ O_down

    eigvals, eigvecs = eig(A)
    with np.errstate(divide="ignore", invalid="ignore"):
        poles = np.log(eigvals) * fs

    wn = np.abs(poles)
    freq = wn / (2.0 * np.pi)
    damping = np.where(wn > 0, -np.real(poles) / wn, np.nan)
    modes = C @ eigvecs

    valid = (
        np.isfinite(freq) & np.isfinite(damping) &
        (np.imag(poles) > 0) &
        (freq >= cfg.fmin) &
        (freq <= min(cfg.fmax, fs/2 - 0.1)) &
        (damping >= cfg.damping_min) &
        (damping <= cfg.damping_max)
    )
    return freq[valid], damping[valid], modes[:, valid]


def construir_estabilizacion_ssidata(y, fs, cfg):
    precomp = preparar_ssidata(
        y,
        getattr(cfg, "ssi_data_br", cfg.br),
        getattr(cfg, "ssi_data_max_columns", 4000),
    )
    max_order = min(cfg.ordmax, len(precomp["S"]) - 1)

    filas = []
    vectores = []
    prev_f = prev_d = prev_m = None

    for order in range(cfg.ordmin, max_order + 1, 2):
        try:
            f, d, m = extraer_ssidata_desde_svd(precomp, fs, order, cfg)
        except Exception:
            continue

        for i in range(len(f)):
            stable = False
            mac_val = 0.0
            df_rel = np.nan
            dd_rel = np.nan
            if prev_f is not None and len(prev_f):
                k = int(np.argmin(np.abs(prev_f - f[i])))
                df_rel = abs(prev_f[k] - f[i]) / max(f[i], 1e-12)
                dd_rel = abs(prev_d[k] - d[i]) / max(abs(d[i]), 1e-6)
                mac_val = mac(prev_m[:, k], m[:, i])
                stable = (
                    df_rel <= cfg.eps_freq and
                    dd_rel <= getattr(cfg, "ssi_data_eps_damp", cfg.eps_damp) and
                    mac_val >= cfg.mac_estable
                )

            filas.append({
                "Orden": int(order),
                "Frecuencia_Hz": float(f[i]),
                "Amortiguamiento_%": float(d[i]*100.0),
                "MAC": float(mac_val),
                "Delta_f_rel": float(df_rel) if np.isfinite(df_rel) else np.nan,
                "Delta_damp_rel": float(dd_rel) if np.isfinite(dd_rel) else np.nan,
                "Estable": bool(stable),
                "_vector_idx": len(vectores),
            })
            vectores.append(m[:, i].copy())

        prev_f, prev_d, prev_m = f, d, m

    df = pd.DataFrame(filas)
    if len(df):
        df["SSI_Method"] = "SSI-DATA"
        df["DATA_BlockRows"] = int(precomp["br"])
        df["DATA_Columns"] = int(precomp["n_columns"])
    return df, vectores


def comparar_ssicov_ssidata(
    df_cov, vec_cov, df_data, vec_data,
    freq_tol_pct=2.5, mac_min=0.90,
):
    """Validate SSI-COV modes with SSI-DATA using frequency + MAC.

    The comparison is intentionally *not* a forced nearest-neighbour pairing.
    A pair is eligible only when both criteria are satisfied:
      - symmetric relative frequency difference <= ``freq_tol_pct``
      - MAC(COV, DATA) >= ``mac_min``

    The Hungarian assignment is then applied only among eligible pairs, giving
    a one-to-one validation.  COV modes without an eligible DATA family are
    left unmatched and are reported as ``Not identified`` by the structural
    validation table.
    """
    columns = [
        "SSI_COV_Mode", "SSI_DATA_Mode",
        "SSI_COV_Frequency_Hz", "SSI_DATA_Frequency_Hz",
        "Frequency_Difference_%", "SSI_COV_Damping_%",
        "SSI_DATA_Damping_%", "Damping_Difference_abs_%",
        "MAC_COV_DATA", "Validation_Result",
    ]
    if df_cov is None or df_data is None or len(df_cov) == 0 or len(df_data) == 0:
        return pd.DataFrame(columns=columns)

    from scipy.optimize import linear_sum_assignment
    n1, n2 = len(df_cov), len(df_data)
    BIG = 1e9
    cost = np.full((n1, n2), BIG, dtype=float)
    pair_mac = np.full((n1, n2), np.nan, dtype=float)
    pair_diff = np.full((n1, n2), np.nan, dtype=float)

    freq_tol_pct = max(0.0, float(freq_tol_pct))
    mac_min = min(1.0, max(0.0, float(mac_min)))

    for i in range(n1):
        f1 = float(df_cov.iloc[i]["Frecuencia_Hz"])
        for j in range(n2):
            f2 = float(df_data.iloc[j]["Frecuencia_Hz"])
            dfr = abs(f1-f2) / max(0.5*(abs(f1)+abs(f2)), 1e-12)
            diff_pct = 100.0*dfr
            try:
                m = float(mac(vec_cov[i], vec_data[j]))
            except Exception:
                m = 0.0
            pair_mac[i, j] = m
            pair_diff[i, j] = diff_pct
            if diff_pct <= freq_tol_pct and m >= mac_min:
                # Dimensionless score; lower frequency mismatch and larger MAC
                # are preferred, but neither criterion can be violated.
                fscore = diff_pct / max(freq_tol_pct, 1e-12) if freq_tol_pct > 0 else 0.0
                mscore = 1.0 - m
                cost[i, j] = fscore + mscore

    ri, cj = linear_sum_assignment(cost)
    rows = []
    for i, j in zip(ri, cj):
        if cost[i, j] >= BIG/2:
            continue
        rc = df_cov.iloc[i]
        rd = df_data.iloc[j]
        fc = float(rc["Frecuencia_Hz"])
        fd = float(rd["Frecuencia_Hz"])
        dc = float(rc.get("Amortiguamiento_%", np.nan))
        dd = float(rd.get("Amortiguamiento_%", np.nan))
        rows.append({
            "SSI_COV_Mode": int(rc.get("Modo", i+1)),
            "SSI_DATA_Mode": int(rd.get("Modo", j+1)),
            "SSI_COV_Frequency_Hz": fc,
            "SSI_DATA_Frequency_Hz": fd,
            "Frequency_Difference_%": float(pair_diff[i, j]),
            "SSI_COV_Damping_%": dc,
            "SSI_DATA_Damping_%": dd,
            "Damping_Difference_abs_%": abs(dc-dd) if np.isfinite(dc) and np.isfinite(dd) else np.nan,
            "MAC_COV_DATA": float(pair_mac[i, j]),
            "Validation_Result": "Validated",
        })
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values("SSI_COV_Frequency_Hz").reset_index(drop=True)


def tabla_ssi_data_validacion(df_cov_modos, df_data_modos, df_cov_vs_data=None):
    """Structural-mode-centric SSI-DATA validation table.

    Every SSI-COV mode is retained in its original structural order.  If the
    independent SSI-DATA analysis did not produce an accepted frequency+MAC
    match, DATA fields remain blank and ``Result`` is ``Not identified``.
    Consequently, a higher-frequency DATA cluster is never renumbered as the
    first structural mode merely because lower families were not recovered.
    """
    columns = [
        "Structural_Mode", "COV_Frequency_Hz", "COV_Period_s", "COV_Damping_%",
        "DATA_Original_Mode", "DATA_Frequency_Hz", "DATA_Period_s", "DATA_Damping_%",
        "DATA_Median_MAC", "DATA_Poles", "DATA_Cluster",
        "Frequency_Difference_%", "MAC_COV_DATA", "Result",
    ]
    if df_cov_modos is None or len(df_cov_modos) == 0:
        return pd.DataFrame(columns=columns)

    cov = df_cov_modos.copy()
    cov["Frecuencia_Hz"] = pd.to_numeric(cov["Frecuencia_Hz"], errors="coerce")
    cov = cov[np.isfinite(cov["Frecuencia_Hz"])].sort_values("Frecuencia_Hz").reset_index(drop=True)
    data = df_data_modos.copy() if df_data_modos is not None else pd.DataFrame()
    comp = df_cov_vs_data.copy() if df_cov_vs_data is not None else pd.DataFrame()

    rows = []
    for pos, (_, rc) in enumerate(cov.iterrows(), start=1):
        cov_mode = int(rc.get("Modo", pos)) if pd.notna(rc.get("Modo", pos)) else pos
        fc = float(rc["Frecuencia_Hz"])
        pc = float(rc.get("Periodo_s", 1.0/fc if fc > 0 else np.nan))
        dc = float(rc.get("Amortiguamiento_%", np.nan))

        match = None
        if len(comp) and "SSI_COV_Mode" in comp.columns:
            hit = comp[pd.to_numeric(comp["SSI_COV_Mode"], errors="coerce") == cov_mode]
            if len(hit):
                h = hit.copy()
                h["_d"] = pd.to_numeric(h.get("Frequency_Difference_%"), errors="coerce")
                match = h.sort_values("_d", na_position="last").iloc[0]

        rd = None
        data_mode = np.nan
        if match is not None and pd.notna(match.get("SSI_DATA_Mode", np.nan)):
            data_mode = int(match.get("SSI_DATA_Mode"))
            if len(data) and "Modo" in data.columns:
                dhit = data[pd.to_numeric(data["Modo"], errors="coerce") == data_mode]
                if len(dhit):
                    rd = dhit.iloc[0]

        if match is None:
            rows.append({
                "Structural_Mode": cov_mode,
                "COV_Frequency_Hz": fc,
                "COV_Period_s": pc,
                "COV_Damping_%": dc,
                "DATA_Original_Mode": np.nan,
                "DATA_Frequency_Hz": np.nan,
                "DATA_Period_s": np.nan,
                "DATA_Damping_%": np.nan,
                "DATA_Median_MAC": np.nan,
                "DATA_Poles": np.nan,
                "DATA_Cluster": np.nan,
                "Frequency_Difference_%": np.nan,
                "MAC_COV_DATA": np.nan,
                "Result": "Not identified",
            })
            continue

        fd = float(match.get("SSI_DATA_Frequency_Hz", np.nan))
        pd_ = 1.0/fd if np.isfinite(fd) and fd > 0 else np.nan
        dd = float(match.get("SSI_DATA_Damping_%", np.nan))
        rows.append({
            "Structural_Mode": cov_mode,
            "COV_Frequency_Hz": fc,
            "COV_Period_s": pc,
            "COV_Damping_%": dc,
            "DATA_Original_Mode": data_mode,
            "DATA_Frequency_Hz": fd,
            "DATA_Period_s": float(rd.get("Periodo_s", pd_)) if rd is not None else pd_,
            "DATA_Damping_%": dd,
            "DATA_Median_MAC": float(rd.get("MAC_mediana", np.nan)) if rd is not None else np.nan,
            "DATA_Poles": int(rd.get("Polos", 0)) if rd is not None and pd.notna(rd.get("Polos", np.nan)) else np.nan,
            "DATA_Cluster": int(rd.get("Cluster", -1)) if rd is not None and pd.notna(rd.get("Cluster", np.nan)) else np.nan,
            "Frequency_Difference_%": float(match.get("Frequency_Difference_%", np.nan)),
            "MAC_COV_DATA": float(match.get("MAC_COV_DATA", np.nan)),
            "Result": "Validated",
        })
    return pd.DataFrame(rows, columns=columns)


def tabla_ssi_data_ordenada(df_data_modos, df_cov_vs_data=None):
    """
    Build a publication-friendly SSI-DATA table ordered by ascending frequency.

    DATA_Mode is always reassigned 1..N after frequency sorting so the Results
    table is visually ordered even if DBSCAN cluster labels/original mode IDs
    were created in another order. Original_DATA_Mode is preserved for
    traceability and for matching SSI-COV vs SSI-DATA results.
    """
    columns = [
        "DATA_Mode", "Original_DATA_Mode", "Frequency_Hz", "Period_s",
        "Damping_%", "Median_MAC", "Poles", "Cluster",
        "Matched_COV_Mode", "COV_Frequency_Hz",
        "Frequency_Difference_%", "MAC_COV_DATA",
    ]
    if df_data_modos is None or len(df_data_modos) == 0:
        return pd.DataFrame(columns=columns)

    df = df_data_modos.copy()
    df["Frecuencia_Hz"] = pd.to_numeric(df["Frecuencia_Hz"], errors="coerce")
    df = df[np.isfinite(df["Frecuencia_Hz"])].sort_values("Frecuencia_Hz").reset_index(drop=True)

    comp = df_cov_vs_data.copy() if df_cov_vs_data is not None and len(df_cov_vs_data) else pd.DataFrame()
    if len(comp) and "SSI_DATA_Mode" in comp.columns:
        comp["SSI_DATA_Mode"] = pd.to_numeric(comp["SSI_DATA_Mode"], errors="coerce")

    rows = []
    for rank, (_, r) in enumerate(df.iterrows(), start=1):
        original_mode = r.get("Modo", rank)
        try:
            original_mode = int(original_mode)
        except Exception:
            original_mode = rank

        f = float(r["Frecuencia_Hz"])
        period = r.get("Periodo_s", np.nan)
        try:
            period = float(period)
            if not np.isfinite(period):
                period = 1.0 / f if f > 0 else np.nan
        except Exception:
            period = 1.0 / f if f > 0 else np.nan

        match = None
        if len(comp) and "SSI_DATA_Mode" in comp.columns:
            hit = comp[pd.to_numeric(comp["SSI_DATA_Mode"], errors="coerce") == original_mode]
            if len(hit):
                # If duplicates somehow exist, retain the smallest frequency mismatch.
                if "Frequency_Difference_%" in hit.columns:
                    h = hit.copy()
                    h["_d"] = pd.to_numeric(h["Frequency_Difference_%"], errors="coerce")
                    h = h.sort_values("_d", na_position="last")
                    match = h.iloc[0]
                else:
                    match = hit.iloc[0]

        rows.append({
            "DATA_Mode": rank,
            "Original_DATA_Mode": original_mode,
            "Frequency_Hz": f,
            "Period_s": period,
            "Damping_%": float(r.get("Amortiguamiento_%", np.nan)),
            "Median_MAC": float(r.get("MAC_mediana", np.nan)),
            "Poles": int(r.get("Polos", 0)) if pd.notna(r.get("Polos", 0)) else 0,
            "Cluster": int(r.get("Cluster", -1)) if pd.notna(r.get("Cluster", -1)) else -1,
            "Matched_COV_Mode": (
                int(match.get("SSI_COV_Mode"))
                if match is not None and pd.notna(match.get("SSI_COV_Mode", np.nan))
                else np.nan
            ),
            "COV_Frequency_Hz": (
                float(match.get("SSI_COV_Frequency_Hz"))
                if match is not None and pd.notna(match.get("SSI_COV_Frequency_Hz", np.nan))
                else np.nan
            ),
            "Frequency_Difference_%": (
                float(match.get("Frequency_Difference_%"))
                if match is not None and pd.notna(match.get("Frequency_Difference_%", np.nan))
                else np.nan
            ),
            "MAC_COV_DATA": (
                float(match.get("MAC_COV_DATA"))
                if match is not None and pd.notna(match.get("MAC_COV_DATA", np.nan))
                else np.nan
            ),
        })

    return pd.DataFrame(rows, columns=columns)

# DBSCAN AND MODAL CLUSTERING

def agrupar_polos_estables(df_polos, vectores, cfg):
    if df_polos is None or len(df_polos) == 0:
        return pd.DataFrame(), pd.DataFrame(), []

    metodo = str(getattr(cfg, "cluster_method", "DBSCAN")).upper()
    min_cluster_poles = (
        max(2, int(getattr(cfg, "hdbscan_min_cluster_size", 3)))
        if metodo == "HDBSCAN"
        else int(cfg.dbscan_min_samples)
    )

    st = df_polos[df_polos["Estable"] == True].copy().reset_index(drop=True)
    if len(st) < min_cluster_poles:
        st["Cluster"] = -1
        return st, pd.DataFrame(), []

    n = len(st)
    D = np.zeros((n, n), dtype=float)

    vecs = [
        vectores[int(idx)]
        for idx in st["_vector_idx"].to_numpy()
    ]

    freqs = st["Frecuencia_Hz"].to_numpy(float)

    for i in range(n):
        for j in range(i+1, n):
            d_f = abs(freqs[i] - freqs[j]) / max(
                0.5*(freqs[i] + freqs[j]), 1e-12
            )
            d_mac = 1.0 - mac(vecs[i], vecs[j])
            dij = math.sqrt(
                cfg.dbscan_peso_frecuencia * d_f*d_f +
                cfg.dbscan_peso_mac * d_mac*d_mac
            )
            D[i, j] = dij
            D[j, i] = dij

    if metodo == "HDBSCAN":
        if not HDBSCAN_DISPONIBLE:
            raise RuntimeError(
                "HDBSCAN is not available in this scikit-learn installation. "
                "Update the dependencies and try again."
            )
        clusterer = HDBSCAN(
            min_cluster_size=max(2, int(getattr(cfg, "hdbscan_min_cluster_size", 3))),
            min_samples=max(1, int(getattr(cfg, "hdbscan_min_samples", 3))),
            cluster_selection_epsilon=float(
                getattr(cfg, "hdbscan_cluster_selection_epsilon", 0.0)
            ),
            metric="precomputed",
            allow_single_cluster=False,
        )
        labels = clusterer.fit_predict(D)
    else:
        labels = DBSCAN(
            eps=cfg.dbscan_eps_local,
            min_samples=cfg.dbscan_min_samples,
            metric="precomputed"
        ).fit_predict(D)

    st["Metodo_cluster"] = metodo
    st["Cluster"] = labels

    modos = []
    vectores_modo = []

    for cl in sorted(set(labels)):
        if cl < 0:
            continue
        g = st[st["Cluster"] == cl].copy()
        if len(g) < min_cluster_poles:
            continue

        idxs = list(g.index)
        # Representative pole with highest mean MAC against cluster members
        scores = []
        for local_i, gi in enumerate(idxs):
            vi = vecs[gi]
            vals = []
            for gj in idxs:
                if gj != gi:
                    vals.append(mac(vi, vecs[gj]))
            scores.append(np.mean(vals) if vals else 1.0)

        best_local = int(np.argmax(scores))
        best_global_index = idxs[best_local]
        phi = rotar_modo_real(vecs[best_global_index])

        f_med = float(np.median(g["Frecuencia_Hz"]))
        damp_med = float(np.median(g["Amortiguamiento_%"]))
        mac_med = float(np.median(g["MAC"]))
        f_std = float(np.std(g["Frecuencia_Hz"]))

        modos.append({
            "Modo": len(modos) + 1,
            "Cluster": int(cl),
            "Frecuencia_Hz": f_med,
            "Periodo_s": 1.0/f_med if f_med > 0 else np.nan,
            "Amortiguamiento_%": damp_med,
            "MAC_mediana": mac_med,
            "Polos": int(len(g)),
            "Std_f_Hz": f_std,
        })
        vectores_modo.append(phi)

    df_modos = pd.DataFrame(modos)
    if len(df_modos):
        orden = np.argsort(df_modos["Frecuencia_Hz"].to_numpy())
        df_modos = df_modos.iloc[orden].reset_index(drop=True)
        vectores_modo = [vectores_modo[i] for i in orden]
        df_modos["Modo"] = np.arange(1, len(df_modos)+1)

    return st, df_modos, vectores_modo


def comparar_fdd_ssi(df_fdd, df_modos):
    if df_fdd is None or len(df_fdd) == 0:
        return pd.DataFrame()
    filas = []
    for _, r in df_fdd.iterrows():
        f_fdd = float(r["Frecuencia_FDD_Hz"])
        if df_modos is not None and len(df_modos):
            k = (df_modos["Frecuencia_Hz"] - f_fdd).abs().idxmin()
            f_ssi = float(df_modos.loc[k, "Frecuencia_Hz"])
            dif = abs(f_ssi - f_fdd) / max(f_fdd, 1e-12) * 100
            modo = int(df_modos.loc[k, "Modo"])
        else:
            f_ssi, dif, modo = np.nan, np.nan, np.nan
        filas.append({
            "Frecuencia_FDD_Hz": f_fdd,
            "Valor_singular": r.get("Valor_singular", ""),
            "Modo_SSI": modo,
            "Frecuencia_SSI_Hz": f_ssi,
            "Diferencia_%": dif,
        })
    return pd.DataFrame(filas)


# EXPORT

def formato_excel(path):
    from excel_formatting import format_workbook
    format_workbook(path)


def tabla_config(cfg):
    data = []
    for k, v in asdict(cfg).items():
        data.append({"Parametro": k, "Valor": v})
    return pd.DataFrame(data)


def guardar_figura_articulo(fig, filename, **unused_screen_options):
    """Automatic outputs use the same print profile as the desktop export menu."""
    from types import SimpleNamespace
    from plot_export import export_article_figure
    target = Path(filename)
    panel = SimpleNamespace(fig=fig)
    for extension in ('.png', '.pdf', '.svg'):
        export_article_figure(panel, target.with_suffix(extension), width_mm=170, height_mm=100, dpi=600)


def tabla_direcciones(cfg):
    return pd.DataFrame(components.metadata(cfg))


def tabla_calibracion(cfg):
    n = cfg.num_sensors
    return pd.DataFrame({
        "Sensor": [f"S{i}" for i in range(1, n + 1)],
        "Factor_calibracion": cfg.sensibilidades(),
        "Formula": ["a_calibrada = a_medida * factor"] * n,
        "Nota": ["1.000 = sin corrección"] * n,
    })


def tabla_formas_modales_xyz(vectores, df_modos):
    """Return mode shapes as a long table with columns: Mode, Frequency_Hz, Sensor, X, Y, Z."""
    rows = []
    if not vectores:
        return pd.DataFrame(columns=["Mode", "Frequency_Hz", "Sensor", "X", "Y", "Z"])

    for k, phi in enumerate(vectores):
        v = np.asarray(phi, dtype=float).reshape(-1)
        n_sensors = len(v) // 3
        freq = np.nan
        if df_modos is not None and len(df_modos) > k:
            try:
                freq = float(df_modos.iloc[k]["Frecuencia_Hz"])
            except Exception:
                pass
        for s in range(n_sensors):
            base = 3 * s
            rows.append({
                "Mode": k + 1,
                "Frequency_Hz": freq,
                "Sensor": f"S{s+1}",
                "X": float(v[base + 0]),
                "Y": float(v[base + 1]),
                "Z": float(v[base + 2]),
            })
    return pd.DataFrame(rows)


def _close_automatic_figures(function):
    """Release only figures created by the automatic exporter, including errors."""
    from functools import wraps
    @wraps(function)
    def guarded(*args, **kwargs):
        existing = set(plt.get_fignums())
        try:
            return function(*args, **kwargs)
        finally:
            for number in set(plt.get_fignums()) - existing:
                plt.close(number)
            liberar_memoria_temporal()
    return guarded


def signal_display_indices(values, max_points=20000):
    """Keep chronological minima/maxima per display bin, without editing signals."""
    values = np.asarray(values).reshape(-1)
    count = len(values)
    if count <= max_points:
        return np.arange(count)
    bins = max(1, (int(max_points) - 2) // 2)
    width = int(math.ceil(count / bins))
    complete = count // width
    blocks = values[:complete * width].reshape(complete, width)
    starts = np.arange(complete) * width
    indices = np.concatenate((starts + np.argmin(blocks, axis=1),
                              starts + np.argmax(blocks, axis=1), [0, count - 1]))
    tail = values[complete * width: ]
    if len(tail):
        indices = np.concatenate((indices, [complete * width + int(np.argmin(tail)),
                                            complete * width + int(np.argmax(tail))]))
    return np.unique(indices)


@_close_automatic_figures
def guardar_graficas(carpeta, t, y, fs, df_welch, df_fdd, df_polos, df_modos, vectores, cfg, fdd_peaks=None, record=None):
    os.makedirs(carpeta, exist_ok=True)

    # Plot the channel assigned Vertical; otherwise keep channel X without
    # claiming a physical direction. Numerical processing is unchanged.
    mapping = directions.mapping_from_config(cfg)
    selected = components.normalize(cfg.analysis_components)
    signal_axis = next((axis for axis in selected if mapping[axis] == 'Vertical'), selected[0])
    signal_offset = directions.AXES.index(signal_axis)
    plt.figure(figsize=(12, 6))
    n_sensors = y.shape[1] // 3
    for s in range(n_sensors):
        trace = y[:, 3*s + signal_offset]
        display = signal_display_indices(trace)
        plt.plot(np.asarray(t)[display], trace[display], lw=0.7, label=f"S{s+1}_{signal_axis}")
    plt.xlabel('Time (s)')
    plt.ylabel('Acceleration (m/s²)')
    plt.title(f'Filtered signals · {directions.channel_label(signal_axis, mapping)} · {cfg.axis_direction_status}')
    plt.grid(alpha=0.25)
    plt.legend(ncol=5, fontsize=8)
    plt.tight_layout()
    guardar_figura_articulo(plt.gcf(), os.path.join(carpeta, f"01_SENALES_{signal_axis}.png"))
    plt.close()

    # Welch PSD summary
    plt.figure(figsize=(12, 6))
    nperseg = min(4096, len(y))
    for j in components.indices(cfg):
        f, p = welch(y[:, j], fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg//2)
        mask = (f >= cfg.fmin) & (f <= min(cfg.fmax, fs/2-0.1))
        plt.semilogy(f[mask], p[mask], lw=0.5, alpha=0.55)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("PSD")
    plt.title(f"Welch · {components.label(cfg.analysis_components)} · {len(components.indices(cfg))} channels")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    guardar_figura_articulo(plt.gcf(), os.path.join(carpeta, "02_WELCH_15_CANALES.png"))
    plt.close()

    # FDD
    if df_fdd is not None and len(df_fdd):
        plt.figure(figsize=(12, 6))
        for col in [c for c in df_fdd.columns if c.startswith("SV")]:
            plt.semilogy(df_fdd["Frecuencia_Hz"], df_fdd[col], label=col)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Singular value")
        plt.title(f"FDD · Registro {record}" if record is not None else "FDD")
        plt.xlim(cfg.fmin, cfg.fmax)
        from fdd_labels import label_peaks
        label_peaks(plt.gca(), df_fdd, fdd_peaks)
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        guardar_figura_articulo(plt.gcf(), os.path.join(carpeta, "03_FDD_SVD.png"))
        plt.close()

    # Stabilization diagram
    if df_polos is not None and len(df_polos):
        plt.figure(figsize=(12, 7))
        no = df_polos[df_polos["Estable"] != True]
        st = df_polos[df_polos["Estable"] == True]
        if len(no):
            plt.scatter(no["Frecuencia_Hz"], no["Orden"], s=8, alpha=0.25, label="Unstable")
        if len(st):
            plt.scatter(st["Frecuencia_Hz"], st["Orden"], s=16, label="Stable")
        if df_modos is not None and len(df_modos):
            for _, r in df_modos.iterrows():
                plt.axvline(r["Frecuencia_Hz"], lw=1.0, ls="--")
        plt.xlim(cfg.fmin, cfg.fmax)
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Order")
        plt.title('SSI-COV stabilization diagram')
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        guardar_figura_articulo(plt.gcf(), os.path.join(carpeta, "04_ESTABILIZACION_SSI_COV.png"))
        plt.close()

    # Mode shapes by direction
    if df_modos is not None and len(df_modos) and vectores:
        n_sensors = y.shape[1] // 3
        sensores = np.arange(1, n_sensors + 1)
        for eje, offset, label in [("X", 0, "X"), ("Y", 1, "Y"), ("Z", 2, "Z")]:
            if eje not in components.normalize(cfg.analysis_components):
                continue
            plt.figure(figsize=(10, 6))
            for k, phi in enumerate(vectores):
                vals = np.asarray(phi)[offset::3]
                if len(vals) == len(sensores):
                    plt.plot(
                        sensores, vals, marker="o",
                        label=f"M{k+1}: {df_modos.iloc[k]['Frecuencia_Hz']:.3f} Hz"
                    )
            plt.xticks(sensores)
            plt.xlabel("Sensor")
            plt.ylabel("Normalized modal amplitude")
            plt.title(f"Mode shapes · {directions.channel_label(eje, mapping)} · {cfg.axis_direction_status}")
            plt.grid(alpha=0.25)
            plt.legend(fontsize=8)
            plt.tight_layout()
            guardar_figura_articulo(plt.gcf(), os.path.join(carpeta, f"05_FORMAS_MODALES_{eje}.png"))
            plt.close()


@_close_automatic_figures
def guardar_geometria_3d(carpeta, vectores, df_modos, geometria_path, cfg=None):
    cfg = cfg or Config()
    mapping = directions.mapping_from_config(cfg)
    if components.normalize(cfg.analysis_components) != "XYZ":
        return
    if set(mapping.values()) != set(directions.GLOBAL_OFFSETS):
        return
    if not geometria_path or not os.path.exists(geometria_path):
        return
    try:
        geo = pd.read_csv(geometria_path)
        if not {"Sensor", "X", "Y", "Z"}.issubset(geo.columns):
            return
        n_sensors = len(vectores[0]) // 3 if vectores else 0
        geo = geo.iloc[:n_sensors].copy()
        coords = geo[["X", "Y", "Z"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if np.any(~np.isfinite(coords)):
            return
        if not vectores:
            return

        for k, phi in enumerate(vectores):
            from mpl_toolkits.mplot3d import Axes3D  # noqa
            # Reorder a display copy only, according to user-declared directions.
            disp = directions.global_displacements(phi, mapping)
            scale = 0.15 * max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]), np.ptp(coords[:, 2]), 1.0)
            dnorm = np.max(np.linalg.norm(disp, axis=1))
            if dnorm > 0:
                disp = disp / dnorm * scale
            defo = coords + disp

            fig = plt.figure(figsize=(9, 7))
            ax = fig.add_subplot(111, projection="3d")
            ax.plot(coords[:, 0], coords[:, 1], coords[:, 2], "o--", label="Referencia")
            ax.plot(defo[:, 0], defo[:, 1], defo[:, 2], "o-", label="Mode")
            ax.set_title(f"Mode {k+1} - {df_modos.iloc[k]['Frecuencia_Hz']:.3f} Hz · {cfg.axis_direction_status}")
            ax.set_xlabel("X global · Longitudinal")
            ax.set_ylabel("Y global · Transversal")
            ax.set_zlabel("Z global · Vertical")
            ax.legend()
            fig.tight_layout()
            guardar_figura_articulo(fig, os.path.join(carpeta, f"06_MODO_{k+1}_3D.png"))
            plt.close(fig)
    except Exception:
        pass


# SINGLE-RECORD ANALYSIS

def analizar_grupo(grupo, numero, cfg, logger=None, geometria_path="", stage_callback=None):
    def stage(key, percent, detail=""):
        if stage_callback is not None:
            try:
                stage_callback(key, int(percent), str(detail))
            except Exception:
                pass

    files = [x["path"] for x in grupo["items"]]
    stage("LECTURA", 5, "Reading accelerometer files")
    logprint(logger, f"\n--- GROUP {numero} ---")
    for i, p in enumerate(files, start=1):
        logprint(logger, f"S{i}: {os.path.basename(p)}")

    lista = [leer_txt_acelerometro(p) for p in files]
    stage("SINCRONIZACION", 12, "Sincronizando marcas de tiempo y ventana común")
    t, matriz, fs, inicio, fin = sincronizar_sensores(
        lista, max_seconds=cfg.max_seconds
    )
    del lista
    liberar_memoria_temporal()

    stage("CALIBRACION", 20, f"Matriz sincronizada: {len(t)} muestras × {matriz.shape[1]} canales")

    matriz = aplicar_sensibilidad(matriz, cfg.sensibilidades())
    stage("FILTRADO", 30, f"Filtros activos: {resumen_filtros(cfg)}")

    y_local = preparar_matriz_oma(matriz, fs, cfg)
    del matriz
    liberar_memoria_temporal()
    y = corregir_orientacion_sensores(
        y_local, cfg.corregir_orientacion_real, swap_sensors=cfg.sensores_swap(),
        inplace=True,
    )
    del y_local
    y_full = y
    channel_indices = components.indices(cfg)
    y = components.select(y_full, cfg)
    nombres = [nombres_canales(cfg.num_sensors)[j] for j in channel_indices]
    logprint(logger, f"Analysis components: {components.label(cfg.analysis_components)} | channels={len(channel_indices)}")

    logprint(logger, f"average fs: {fs:.3f} Hz")
    logprint(logger, f"Samples: {len(t)} | channels: {y.shape[1]}")

    stage("WELCH", 40, "Computing Welch PSD")
    df_w = obtener_welch(y, fs, nombres, cfg)

    stage("FDD", 50, "Computing multichannel FDD-SVD")
    df_fdd_curvas, df_fdd_picos = obtener_fdd_svd(y, fs, cfg)

    dec_factor = max(1, int(getattr(cfg, "decimation_factor", 1)))
    if dec_factor > 1:
        y_ssi, fs_ssi = decimar_matriz_oma(y, fs, dec_factor, fmax=cfg.fmax)
        logprint(
            logger,
            f"SSI decimation: factor={dec_factor} | fs_ssi={fs_ssi:.3f} Hz | "
            f"lag_window={2.0 * cfg.br / fs_ssi:.2f} s",
        )
    else:
        y_ssi, fs_ssi = y, fs

    stage("SSI_COV", 62, f"Building SSI-COV stabilization: orders {cfg.ordmin}-{cfg.ordmax}")
    df_polos, vectores_polos = construir_estabilizacion(y_ssi, fs_ssi, cfg)

    df_data_polos = pd.DataFrame()
    vectores_data_polos = []
    if bool(getattr(cfg, "usar_ssi_data", False)):
        stage(
            "SSI_DATA", 70,
            f"Building SSI-DATA projection: block rows {cfg.ssi_data_br}, max columns {cfg.ssi_data_max_columns}"
        )
        df_data_polos, vectores_data_polos = construir_estabilizacion_ssidata(y_ssi, fs_ssi, cfg)
    else:
        stage("SSI_DATA", 70, "SSI-DATA disabled; skipping optional validation")

    stage("CLUSTERING", 76, f"Clustering stable poles with {cfg.cluster_method}")
    df_stable, df_modos, vectores_modo = agrupar_polos_estables(
        df_polos, vectores_polos, cfg
    )

    df_data_stable = pd.DataFrame()
    df_data_modos = pd.DataFrame()
    vectores_data_modo = []
    df_cov_vs_data = pd.DataFrame()
    if bool(getattr(cfg, "usar_ssi_data", False)):
        df_data_stable, df_data_modos, vectores_data_modo = agrupar_polos_estables(
            df_data_polos, vectores_data_polos, cfg
        )
        df_cov_vs_data = comparar_ssicov_ssidata(
            df_modos, vectores_modo, df_data_modos, vectores_data_modo,
            freq_tol_pct=getattr(cfg, "ssi_data_match_freq_pct", 2.5),
            mac_min=getattr(cfg, "ssi_data_match_mac", 0.90),
        )
    df_data_ordered = tabla_ssi_data_validacion(df_modos, df_data_modos, df_cov_vs_data)

    stage("MODOS_MAC", 84, "Validating modes, MAC, FDD, and SSI-COV / SSI-DATA comparison")
    df_comp = comparar_fdd_ssi(df_fdd_picos, df_modos)

    carpeta = os.path.join(cfg.out_dir, f"REGISTRO_{numero:03d}")
    os.makedirs(carpeta, exist_ok=True)

    tabla_tiempo = pd.DataFrame([{
        "Registro": numero,
        "Inicio_comun": datetime.fromtimestamp(inicio),
        "Fin_comun": datetime.fromtimestamp(fin),
        "Duracion_s": float(t[-1] if len(t) else 0.0),
        "fs_Hz": fs,
        "Muestras": len(t),
        "Analysis_components": components.label(cfg.analysis_components),
        "Analysis_channel_count": len(channel_indices),
        "BR": cfg.br,
        "ORDMIN": cfg.ordmin,
        "ORDMAX": cfg.ordmax,
    }])

    tabla_archivos = pd.DataFrame({
        "Sensor": [f"S{i}" for i in range(1, cfg.num_sensors + 1)],
        "Archivo": files,
        "Sensibilidad_factor": cfg.sensibilidades(),
    })

    # Preserve channel positions for reporting; omitted DOFs are not estimated.
    vectores_modo = components.expand_vectors(vectores_modo, cfg)
    vectores_data_modo = components.expand_vectors(vectores_data_modo, cfg)
    # Thesis/report format: ordered modal shapes by mode and sensor, using only X/Y/Z.
    shapes_xyz = tabla_formas_modales_xyz(vectores_modo, df_modos)
    data_shapes_xyz = tabla_formas_modales_xyz(vectores_data_modo, df_data_modos) if len(vectores_data_modo) else pd.DataFrame()

    stage("EXPORTACION", 88, "Generating Excel files, tables, and figures")
    excel = os.path.join(carpeta, f"RESULTS_REGISTRO_{numero:03d}.xlsx")
    with pd.ExcelWriter(excel, engine="openpyxl") as writer:
        tabla_tiempo.to_excel(writer, sheet_name="00_Tiempo", index=False)
        tabla_archivos.to_excel(writer, sheet_name="00_Archivos", index=False)
        tabla_config(cfg).to_excel(writer, sheet_name="00_Configuracion", index=False)
        tabla_direcciones(cfg).to_excel(writer, sheet_name="00_Axis_Directions", index=False)
        tabla_calibracion(cfg).to_excel(writer, sheet_name="00_Calibracion", index=False)
        df_w.to_excel(writer, sheet_name="01_Welch", index=False)
        df_fdd_picos.to_excel(writer, sheet_name="02_FDD_picos", index=False)
        df_fdd_curvas.to_excel(writer, sheet_name="02B_FDD_curvas", index=False)
        df_polos.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="03_SSI_polos", index=False)
        df_stable.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="04_Clusters_IA", index=False)
        df_modos.to_excel(writer, sheet_name="05_Modos", index=False)
        df_comp.to_excel(writer, sheet_name="06_FDD_vs_SSI", index=False)
        if len(shapes_xyz):
            shapes_xyz.to_excel(writer, sheet_name="07_Modal_Shapes_XYZ", index=False)
        if bool(getattr(cfg, "usar_ssi_data", False)):
            df_data_polos.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="08_SSI_DATA_poles", index=False)
            df_data_stable.drop(columns=["_vector_idx"], errors="ignore").to_excel(writer, sheet_name="09_SSI_DATA_clusters", index=False)
            df_data_modos.to_excel(writer, sheet_name="10_SSI_DATA_modes", index=False)
            df_data_ordered.to_excel(writer, sheet_name="10B_SSI_DATA_Validation", index=False)
            df_cov_vs_data.to_excel(writer, sheet_name="11_COV_vs_DATA", index=False)
            if len(data_shapes_xyz):
                data_shapes_xyz.to_excel(writer, sheet_name="12_SSI_DATA_shapes", index=False)

    formato_excel(excel)
    guardar_graficas(
        carpeta, t, y_full, fs, df_w, df_fdd_curvas,
        df_polos, df_modos, vectores_modo, cfg, fdd_peaks=df_fdd_picos, record=numero
    )
    guardar_geometria_3d(carpeta, vectores_modo, df_modos, geometria_path, cfg)

    stage("OMA_COMPLETA", 92, "OMA completed; base results saved")

    return {
        "registro": numero,
        "analysis_components": cfg.analysis_components,
        "analysis_channel_indices": channel_indices,
        "archivos": files,
        "fs": fs,
        "duracion": float(t[-1] if len(t) else 0.0),
        "welch": df_w,
        "fdd": df_fdd_picos,
        # Keep the complete FDD-SVD curves in memory so the GUI can draw
        # them immediately after processing, without falsely reporting that
        # sheet 02B is missing.
        "fdd_curvas": df_fdd_curvas,
        "fdd_vs_ssi": df_comp,
        "polos": df_polos,
        "stable": df_stable,
        "modos": df_modos,
        "formas": vectores_modo,
        "modal_shapes_xyz": shapes_xyz,
        "ssi_data_polos": df_data_polos,
        "ssi_data_stable": df_data_stable,
        "ssi_data_modos": df_data_modos,
        "ssi_data_ordered": df_data_ordered,
        "ssi_data_formas": vectores_data_modo,
        "ssi_data_shapes_xyz": data_shapes_xyz,
        "ssi_cov_vs_data": df_cov_vs_data,
        "excel": excel,
        "performance_profile": "AE_LSTM_MEMORY_SAFE",
    }


# GLOBAL MODAL TRACKING

def agrupar_modos_globales(resultados, cfg):
    """
    Associate modal families across different processed records.

    This routine is separate from the local DBSCAN/HDBSCAN pole clustering.

    Frequency association is configurable:
      RELATIVE -> relative frequency tolerance (%)
      ABSOLUTE -> absolute tolerance (Hz)
      BOTH     -> both limits must be satisfied

    Cross-record MAC is optional. When enabled and mode shapes are available,
    a candidate must also satisfy MAC >= cfg.mac_agrupamiento_global.

    By default, a global family contains at most one mode from each record.
    This prevents two nearby modes from one record from being collapsed into
    the same global family.
    """
    from scipy.optimize import linear_sum_assignment

    def _mac(phi_a, phi_b):
        if phi_a is None or phi_b is None:
            return np.nan
        a = np.asarray(phi_a, dtype=float).reshape(-1)
        b = np.asarray(phi_b, dtype=float).reshape(-1)
        if not components.same_support(a, b):
            return np.nan
        n = min(len(a), len(b))
        if n == 0:
            return np.nan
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
        return float((abs(np.vdot(a, b)) ** 2) / den)

    def _freq_metrics(fa, fb):
        fa = float(fa)
        fb = float(fb)
        abs_diff = abs(fa - fb)
        ref = max((abs(fa) + abs(fb)) / 2.0, 1e-12)
        rel_pct = 100.0 * abs_diff / ref
        return abs_diff, rel_pct

    def _freq_ok(fa, fb):
        abs_diff, rel_pct = _freq_metrics(fa, fb)
        rule = str(cfg.global_frequency_rule).upper()
        if rule == "ABSOLUTE":
            return abs_diff <= float(cfg.tolerancia_agrupamiento_modal_hz)
        if rule == "BOTH":
            return (
                abs_diff <= float(cfg.tolerancia_agrupamiento_modal_hz)
                and rel_pct <= float(cfg.tolerancia_agrupamiento_modal_pct)
            )
        return rel_pct <= float(cfg.tolerancia_agrupamiento_modal_pct)

    # Build record payloads with mode vectors.
    record_payloads = []
    all_rows = []

    for r in sorted(resultados, key=lambda x: int(x.get("registro", 0))):
        df = r.get("modos")
        if df is None or len(df) == 0:
            continue

        df = df.copy().sort_values("Frecuencia_Hz").reset_index(drop=True)
        shapes = r.get("formas") or []
        modes = []

        for pos, row in df.iterrows():
            mode_local = int(row.get("Modo", pos + 1))
            phi = None
            try:
                idx = mode_local - 1
                if 0 <= idx < len(shapes):
                    arr = np.asarray(shapes[idx], dtype=float).reshape(-1)
                    if arr.size and np.any(np.isfinite(arr)):
                        phi = arr
                elif pos < len(shapes):
                    arr = np.asarray(shapes[pos], dtype=float).reshape(-1)
                    if arr.size and np.any(np.isfinite(arr)):
                        phi = arr
            except Exception:
                phi = None

            item = {
                "Registro": int(r.get("registro", 0)),
                "Modo_local": mode_local,
                "Frecuencia_Hz": float(row["Frecuencia_Hz"]),
                "Amortiguamiento_%": float(row.get("Amortiguamiento_%", np.nan)),
                "MAC_mediana": float(row.get("MAC_mediana", np.nan)),
                "Polos": int(row.get("Polos", 0)),
                "_Forma": phi,
            }
            modes.append(item)
            all_rows.append(item.copy())

        record_payloads.append({
            "registro": int(r.get("registro", 0)),
            "modes": modes,
            "fdd": r.get("fdd"),
        })

    todos = pd.DataFrame(all_rows)
    if len(todos) == 0:
        return todos, pd.DataFrame()

    # Families are built record-by-record using a one-to-one assignment.
    families = []

    for rp in record_payloads:
        modes = rp["modes"]

        if not families:
            for m in modes:
                families.append({"members": [m]})
            continue

        if not modes:
            continue

        n_m = len(modes)
        n_f = len(families)
        BIG = 1e9
        cost = np.full((n_m, n_f), BIG, dtype=float)

        for i, m in enumerate(modes):
            for j, fam in enumerate(families):
                members = fam["members"]

                # Cannot-link rule: normally only one mode from each record per family.
                if bool(cfg.un_modo_por_registro_global):
                    if any(x["Registro"] == m["Registro"] for x in members):
                        continue

                fam_freq = float(np.median([x["Frecuencia_Hz"] for x in members]))
                if not _freq_ok(m["Frecuencia_Hz"], fam_freq):
                    continue

                abs_diff, rel_pct = _freq_metrics(m["Frecuencia_Hz"], fam_freq)

                # Cross-record MAC against the existing family.
                mac_vals = []
                if bool(cfg.usar_mac_agrupamiento_global) and m["_Forma"] is not None:
                    for x in members:
                        if x["_Forma"] is None:
                            continue
                        v = _mac(m["_Forma"], x["_Forma"])
                        if np.isfinite(v):
                            mac_vals.append(v)

                family_mac = float(np.median(mac_vals)) if mac_vals else np.nan

                # If shapes are available, enforce the MAC threshold.
                if bool(cfg.usar_mac_agrupamiento_global) and np.isfinite(family_mac):
                    if family_mac < float(cfg.mac_agrupamiento_global):
                        continue

                # Dimensionless matching score.
                if str(cfg.global_frequency_rule).upper() == "ABSOLUTE":
                    den = max(float(cfg.tolerancia_agrupamiento_modal_hz), 1e-12)
                    freq_score = abs_diff / den
                else:
                    den = max(float(cfg.tolerancia_agrupamiento_modal_pct), 1e-12)
                    freq_score = rel_pct / den

                mac_score = 0.0
                if bool(cfg.usar_mac_agrupamiento_global) and np.isfinite(family_mac):
                    mac_score = 1.0 - family_mac

                cost[i, j] = freq_score + mac_score

        # Hungarian assignment gives at most one mode from this record to a family.
        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_modes = set()

        for i, j in zip(row_ind, col_ind):
            if cost[i, j] >= BIG / 2:
                continue
            families[j]["members"].append(modes[i])
            assigned_modes.add(i)

        # Unmatched modes start new global families.
        for i, m in enumerate(modes):
            if i not in assigned_modes:
                families.append({"members": [m]})

    # Sort families by median frequency before assigning global IDs.
    families = sorted(
        families,
        key=lambda fam: float(np.median([x["Frecuencia_Hz"] for x in fam["members"]]))
    )

    # Map each mode to a global family.
    assignment_rows = []
    total_processed_records = len(record_payloads)

    for global_id, fam in enumerate(families, start=1):
        members = fam["members"]
        for m in members:
            row = {k: v for k, v in m.items() if k != "_Forma"}
            row["Modo_global"] = global_id
            assignment_rows.append(row)

    todos = pd.DataFrame(assignment_rows)

    # FDD support helper: one nearest FDD peak per processed record.
    def _fdd_support(family_freq):
        found = []
        for rp in record_payloads:
            df_fdd = rp.get("fdd")
            if df_fdd is None or len(df_fdd) == 0 or "Frecuencia_FDD_Hz" not in df_fdd.columns:
                continue
            vals = pd.to_numeric(df_fdd["Frecuencia_FDD_Hz"], errors="coerce").dropna().to_numpy(float)
            if not len(vals):
                continue
            diffs = np.abs(vals - float(family_freq))
            idx = int(np.argmin(diffs))
            f = float(vals[idx])
            if _freq_ok(f, family_freq):
                found.append((rp["registro"], f))
        return found

    resumen = []

    for global_id, fam in enumerate(families, start=1):
        members = fam["members"]
        freqs = np.asarray([x["Frecuencia_Hz"] for x in members], dtype=float)
        f_med = float(np.median(freqs))
        f_mean = float(np.mean(freqs))
        f_std = float(np.std(freqs))
        cv = 100.0 * f_std / f_mean if f_mean > 0 else np.nan

        # Cross-record shape MAC within the family.
        cross_macs = []
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                if members[i]["Registro"] == members[j]["Registro"]:
                    continue
                v = _mac(members[i]["_Forma"], members[j]["_Forma"])
                if np.isfinite(v):
                    cross_macs.append(v)
        cross_mac = float(np.median(cross_macs)) if cross_macs else np.nan

        fdd_matches = _fdd_support(f_med)
        fdd_freqs = np.asarray([x[1] for x in fdd_matches], dtype=float) if fdd_matches else np.asarray([])
        fdd_med = float(np.median(fdd_freqs)) if len(fdd_freqs) else np.nan
        fdd_err = (
            100.0 * abs(fdd_med - f_med) / f_med
            if np.isfinite(fdd_med) and f_med > 0 else np.nan
        )

        support = len({x["Registro"] for x in members})
        persistence = 100.0 * support / total_processed_records if total_processed_records else np.nan

        resumen.append({
            "Modo_global": global_id,
            "Frecuencia_mediana_Hz": f_med,
            "Periodo_s": 1.0 / f_med if f_med > 0 else np.nan,
            "Amortiguamiento_mediana_%": float(np.nanmedian([x["Amortiguamiento_%"] for x in members])),
            "Registros_soporte": int(support),
            "Persistencia_%": float(persistence),
            "Observaciones": int(len(members)),
            "Std_f_Hz": f_std,
            "CV_f_%": float(cv),
            "MAC_mediana": float(np.nanmedian([x["MAC_mediana"] for x in members])),
            "MAC_entre_registros": cross_mac,
            "FDD_soporte": int(len({x[0] for x in fdd_matches})),
            "FDD_mediana_Hz": fdd_med,
            "Error_FDD_SSI_%": fdd_err,
            "Polos_total": int(np.nansum([x["Polos"] for x in members])),
            "Regla_frecuencia": str(cfg.global_frequency_rule).upper(),
            "Tol_rel_%": float(cfg.tolerancia_agrupamiento_modal_pct),
            "Tol_abs_Hz": float(cfg.tolerancia_agrupamiento_modal_hz),
            "MAC_global_min": float(cfg.mac_agrupamiento_global) if cfg.usar_mac_agrupamiento_global else np.nan,
        })

    global_df = pd.DataFrame(resumen).sort_values(
        "Frecuencia_mediana_Hz"
    ).reset_index(drop=True)
    global_df["Modo_global"] = np.arange(1, len(global_df) + 1)

    # Re-map the sorted family numbering into the member table by frequency order.
    # Families were already sorted before IDs were assigned, so IDs remain consistent.
    return todos, global_df


def construir_modos_definitivos(
    resultados, cfg, global_members_df=None, global_df=None,
    min_persistence_pct=None,
    min_cross_record_mac=None,
    min_ssi_data_validation_pct=None,
    min_fdd_validation_pct=None,
    max_cv_f_pct=None,
):
    """Filter global SSI-COV modal families using persistence, MAC, CV, and cross-method thresholds.

    Returns ``(definitive_df, representative_shapes_df, audit_df)``.
    """
    if global_members_df is None or global_df is None:
        global_members_df, global_df = agrupar_modos_globales(resultados, cfg)
    if global_df is None or len(global_df) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    # If no explicit overrides are supplied, use the current GUI/project values.
    min_persistence_pct = float(getattr(cfg, "definitive_min_persistence_pct", 50.0) if min_persistence_pct is None else min_persistence_pct)
    min_cross_record_mac = float(getattr(cfg, "definitive_min_cross_record_mac", 0.98) if min_cross_record_mac is None else min_cross_record_mac)
    min_ssi_data_validation_pct = float(getattr(cfg, "definitive_min_ssi_data_validation_pct", 70.0) if min_ssi_data_validation_pct is None else min_ssi_data_validation_pct)
    min_fdd_validation_pct = float(getattr(cfg, "definitive_min_fdd_validation_pct", 70.0) if min_fdd_validation_pct is None else min_fdd_validation_pct)
    max_cv_f_pct = float(getattr(cfg, "definitive_max_cv_f_pct", 1.5) if max_cv_f_pct is None else max_cv_f_pct)

    res_by_record = {int(r.get("registro", 0)): r for r in resultados}
    audit_rows = []
    shape_cache = {}

    freq_tol_data = float(getattr(cfg, "ssi_data_match_freq_pct", 2.5))
    mac_min_data = float(getattr(cfg, "ssi_data_match_mac", 0.90))
    fdd_tol_pct = float(getattr(cfg, "tolerancia_agrupamiento_modal_pct", 2.5))

    def _relative_diff_pct(a, b):
        a = float(a)
        b = float(b)
        return 100.0*abs(a-b)/max(0.5*(abs(a)+abs(b)), 1e-12)

    for _, gr in global_df.iterrows():
        gid = int(gr["Modo_global"])
        members = global_members_df[
            pd.to_numeric(global_members_df.get("Modo_global"), errors="coerce") == gid
        ].copy() if global_members_df is not None and len(global_members_df) else pd.DataFrame()
        support = int(gr.get("Registros_soporte", 0))
        data_valid = 0
        fdd_valid = 0
        shapes = []

        for _, mr in members.iterrows():
            rec = int(mr.get('Registro', 0))
            local_mode = int(mr.get("Modo_local", 0))
            f_cov = float(mr.get("Frecuencia_Hz", np.nan))
            result = res_by_record.get(rec)
            if result is None:
                continue

            # SSI-DATA validation.  Old workbooks may contain forced pairs, so
            # re-apply the scientific acceptance criteria here as a safeguard.
            comp = result.get("ssi_cov_vs_data")
            if comp is not None and len(comp) and "SSI_COV_Mode" in comp.columns:
                hit = comp[pd.to_numeric(comp["SSI_COV_Mode"], errors="coerce") == local_mode]
                ok = False
                for _, cr in hit.iterrows():
                    try:
                        d = float(cr.get("Frequency_Difference_%", np.inf))
                        m = float(cr.get("MAC_COV_DATA", -np.inf))
                        if np.isfinite(d) and np.isfinite(m) and d <= freq_tol_data and m >= mac_min_data:
                            ok = True
                            break
                    except Exception:
                        pass
                if ok:
                    data_valid += 1

            # FDD validation using only the two main singular values SV1/SV2.
            fdd = result.get("fdd")
            if fdd is not None and len(fdd) and "Frecuencia_FDD_Hz" in fdd.columns:
                ff = fdd.copy()
                if "Valor_singular" in ff.columns:
                    ff = ff[ff["Valor_singular"].astype(str).str.upper().isin(["SV1", "SV2"])]
                vals = pd.to_numeric(ff["Frecuencia_FDD_Hz"], errors="coerce").dropna().to_numpy(float)
                if len(vals) and np.isfinite(f_cov):
                    if min(_relative_diff_pct(v, f_cov) for v in vals) <= fdd_tol_pct:
                        fdd_valid += 1

            # Collect the SSI-COV local shape for the representative global shape.
            forms = result.get("formas") or []
            try:
                idx = local_mode - 1
                if 0 <= idx < len(forms):
                    phi = np.asarray(forms[idx], dtype=float).reshape(-1)
                    if phi.size and np.any(np.isfinite(phi)):
                        shapes.append(phi)
            except Exception:
                pass

        data_pct = 100.0*data_valid/support if support else np.nan
        fdd_pct = 100.0*fdd_valid/support if support else np.nan
        persistence = float(gr.get("Persistencia_%", np.nan))
        cross_mac = float(gr.get("MAC_entre_registros", np.nan))
        cv = float(gr.get("CV_f_%", np.nan))

        criteria = {
            "Persistence_OK": bool(np.isfinite(persistence) and persistence >= min_persistence_pct),
            "Cross_MAC_OK": bool(np.isfinite(cross_mac) and cross_mac >= min_cross_record_mac),
            "SSI_DATA_OK": bool(np.isfinite(data_pct) and data_pct >= min_ssi_data_validation_pct),
            "FDD_OK": bool(np.isfinite(fdd_pct) and fdd_pct >= min_fdd_validation_pct),
            "CV_OK": bool(np.isfinite(cv) and cv <= max_cv_f_pct),
        }
        confirmed = all(criteria.values())

        row = {
            "Original_Global_Mode": gid,
            "Median_Frequency_Hz": float(gr.get("Frecuencia_mediana_Hz", np.nan)),
            "Period_s": float(gr.get("Periodo_s", np.nan)),
            "Median_Damping_%": float(gr.get("Amortiguamiento_mediana_%", np.nan)),
            "Records_Support": support,
            "Persistence_%": persistence,
            "CV_f_%": cv,
            "Median_MAC": float(gr.get("MAC_mediana", np.nan)),
            "Cross_Record_MAC": cross_mac,
            "FDD_SV1_SV2_Support": int(fdd_valid),
            "FDD_Validation_%": float(fdd_pct),
            "SSI_DATA_Validated": int(data_valid),
            "SSI_DATA_Validation_%": float(data_pct),
            "Total_Poles": int(gr.get("Polos_total", 0)),
            "Status": "CONFIRMED" if confirmed else "CANDIDATE",
            "Criterion_Min_Persistence_%": float(min_persistence_pct),
            "Criterion_Min_Cross_Record_MAC": float(min_cross_record_mac),
            "Criterion_Min_SSI_DATA_%": float(min_ssi_data_validation_pct),
            "Criterion_Min_FDD_%": float(min_fdd_validation_pct),
            "Criterion_Max_CV_f_%": float(max_cv_f_pct),
            **criteria,
        }
        audit_rows.append(row)
        if confirmed:
            shape_cache[gid] = shapes

    audit_df = pd.DataFrame(audit_rows).sort_values("Median_Frequency_Hz").reset_index(drop=True)
    definitive_df = audit_df[audit_df["Status"].eq("CONFIRMED")].copy().reset_index(drop=True)
    definitive_df.insert(0, "Structural_Mode", np.arange(1, len(definitive_df)+1))

    # Representative shapes: sign-aligned, individually normalized, componentwise median.
    shape_rows = []
    for _, dr in definitive_df.iterrows():
        smode = int(dr["Structural_Mode"])
        gid = int(dr["Original_Global_Mode"])
        f = float(dr["Median_Frequency_Hz"])
        vectors = shape_cache.get(gid, [])
        if not vectors:
            continue
        n = min(len(v) for v in vectors)
        vectors = [np.asarray(v[:n], dtype=float) for v in vectors]
        ref = vectors[0].copy()
        rmax = np.nanmax(np.abs(ref)) if np.any(np.isfinite(ref)) else 0.0
        if rmax > 0:
            ref = ref/rmax
        aligned = []
        for v in vectors:
            vmax = np.nanmax(np.abs(v)) if np.any(np.isfinite(v)) else 0.0
            if vmax <= 0:
                continue
            vn = v/vmax
            mask = np.isfinite(ref) & np.isfinite(vn)
            if np.any(mask) and float(np.dot(ref[mask], vn[mask])) < 0:
                vn = -vn
            aligned.append(vn)
        if not aligned:
            continue
        stacked = np.vstack(aligned)
        supported = np.any(np.isfinite(stacked), axis=0)
        rep = np.full(stacked.shape[1], np.nan)
        rep[supported] = np.nanmedian(stacked[:, supported], axis=0)
        mx = np.nanmax(np.abs(rep)) if np.any(np.isfinite(rep)) else 0.0
        if mx > 0:
            rep = rep/mx
        n_sensors = len(rep)//3
        for si in range(n_sensors):
            base = 3*si
            shape_rows.append({
                "Structural_Mode": smode,
                "Original_Global_Mode": gid,
                "Frequency_Hz": f,
                "Sensor": f"S{si+1}",
                "X": float(rep[base]),
                "Y": float(rep[base+1]),
                "Z": float(rep[base+2]),
                "Shape_Records": int(len(aligned)),
            })
    shapes_df = pd.DataFrame(shape_rows)
    return definitive_df, shapes_df, audit_df


def resumir_duraciones_registros(df_tiempos):
    """Create an automatic duration audit from 00_Tiempo / 00_Record_Times.

    The routine does not assume 10 or 50 minutes. If a clear dominant gap exists
    in the sorted durations, it labels records SHORT/LONG around that gap.
    Otherwise all records are reported as UNIFORM. Exact durations are preserved.
    """
    cols = ["Record", "Duration_s", "Duration_min", "Samples", "fs_Hz", "Duration_Group"]
    if df_tiempos is None or len(df_tiempos) == 0:
        return pd.DataFrame(columns=cols), pd.DataFrame()
    df = df_tiempos.copy()
    rec_col = "Source_Record" if "Source_Record" in df.columns else ('Registro' if 'Registro' in df.columns else None)
    dur_col = "Duracion_s" if "Duracion_s" in df.columns else ("Duration_s" if "Duration_s" in df.columns else None)
    if dur_col is None:
        return pd.DataFrame(columns=cols), pd.DataFrame()
    dur = pd.to_numeric(df[dur_col], errors="coerce")
    valid = np.isfinite(dur.to_numpy(float))
    if not np.any(valid):
        return pd.DataFrame(columns=cols), pd.DataFrame()
    work = df.loc[valid].copy().reset_index(drop=True)
    durations = pd.to_numeric(work[dur_col], errors="coerce").to_numpy(float)
    order = np.argsort(durations)
    sorted_d = durations[order]
    group = np.array(["UNIFORM"] * len(work), dtype=object)
    split_s = np.nan
    if len(sorted_d) >= 4:
        gaps = np.diff(sorted_d)
        j = int(np.argmax(gaps)) if len(gaps) else -1
        max_gap = float(gaps[j]) if j >= 0 else 0.0
        # Require a physically meaningful separation (>= 2 min) and at least
        # 20% of the median duration, preventing tiny acquisition jitter from
        # being interpreted as a second duration population.
        threshold_gap = max(120.0, 0.20 * float(np.nanmedian(sorted_d)))
        if max_gap >= threshold_gap:
            split_s = 0.5 * (sorted_d[j] + sorted_d[j+1])
            group = np.where(durations <= split_s, "SHORT", "LONG")
    records = (pd.to_numeric(work[rec_col], errors="coerce") if rec_col else pd.Series(np.arange(1, len(work)+1))).fillna(0).astype(int)
    samples_col = "Muestras" if "Muestras" in work.columns else None
    fs_col = "fs_Hz" if "fs_Hz" in work.columns else None
    detail = pd.DataFrame({
        "Record": records,
        "Duration_s": durations,
        "Duration_min": durations / 60.0,
        "Samples": pd.to_numeric(work[samples_col], errors="coerce") if samples_col else np.nan,
        "fs_Hz": pd.to_numeric(work[fs_col], errors="coerce") if fs_col else np.nan,
        "Duration_Group": group,
    }).sort_values("Record").reset_index(drop=True)
    summary_rows = []
    for label, g in detail.groupby("Duration_Group", sort=False):
        summary_rows.append({
            "Duration_Group": label,
            "Records": int(len(g)),
            "First_Record": int(g["Record"].min()),
            "Last_Record": int(g["Record"].max()),
            "Min_Duration_min": float(g["Duration_min"].min()),
            "Median_Duration_min": float(g["Duration_min"].median()),
            "Max_Duration_min": float(g["Duration_min"].max()),
            "Median_Samples": float(pd.to_numeric(g["Samples"], errors="coerce").median()),
            "Median_fs_Hz": float(pd.to_numeric(g["fs_Hz"], errors="coerce").median()),
            "Automatic_Split_s": float(split_s) if np.isfinite(split_s) else np.nan,
        })
    summary = pd.DataFrame(summary_rows)
    return detail, summary

def ejecutar_analisis(cfg, logger=None, geometria_path=""):
    cfg.normalizar()
    os.makedirs(cfg.out_dir, exist_ok=True)

    with open(os.path.join(cfg.out_dir, "configuracion_V2_3.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    logprint(logger, "=== BRIDGE MODAL ANALYSIS ===")
    logprint(logger, f"Base: {cfg.base_dir}")
    logprint(logger, f"Output: {cfg.out_dir}")
    logprint(logger, "Sensitivity/calibration:")
    for i, s in enumerate(cfg.sensibilidades(), start=1):
        logprint(logger, f"  S{i}: {s:.6f}")
    logprint(
        logger,
        "Global mode association: "
        f"rule={cfg.global_frequency_rule} | rel={cfg.tolerancia_agrupamiento_modal_pct:.2f}% | "
        f"abs={cfg.tolerancia_agrupamiento_modal_hz:.3f} Hz | "
        f"cross-record MAC={'ON' if cfg.usar_mac_agrupamiento_global else 'OFF'} "
        f"(min={cfg.mac_agrupamiento_global:.3f})"
    )
    logprint(logger, f"FDD prominence: {cfg.fdd_prominence_factor:.4f}")
    logprint(logger, f"AI/clustering method: {cfg.cluster_method}")

    sensores = listar_archivos_sensores(cfg.base_dir, logger, num_sensors=cfg.num_sensors)
    grupos = emparejar_archivos(
        sensores, cfg.traslape_min_seg, logger
    )

    if cfg.max_registros and cfg.max_registros > 0:
        grupos = grupos[:cfg.max_registros]

    if not grupos:
        raise RuntimeError("No valid groups with time overlap were found.")

    resultados = []
    errores = []

    for i, grupo in enumerate(grupos, start=1):
        try:
            resultados.append(
                analizar_grupo(
                    grupo, i, cfg, logger=logger,
                    geometria_path=geometria_path
                )
            )
        except Exception as e:
            errores.append({"Registro": i, "Error": str(e)})
            logprint(logger, f"[ERROR] Record {i}: {e}")
            logprint(logger, traceback.format_exc())

    todos, global_df = agrupar_modos_globales(resultados, cfg)

    global_excel = os.path.join(cfg.out_dir, "RESUMEN_GLOBAL_V2_3.xlsx")
    with pd.ExcelWriter(global_excel, engine="openpyxl") as writer:
        tabla_config(cfg).to_excel(writer, sheet_name="00_Configuracion", index=False)
        tabla_direcciones(cfg).to_excel(writer, sheet_name="00_Axis_Directions", index=False)
        tabla_calibracion(cfg).to_excel(writer, sheet_name="00_Calibracion", index=False)
        todos.to_excel(writer, sheet_name="01_Modos_todos", index=False)
        global_df.to_excel(writer, sheet_name="02_Modos_globales", index=False)
        pd.DataFrame(errores).to_excel(writer, sheet_name="99_Errores", index=False)

    formato_excel(global_excel)

    if len(global_df):
        plt.figure(figsize=(11, 6))
        plt.errorbar(
            global_df["Modo_global"],
            global_df["Frecuencia_mediana_Hz"],
            yerr=global_df["Std_f_Hz"],
            fmt="o-",
            capsize=4
        )
        for _, r in global_df.iterrows():
            plt.annotate(
                f"{r['Frecuencia_mediana_Hz']:.3f} Hz",
                (r["Modo_global"], r["Frecuencia_mediana_Hz"]),
                xytext=(5, 7), textcoords="offset points"
            )
        plt.xlabel("Global mode")
        plt.ylabel("Frequency (Hz)")
        plt.title("Global modal frequency summary")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        guardar_figura_articulo(plt.gcf(), os.path.join(cfg.out_dir, "RESUMEN_GLOBAL_FRECUENCIAS.png"))
        plt.close()

    logprint(logger, "\n=== PROCESS COMPLETED ===")
    logprint(logger, f"Processed records: {len(resultados)}")
    logprint(logger, f"Errors: {len(errores)}")
    logprint(logger, f"Global Excel: {global_excel}")
    return resultados, global_df


# GUI

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Bridge Modal Analysis")
        self.geometry("1180x820")
        self.minsize(1050, 720)

        self.vars = {}
        self._crear_ui()

    def _var(self, name, value):
        if isinstance(value, bool):
            v = tk.BooleanVar(value=value)
        else:
            v = tk.StringVar(value=str(value))
        self.vars[name] = v
        return v

    def _crear_ui(self):
        cfg = Config()

        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)

        title = ttk.Label(
            outer,
            text="BRIDGE MODAL ANALYSIS",
            font=("Segoe UI", 16, "bold")
        )
        title.pack(anchor="w")

        subt = ttk.Label(
            outer,
            text="SSI-COV + FDD-SVD + DBSCAN + MAC | S1-S5 physical calibration is independent of modal tolerances"
        )
        subt.pack(anchor="w", pady=(0, 8))

        nb = ttk.Notebook(outer)
        nb.pack(fill="both", expand=True)

        tab_rutas = ttk.Frame(nb, padding=10)
        tab_sens = ttk.Frame(nb, padding=10)
        tab_modal = ttk.Frame(nb, padding=10)
        tab_log = ttk.Frame(nb, padding=10)

        nb.add(tab_rutas, text="1. Data")
        nb.add(tab_sens, text="2. Sensors")
        nb.add(tab_modal, text="3. OMA / FDD / SSI-COV")
        nb.add(tab_log, text="4. Run / Log")

        # ---------------- data ----------------
        self._row_file(tab_rutas, 0, "Base folder:", "base_dir", cfg.base_dir, folder=True)
        self._row_file(tab_rutas, 1, "Output folder:", "out_dir", "", folder=True)
        self._row_file(tab_rutas, 2, "Geometry CSV (optional):", "geometria_path", "", folder=False)

        ttk.Label(tab_rutas, text="Minimum overlap (s):").grid(row=3, column=0, sticky="w", pady=6)
        ttk.Entry(tab_rutas, textvariable=self._var("traslape_min_seg", cfg.traslape_min_seg), width=16).grid(row=3, column=1, sticky="w")

        ttk.Label(tab_rutas, text="Max. records (0=all):").grid(row=4, column=0, sticky="w", pady=6)
        ttk.Entry(tab_rutas, textvariable=self._var("max_registros", cfg.max_registros), width=16).grid(row=4, column=1, sticky="w")

        ttk.Label(tab_rutas, text="Max. seconds/record (0=all):").grid(row=5, column=0, sticky="w", pady=6)
        ttk.Entry(tab_rutas, textvariable=self._var("max_seconds", cfg.max_seconds), width=16).grid(row=5, column=1, sticky="w")

        for c in range(3):
            tab_rutas.columnconfigure(c, weight=1 if c == 1 else 0)

        # ---------------- sensors ----------------
        ttk.Label(
            tab_sens,
            text="Physical sensitivity / calibration factor",
            font=("Segoe UI", 12, "bold")
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

        ttk.Label(
            tab_sens,
            text="1.000 = no correction. Formula: calibrated acceleration = measured acceleration × factor. "
                 "These values are independent of EPS_DAMP and the 0.30 Hz tolerance.",
            wraplength=900
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 12))

        sens_defaults = cfg.sensibilidades()
        self._n_sens_ui = len(sens_defaults)
        for i in range(self._n_sens_ui):
            ttk.Label(tab_sens, text=f"Sensor S{i+1}:").grid(row=i+2, column=0, sticky="w", pady=5)
            ttk.Entry(
                tab_sens,
                textvariable=self._var(f"sensibilidad_s{i+1}", sens_defaults[i]),
                width=18
            ).grid(row=i+2, column=1, sticky="w")

        ttk.Button(
            tab_sens, text=f"Reset S1-S{self._n_sens_ui} = 1.000",
            command=self._reset_sens
        ).grid(row=self._n_sens_ui + 2, column=0, columnspan=2, sticky="w", pady=12)

        ttk.Checkbutton(
            tab_sens,
            text="Correct physical orientation: Y/Z are swapped for the configured sensors",
            variable=self._var("corregir_orientacion_real", cfg.corregir_orientacion_real)
        ).grid(row=8, column=0, columnspan=4, sticky="w", pady=8)

        ttk.Label(
            tab_sens,
            text="Corrected axes: X keeps local X; Y/Z are swapped only for sensors configured in the Y/Z swap list.",
            wraplength=900
        ).grid(row=9, column=0, columnspan=4, sticky="w")

        # ---------------- modal ----------------
        params = [
            ("FMIN (Hz)", "fmin", cfg.fmin),
            ("FMAX (Hz)", "fmax", cfg.fmax),
            ("BR / block rows", "br", cfg.br),
            ("ORDMIN", "ordmin", cfg.ordmin),
            ("ORDMAX", "ordmax", cfg.ordmax),
            ("EPS_FREQ", "eps_freq", cfg.eps_freq),
            ("EPS_DAMP", "eps_damp", cfg.eps_damp),
            ("SSI-DATA EPS_DAMP", "ssi_data_eps_damp", cfg.ssi_data_eps_damp),
            ("SSI-DATA match freq (%)", "ssi_data_match_freq_pct", cfg.ssi_data_match_freq_pct),
            ("SSI-DATA match MAC", "ssi_data_match_mac", cfg.ssi_data_match_mac),
            ("MAC estable", "mac_estable", cfg.mac_estable),
            ("Minimum damping", "damping_min", cfg.damping_min),
            ("Maximum damping", "damping_max", cfg.damping_max),
            ("FDD valores singulares", "fdd_n_singulares", cfg.fdd_n_singulares),
            ("FDD prominence", "fdd_prominence_factor", cfg.fdd_prominence_factor),
            ("FDD minimum separation (Hz)", "fdd_min_separacion_hz", cfg.fdd_min_separacion_hz),
            ("DBSCAN eps local", "dbscan_eps_local", cfg.dbscan_eps_local),
            ("DBSCAN min_samples", "dbscan_min_samples", cfg.dbscan_min_samples),
            ("Global abs tolerance (Hz)", "tolerancia_agrupamiento_modal_hz", cfg.tolerancia_agrupamiento_modal_hz),
            ("Global rel tolerance (%)", "tolerancia_agrupamiento_modal_pct", cfg.tolerancia_agrupamiento_modal_pct),
            ("Global MAC min", "mac_agrupamiento_global", cfg.mac_agrupamiento_global),
            ("Definitive persistence min (%)", "definitive_min_persistence_pct", cfg.definitive_min_persistence_pct),
            ("Definitive cross-record MAC min", "definitive_min_cross_record_mac", cfg.definitive_min_cross_record_mac),
            ("Definitive SSI-DATA validation min (%)", "definitive_min_ssi_data_validation_pct", cfg.definitive_min_ssi_data_validation_pct),
            ("Definitive FDD validation min (%)", "definitive_min_fdd_validation_pct", cfg.definitive_min_fdd_validation_pct),
            ("Definitive CV f max (%)", "definitive_max_cv_f_pct", cfg.definitive_max_cv_f_pct),
        ]

        ttk.Label(
            tab_modal,
            text="Modal identification parameters",
            font=("Segoe UI", 12, "bold")
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))

        for idx, (label, key, val) in enumerate(params):
            r = idx // 2 + 1
            c = (idx % 2) * 2
            ttk.Label(tab_modal, text=label + ":").grid(row=r, column=c, sticky="w", padx=(0, 8), pady=5)
            ttk.Entry(tab_modal, textvariable=self._var(key, val), width=16).grid(row=r, column=c+1, sticky="w", padx=(0, 25))

        ttk.Label(
            tab_modal,
            text="IMPORTANT: 0.30 Hz = global frequency grouping; "
                 "EPS_DAMP = damping stability; "
                 "S1-S5 = physical calibration.",
            wraplength=900
        ).grid(row=10, column=0, columnspan=4, sticky="w", pady=(16, 0))

        # ---------------- log ----------------
        botones = ttk.Frame(tab_log)
        botones.pack(fill="x")

        self.btn_run = ttk.Button(
            botones, text="RUN ANALYSIS",
            command=self._ejecutar
        )
        self.btn_run.pack(side="left")

        ttk.Button(
            botones, text="Open output folder",
            command=self._abrir_salida
        ).pack(side="left", padx=8)

        ttk.Button(
            botones, text="Save configuration",
            command=self._guardar_config
        ).pack(side="left", padx=8)

        self.progress = ttk.Progressbar(
            tab_log, mode="indeterminate"
        )
        self.progress.pack(fill="x", pady=8)

        self.log = tk.Text(
            tab_log, wrap="word",
            font=("Consolas", 9)
        )
        self.log.pack(fill="both", expand=True)

    def _row_file(self, parent, row, label, key, default, folder=True):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=6)
        var = self._var(key, default)
        ttk.Entry(parent, textvariable=var, width=75).grid(row=row, column=1, sticky="ew", padx=8)

        def browse():
            if folder:
                p = filedialog.askdirectory()
            else:
                p = filedialog.askopenfilename(
                    filetypes=[("CSV", "*.csv"), ("All files", "*.*")]
                )
            if p:
                var.set(p)

        ttk.Button(parent, text="Browse", command=browse).grid(row=row, column=2)

    def _reset_sens(self):
        for i in range(1, getattr(self, "_n_sens_ui", 4) + 1):
            if f"sensibilidad_s{i}" in self.vars:
                self.vars[f"sensibilidad_s{i}"].set("1.000")

    def _cfg_from_ui(self):
        def fv(k): return float(self.vars[k].get().strip().replace(",", "."))
        def iv(k): return int(float(self.vars[k].get().strip().replace(",", ".")))

        cfg = Config(
            base_dir=self.vars["base_dir"].get().strip(),
            out_dir=self.vars["out_dir"].get().strip(),
            fmin=fv("fmin"),
            fmax=fv("fmax"),
            br=iv("br"),
            ordmin=iv("ordmin"),
            ordmax=iv("ordmax"),
            traslape_min_seg=fv("traslape_min_seg"),
            max_registros=iv("max_registros"),
            max_seconds=fv("max_seconds"),
            damping_min=fv("damping_min"),
            damping_max=fv("damping_max"),
            eps_freq=fv("eps_freq"),
            eps_damp=fv("eps_damp"),
            mac_estable=fv("mac_estable"),
            fdd_n_singulares=iv("fdd_n_singulares"),
            fdd_prominence_factor=fv("fdd_prominence_factor"),
            fdd_min_separacion_hz=fv("fdd_min_separacion_hz"),
            dbscan_eps_local=fv("dbscan_eps_local"),
            dbscan_min_samples=iv("dbscan_min_samples"),
            tolerancia_agrupamiento_modal_hz=fv("tolerancia_agrupamiento_modal_hz"),
            tolerancia_agrupamiento_modal_pct=fv("tolerancia_agrupamiento_modal_pct"),
            mac_agrupamiento_global=fv("mac_agrupamiento_global"),
            num_sensors=getattr(self, "_n_sens_ui", 4),
            sensor_factors_text=",".join(
                str(fv(f"sensibilidad_s{i}"))
                for i in range(1, getattr(self, "_n_sens_ui", 4) + 1)
            ),
            corregir_orientacion_real=bool(self.vars["corregir_orientacion_real"].get()),
        )
        cfg.normalizar()
        if not self.vars["out_dir"].get().strip():
            self.vars["out_dir"].set(cfg.out_dir)
        return cfg

    def _log(self, msg):
        def add():
            self.log.insert("end", str(msg) + "\n")
            self.log.see("end")
        self.after(0, add)

    def _ejecutar(self):
        try:
            cfg = self._cfg_from_ui()
        except Exception as e:
            messagebox.showerror("Configuration", str(e))
            return

        if not os.path.isdir(cfg.base_dir):
            messagebox.showerror("Data", f"Path does not exist:\n{cfg.base_dir}")
            return

        self.btn_run.config(state="disabled")
        self.progress.start(10)
        self.log.delete("1.0", "end")

        geo = self.vars["geometria_path"].get().strip()

        def worker():
            try:
                ejecutar_analisis(cfg, logger=self._log, geometria_path=geo)
                self.after(0, lambda: messagebox.showinfo(
                    "Completed",
                    f"Analysis completed.\n\nOutput:\n{cfg.out_dir}"
                ))
            except Exception as e:
                self._log(traceback.format_exc())
                self.after(0, lambda: messagebox.showerror(
                    "Error", str(e)
                ))
            finally:
                self.after(0, self._fin)

        threading.Thread(target=worker, daemon=True).start()

    def _fin(self):
        self.progress.stop()
        self.btn_run.config(state="normal")

    def _abrir_salida(self):
        try:
            cfg = self._cfg_from_ui()
            os.makedirs(cfg.out_dir, exist_ok=True)
            if os.name == "nt":
                os.startfile(cfg.out_dir)
            else:
                messagebox.showinfo("Output", cfg.out_dir)
        except Exception as e:
            messagebox.showerror("Output", str(e))

    def _guardar_config(self):
        try:
            cfg = self._cfg_from_ui()
            p = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON", "*.json")]
            )
            if p:
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
        except Exception as e:
            messagebox.showerror("Configuration", str(e))


if __name__ == "__main__":
    app = App()
    app.mainloop()
