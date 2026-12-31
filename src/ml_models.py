# -*- coding: utf-8 -*-
"""Optional deep-learning modules for bridge vibration monitoring.

Includes:
- Dense reconstruction autoencoder for windowed acceleration feature anomalies.
- LSTM sequence forecaster for tracking the fundamental modal frequency (f1).

TensorFlow is imported lazily so the core OMA workflow runs without it.
"""
from __future__ import annotations

import os
import json
import gc
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from scipy.signal import find_peaks
import joblib
from excel_formatting import write_report, format_workbook
from results_io import source_metadata, modal_paths


@dataclass
class AIConfig:
    enabled: bool = False
    use_autoencoder: bool = True
    use_lstm: bool = False

    window_seconds: float = 10.0
    overlap: float = 0.50
    feature_set: str = "complementary"  # "complementary" (non-redundant) | "legacy"
    epochs: int = 100
    batch_size: int = 32
    latent_dim: int = 8
    threshold_percentile: float = 95.0
    critical_threshold_percentile: float = 99.0
    analysis_records: str = "52-131"

    # Autoencoder peak detection
    detect_peaks: bool = True
    peak_prominence: float = 0.12
    peak_distance_windows: int = 2
    peak_above_threshold_only: bool = True

    lstm_sequence_length: int = 5
    lstm_epochs: int = 100
    lstm_data_end_record: int = 0
    lstm_future_points: int = 10
    lstm_prediction_end_record: int = 0
    lstm_validation_records: int = 10


    # Record specification accepts ranges, e.g. "1-70" or "1-20,25,30-40".
    # For backward compatibility, a single integer N in baseline_records is
    # interpreted as records 1..N (so "70" means R1-R70).
    baseline_records: str = "1-40"
    validation_records: str = "41-51"
    max_windows_per_record: int = 120
    model_dir: str = ""

    def normalize(self, out_dir: str):
        self.window_seconds = max(1.0, float(self.window_seconds))
        self.overlap = min(0.95, max(0.0, float(self.overlap)))
        self.epochs = max(1, int(self.epochs))
        self.batch_size = max(1, int(self.batch_size))
        self.latent_dim = max(2, int(self.latent_dim))
        self.threshold_percentile = min(99.0, max(50.0, float(self.threshold_percentile)))
        self.critical_threshold_percentile = min(
            99.99,
            max(self.threshold_percentile + 0.1, float(self.critical_threshold_percentile))
        )
        self.peak_prominence = max(0.0, float(self.peak_prominence))
        self.peak_distance_windows = max(1, int(self.peak_distance_windows))
        self.lstm_sequence_length = max(2, int(self.lstm_sequence_length))
        self.lstm_epochs = max(1, int(self.lstm_epochs))
        self.lstm_data_end_record = int(self.lstm_data_end_record)
        self.lstm_future_points = int(self.lstm_future_points)
        self.lstm_prediction_end_record = int(self.lstm_prediction_end_record)
        self.lstm_validation_records = int(self.lstm_validation_records)
        if self.lstm_data_end_record < 0 or self.lstm_prediction_end_record < 0:
            raise ValueError('LSTM cutoffs must be positive record numbers, or 0 for automatic selection.')
        if not 1 <= self.lstm_future_points <= 1000 or self.lstm_validation_records < 1:
            raise ValueError('Future points: 1–1000; validation: at least one record.')
        self.max_windows_per_record = max(0, int(self.max_windows_per_record))
        if not self.model_dir:
            self.model_dir = os.path.join(out_dir, "MODELOS_IA")
        os.makedirs(self.model_dir, exist_ok=True)

    @staticmethod
    def _record_spec_list(text, single_as_prefix=False):
        raw = str(text or "").strip().replace(";", ",")
        if not raw:
            return []
        # A single integer N in baseline_records expands to records 1..N.
        if single_as_prefix and raw.isdigit():
            n = int(raw)
            return list(range(1, n+1)) if n > 0 else []
        vals = []
        for token in raw.split(","):
            token = token.strip()
            if not token:
                continue
            token = token.replace(":", "-")
            if "-" in token:
                a, b = token.split("-", 1)
                try:
                    a, b = int(a.strip()), int(b.strip())
                    if a > 0 and b > 0:
                        lo, hi = sorted((a, b))
                        vals.extend(range(lo, hi+1))
                except Exception:
                    pass
            else:
                try:
                    v = int(token)
                    if v > 0:
                        vals.append(v)
                except Exception:
                    pass
        return sorted(set(vals))

    def baseline_list(self):
        return self._record_spec_list(self.baseline_records, single_as_prefix=True)

    def validation_list(self):
        return self._record_spec_list(self.validation_records, single_as_prefix=False)

    def analysis_list(self):
        return self._record_spec_list(self.analysis_records, single_as_prefix=False)


def _tf():
    try:
        import tensorflow as tf
        return tf
    except Exception as e:
        raise RuntimeError(
            "TensorFlow is not installed. Install the full AI dependencies "
            "or disable advanced AI in the application."
        ) from e


# SIGNAL WINDOW FEATURES

def extract_window_features(
    y,
    fs,
    window_seconds=10.0,
    overlap=0.5,
    feature_set="complementary",
    fmin=0.5,
    fmax=20.0,
):
    """Extract 5 time/frequency descriptors per channel in sliding windows.

    ``feature_set="complementary"`` computes five non-redundant descriptors per channel:
    log10(RMS), crest factor (max/|RMS|), asinh(excess kurtosis), spectral centroid (Hz),
    and high-frequency band power ratio ([6, fmax] / [fmin, fmax]).
    ``feature_set="legacy"`` retains [std, RMS, max_abs, mean_energy, dominant_freq].
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 2 or y.shape[1] % 3 != 0:
        raise ValueError(f"AI expects an N x (3*N_sensors) matrix; received {y.shape}")

    nwin = max(32, int(round(window_seconds * fs)))
    step = max(1, int(round(nwin * (1.0 - overlap))))
    if len(y) < nwin:
        nwin = len(y)
        step = max(1, nwin)

    mode = str(feature_set or "complementary").strip().lower()
    rows = []
    starts = list(range(0, max(1, len(y) - nwin + 1), step))
    if not starts:
        starts = [0]

    for start in starts:
        seg = y[start:start+nwin]
        if len(seg) < max(16, nwin//2):
            continue

        feats = []
        freqs = np.fft.rfftfreq(len(seg), d=1.0/fs)
        band_mask = (freqs >= fmin) & (freqs <= fmax)
        high_mask = (freqs >= 6.0) & (freqs <= fmax)

        for j in range(seg.shape[1]):
            x = seg[:, j]
            x = x - np.mean(x)
            rms = float(np.sqrt(np.mean(x*x)))
            peak = float(np.max(np.abs(x)))

            spec = np.fft.rfft(x)
            psd = spec.real**2 + spec.imag**2
            if len(psd) > 1:
                psd[0] = 0.0

            if mode == "legacy":
                std = float(np.std(x))
                energy = float(np.mean(x*x))
                fdom = float(freqs[int(np.argmax(psd))]) if len(psd) > 1 else 0.0
                feats.extend([std, rms, peak, energy, fdom])
            else:
                log_rms = float(np.log10(rms + 1e-9))
                crest = float(peak / max(rms, 1e-12))
                if rms > 1e-12:
                    z = x / rms
                    excess_kurt = float(np.mean(z**4) - 3.0)
                else:
                    excess_kurt = 0.0
                kurt_stable = float(np.arcsinh(excess_kurt))
                total_band = float(np.sum(psd[band_mask])) if np.any(band_mask) else 0.0
                if total_band > 1e-24:
                    centroid = float(np.sum(freqs[band_mask] * psd[band_mask]) / total_band)
                    high_ratio = float(np.sum(psd[high_mask]) / total_band) if np.any(high_mask) else 0.0
                else:
                    centroid = 0.0
                    high_ratio = 0.0
                feats.extend([log_rms, crest, kurt_stable, centroid, high_ratio])

        rows.append({
            "start_sample": int(start),
            "end_sample": int(min(start+nwin, len(y))),
            "time_start_s": float(start/fs),
            "time_end_s": float(min(start+nwin, len(y))/fs),
            "features": feats,
        })

    if not rows:
        raise ValueError("Unable to extract AI windows.")

    X = np.asarray([r["features"] for r in rows], dtype=float)
    meta = pd.DataFrame([{k: v for k, v in r.items() if k != "features"} for r in rows])
    return X, meta


def prepare_filtered_signal_for_record(engine, group, engine_cfg):
    data = [engine.leer_txt_acelerometro(x["path"]) for x in group["items"]]
    t, matrix, fs, inicio, fin = engine.sincronizar_sensores(
        data, max_seconds=engine_cfg.max_seconds
    )
    matrix = engine.aplicar_sensibilidad(matrix, engine_cfg.sensibilidades())
    y_local = engine.preparar_matriz_oma(matrix, fs, engine_cfg)
    y = engine.corregir_orientacion_sensores(
        y_local,
        engine_cfg.corregir_orientacion_real,
        swap_sensors=engine_cfg.sensores_swap(),
    )
    return t, y, fs


# AUTOENCODER

def _ae_paths(ai_cfg: AIConfig):
    d = Path(ai_cfg.model_dir)
    return (
        d / "autoencoder.keras",
        d / "autoencoder_scaler.joblib",
        d / "autoencoder_config.json",
    )


# One-model runtime cache for batch analysis. Keyed by file modification time
# so retraining invalidates it automatically. Only one Autoencoder runtime is
# kept resident, avoiding repeated TensorFlow/scaler loads for each record.
_AE_RUNTIME_CACHE = {}

def _load_autoencoder_runtime(tf, model_path, scaler_path, cfg_path):
    key = (
        str(model_path.resolve()), model_path.stat().st_mtime_ns,
        str(scaler_path.resolve()), scaler_path.stat().st_mtime_ns,
        str(cfg_path.resolve()), cfg_path.stat().st_mtime_ns,
    )
    if _AE_RUNTIME_CACHE.get("key") == key:
        return (
            _AE_RUNTIME_CACHE["model"],
            _AE_RUNTIME_CACHE["scaler"],
            _AE_RUNTIME_CACHE["meta_cfg"],
        )

    try:
        tf.keras.backend.clear_session()
    except Exception:
        pass
    _AE_RUNTIME_CACHE.clear()
    gc.collect()

    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    meta_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    _AE_RUNTIME_CACHE.update({
        "key": key, "model": model, "scaler": scaler, "meta_cfg": meta_cfg
    })
    return model, scaler, meta_cfg


def _limit_windows_uniformly(X, meta, max_windows):
    """Give every record comparable weight by uniform window subsampling."""
    X = np.asarray(X)
    if max_windows is None or int(max_windows) <= 0 or len(X) <= int(max_windows):
        return X, meta.reset_index(drop=True)
    idx = np.linspace(0, len(X)-1, int(max_windows), dtype=int)
    idx = np.unique(idx)
    return X[idx], meta.iloc[idx].reset_index(drop=True)


def _collect_autoencoder_features(engine, groups, engine_cfg, ai_cfg, records, logger=None, tag="dataset"):
    Xall = []
    rows_meta = []
    used_records = []
    for rec in records:
        if rec < 1 or rec > len(groups):
            continue
        if logger:
            logger(f"[AI-AE] Extracting {tag} from record {rec}...")
        _t, y, fs = prepare_filtered_signal_for_record(engine, groups[rec-1], engine_cfg)
        X, meta = extract_window_features(
            y, fs, ai_cfg.window_seconds, ai_cfg.overlap,
            feature_set=ai_cfg.feature_set, fmin=engine_cfg.fmin, fmax=engine_cfg.fmax,
        )
        X, meta = _limit_windows_uniformly(X, meta, ai_cfg.max_windows_per_record)
        meta.insert(0, 'Registro', rec)
        Xall.append(X)
        rows_meta.append(meta)
        used_records.append(int(rec))
    if not Xall:
        return np.empty((0, 0)), pd.DataFrame(), []
    return np.vstack(Xall), pd.concat(rows_meta, ignore_index=True), used_records


def train_autoencoder(engine, groups, engine_cfg, ai_cfg: AIConfig, record_indices, logger=None):
    ai_cfg.normalize(engine_cfg.out_dir)
    tf = _tf()

    # Fix random seeds for reproducible training.
    np.random.seed(42)
    try:
        tf.random.set_seed(42)
    except Exception:
        pass

    train_records = list(record_indices) if record_indices is not None else ai_cfg.baseline_list()
    X, train_meta, used_train = _collect_autoencoder_features(
        engine, groups, engine_cfg, ai_cfg, train_records, logger=logger, tag="training baseline"
    )
    if X.size == 0:
        raise RuntimeError("No valid baseline records are available to train the Autoencoder.")

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    n_features = Xs.shape[1]
    latent = min(ai_cfg.latent_dim, max(2, n_features//4))

    inp = tf.keras.Input(shape=(n_features, ), name="features")
    x = tf.keras.layers.Dense(64, activation="relu")(inp)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    z = tf.keras.layers.Dense(latent, activation="relu", name="latent")(x)
    x = tf.keras.layers.Dense(32, activation="relu")(z)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    out = tf.keras.layers.Dense(n_features, activation="linear")(x)

    model = tf.keras.Model(inp, out, name="BridgeAutoencoder")
    model.compile(optimizer="adam", loss="mse")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6, verbose=0
        ),
    ]
    val_split = 0.15 if len(Xs) >= 20 else 0.0
    hist = model.fit(
        Xs, Xs,
        epochs=ai_cfg.epochs,
        batch_size=min(ai_cfg.batch_size, max(1, len(Xs))),
        validation_split=val_split,
        shuffle=True,
        verbose=0,
        callbacks=callbacks if val_split > 0 else None,
    )

    # Threshold calibration is independent from weight fitting whenever a
    # validation record set is supplied.
    requested_val = [r for r in ai_cfg.validation_list() if r not in set(used_train)]
    Xval, val_meta, used_val = _collect_autoencoder_features(
        engine, groups, engine_cfg, ai_cfg, requested_val, logger=logger, tag="threshold validation"
    ) if requested_val else (np.empty((0, n_features)), pd.DataFrame(), [])

    if Xval.size:
        Xv = scaler.transform(Xval)
        pred_threshold = model.predict(Xv, verbose=0)
        mse_threshold = np.mean((Xv - pred_threshold)**2, axis=1)
        threshold_source = "validation_records"
    else:
        pred_threshold = model.predict(Xs, verbose=0)
        mse_threshold = np.mean((Xs - pred_threshold)**2, axis=1)
        threshold_source = "training_records_fallback"

    threshold = float(np.percentile(mse_threshold, ai_cfg.threshold_percentile))
    critical_threshold = float(np.percentile(
        mse_threshold, ai_cfg.critical_threshold_percentile
    ))
    # Prevent both thresholds from collapsing on very narrow MSE distributions.
    if not np.isfinite(critical_threshold) or critical_threshold <= threshold:
        critical_threshold = threshold * 1.10 + 1e-12

    model_path, scaler_path, cfg_path = _ae_paths(ai_cfg)
    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    config = {
        "threshold": threshold,
        "critical_threshold": critical_threshold,
        "threshold_percentile": ai_cfg.threshold_percentile,
        "critical_threshold_percentile": ai_cfg.critical_threshold_percentile,
        "threshold_source": threshold_source,
        "window_seconds": ai_cfg.window_seconds,
        "overlap": ai_cfg.overlap,
        "feature_set": ai_cfg.feature_set,
        "max_windows_per_record": int(ai_cfg.max_windows_per_record),
        "n_features": int(n_features),
        "latent_dim": int(latent),
        "baseline_records": used_train,
        "validation_records": used_val,
        "trained_windows": int(len(Xs)),
        "threshold_windows": int(len(mse_threshold)),
        "threshold_mse_median": float(np.median(mse_threshold)),
        "threshold_mse_p95": float(np.percentile(mse_threshold, 95.0)),
        "threshold_mse_p99": float(np.percentile(mse_threshold, 99.0)),
        "final_loss": float(hist.history["loss"][-1]),
        "random_seed": 42,
    }
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    training = pd.DataFrame({
        "epoch": np.arange(1, len(hist.history["loss"])+1),
        "loss": hist.history["loss"],
    })
    if "val_loss" in hist.history:
        training["val_loss"] = hist.history["val_loss"]
    write_report(Path(ai_cfg.model_dir) / "autoencoder_entrenamiento.xlsx", {"Entrenamiento": training})

    if logger:
        logger(
            f"[AI-AE] Autoencoder trained on R{used_train[0] if used_train else '?'}.."
            f"R{used_train[-1] if used_train else '?'} ({len(Xs)} windows). "
            f"Warning threshold={threshold:.6g}; critical threshold={critical_threshold:.6g} "
            f"from {threshold_source} ({len(mse_threshold)} windows)."
        )
    return config


def detect_autoencoder_peaks(result: pd.DataFrame, ai_cfg: AIConfig):
    """Detect anomaly peaks, including the first and last window.

    scipy.signal.find_peaks intentionally ignores endpoints. For bridge records,
    a strong transient can occur in the first/last analysis window, so endpoints
    are evaluated explicitly using the same learned threshold and configured
    prominence/distance criteria. The calibrated critical ratio exported by the
    Autoencoder is used instead of a fixed 1.5 value.
    """
    columns = [
        "Peak", "Window", "Time_s", "Start_s", "End_s",
        "MSE", "Anomaly_Index", "Level", "Above_Threshold",
        "Above_Critical", "Prominence",
        "Dominant_Sensor", "Dominant_Axis",
        "Dominant_Sensor_Contribution_%", "Dominant_Axis_Contribution_%",
        "S1_Contribution_%", "S2_Contribution_%", "S3_Contribution_%",
        "S4_Contribution_%", "S5_Contribution_%",
        "X_Contribution_%", "Y_Contribution_%", "Z_Contribution_%",
    ]
    if result is None or result.empty or "Indice_anomalia" not in result.columns:
        return pd.DataFrame(columns=columns)

    ratio = pd.to_numeric(result["Indice_anomalia"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(ratio)
    safe_ratio = np.where(finite, ratio, -np.inf)
    n = len(safe_ratio)
    if n == 0:
        return pd.DataFrame(columns=columns)

    prominence_min = max(0.0, float(ai_cfg.peak_prominence))
    distance_min = max(1, int(ai_cfg.peak_distance_windows))
    height_min = 1.0 if bool(ai_cfg.peak_above_threshold_only) else -np.inf

    kwargs = {"prominence": prominence_min, "distance": distance_min}
    if bool(ai_cfg.peak_above_threshold_only):
        kwargs["height"] = 1.0
    idx, props = find_peaks(safe_ratio, **kwargs)
    prom_map = {int(i): float(p) for i, p in zip(idx, props.get("prominences", []))}

    # Explicit endpoint candidates. Endpoint prominence is conservatively
    # defined against its only adjacent window.
    endpoint_candidates = []
    if n == 1:
        if np.isfinite(safe_ratio[0]) and safe_ratio[0] >= height_min:
            endpoint_candidates.append((0, float("inf")))
    else:
        for i, neighbor in ((0, 1), (n-1, n-2)):
            if not np.isfinite(safe_ratio[i]):
                continue
            ep_prom = float(safe_ratio[i] - safe_ratio[neighbor])
            if safe_ratio[i] >= height_min and ep_prom >= prominence_min and safe_ratio[i] > safe_ratio[neighbor]:
                endpoint_candidates.append((i, ep_prom))

    selected = {int(i) for i in idx}
    for ep_i, ep_prom in endpoint_candidates:
        conflicts = [j for j in selected if abs(j - ep_i) < distance_min]
        if conflicts:
            best_existing = max(conflicts, key=lambda j: safe_ratio[j])
            if safe_ratio[ep_i] > safe_ratio[best_existing]:
                selected.difference_update(conflicts)
                selected.add(ep_i)
                prom_map[ep_i] = ep_prom
        else:
            selected.add(ep_i)
            prom_map[ep_i] = ep_prom

    idx = np.asarray(sorted(selected), dtype=int)
    if len(idx) == 0:
        return pd.DataFrame(columns=columns)

    starts = pd.to_numeric(result.get("time_start_s", pd.Series(np.arange(len(result)))), errors="coerce").to_numpy(dtype=float)
    ends = pd.to_numeric(result.get("time_end_s", pd.Series(np.arange(len(result)))), errors="coerce").to_numpy(dtype=float)
    times = 0.5 * (starts + ends)
    mse = pd.to_numeric(result.get("MSE_reconstruccion", pd.Series(np.nan, index=result.index)), errors="coerce").to_numpy(dtype=float)

    rows = []
    for n_peak, i in enumerate(idx, start=1):
        val = float(ratio[i])
        src = result.iloc[int(i)]
        crit_ratio = float(src.get("Critical_Ratio", 1.5) or 1.5)
        level = str(src.get("Estado_IA", "")).upper().strip()
        if level not in {"NORMAL", "ALERT", "CRITICAL"}:
            level = "CRITICAL" if val > crit_ratio else ("ALERT" if val > 1.0 else "NORMAL")
        row = {
            "Peak": n_peak,
            "Window": int(i + 1),
            "Time_s": float(times[i]),
            "Start_s": float(starts[i]),
            "End_s": float(ends[i]),
            "MSE": float(mse[i]) if np.isfinite(mse[i]) else np.nan,
            "Anomaly_Index": val,
            "Level": level,
            "Above_Threshold": bool(val > 1.0),
            "Above_Critical": bool(val > crit_ratio),
            "Prominence": float(prom_map.get(int(i), np.nan)),
            "Dominant_Sensor": str(src.get("Dominant_Sensor", "")),
            "Dominant_Axis": str(src.get("Dominant_Axis", "")),
            "Dominant_Sensor_Contribution_%": src.get("Dominant_Sensor_Contribution_%", np.nan),
            "Dominant_Axis_Contribution_%": src.get("Dominant_Axis_Contribution_%", np.nan),
        }
        for c in ("S1_Contribution_%", "S2_Contribution_%", "S3_Contribution_%",
                  "S4_Contribution_%", "S5_Contribution_%",
                  "X_Contribution_%", "Y_Contribution_%", "Z_Contribution_%"):
            row[c] = src.get(c, np.nan)
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)

def analyze_autoencoder_record(engine, group, rec, engine_cfg, ai_cfg: AIConfig, out_folder, logger=None):
    ai_cfg.normalize(engine_cfg.out_dir)
    tf = _tf()
    model_path, scaler_path, cfg_path = _ae_paths(ai_cfg)

    if not (model_path.exists() and scaler_path.exists() and cfg_path.exists()):
        raise RuntimeError("No trained Autoencoder is available. Train the Autoencoder first.")

    model, scaler, meta_cfg = _load_autoencoder_runtime(
        tf, model_path, scaler_path, cfg_path
    )
    if not np.isclose(float(meta_cfg.get("window_seconds", ai_cfg.window_seconds)), ai_cfg.window_seconds) or not np.isclose(float(meta_cfg.get("overlap", ai_cfg.overlap)), ai_cfg.overlap):
        raise ValueError('The window or overlap differs from the Autoencoder model. Retrain or restore the training settings.')
    threshold = float(meta_cfg["threshold"])
    critical_threshold = float(meta_cfg.get("critical_threshold", threshold * 1.5))
    critical_ratio = critical_threshold / max(threshold, 1e-12)

    t, y, fs = prepare_filtered_signal_for_record(engine, group, engine_cfg)
    model_feature_set = meta_cfg.get("feature_set", "legacy")
    X, meta = extract_window_features(
        y, fs, ai_cfg.window_seconds, ai_cfg.overlap,
        feature_set=model_feature_set, fmin=engine_cfg.fmin, fmax=engine_cfg.fmax,
    )
    Xs = scaler.transform(X)
    pred = model.predict(Xs, verbose=0)
    feature_sq_error = (Xs - pred)**2
    mse = np.mean(feature_sq_error, axis=1)

    # Localize the reconstruction error.  The Autoencoder input contains five
    # features per physical channel, ordered S1_X,S1_Y,S1_Z,... Contributions
    # are therefore computed in the same standardized feature space used by the
    # model.  They indicate which sensor/axis dominates the deviation; they are
    # not, by themselves, a damage diagnosis.
    n_channels = y.shape[1]
    feats_per_channel = 5
    expected_features = n_channels * feats_per_channel
    if feature_sq_error.shape[1] != expected_features:
        raise RuntimeError(
            f"Unexpected Autoencoder feature count: {feature_sq_error.shape[1]} "
            f"for {n_channels} channels."
        )
    channel_err = feature_sq_error.reshape(len(feature_sq_error), n_channels, feats_per_channel).sum(axis=2)
    n_sensors = n_channels // 3
    sensor_err = channel_err.reshape(len(channel_err), n_sensors, 3).sum(axis=2)
    axis_err = channel_err.reshape(len(channel_err), n_sensors, 3).sum(axis=1)
    total_err = np.maximum(sensor_err.sum(axis=1, keepdims=True), 1e-12)
    sensor_pct = 100.0 * sensor_err / total_err
    axis_pct = 100.0 * axis_err / np.maximum(axis_err.sum(axis=1, keepdims=True), 1e-12)
    dominant_sensor_idx = np.argmax(sensor_pct, axis=1)
    dominant_axis_idx = np.argmax(axis_pct, axis=1)
    axis_names = np.asarray(["X", "Y", "Z"], dtype=object)

    ratio = mse / max(threshold, 1e-12)
    critical_index = mse / max(critical_threshold, 1e-12)
    state = np.where(mse <= threshold, "NORMAL",
             np.where(mse <= critical_threshold, "ALERT", "CRITICAL"))

    result = meta.copy()
    result.insert(0, 'Registro', rec)
    result["MSE_reconstruccion"] = mse
    result["Threshold_MSE"] = threshold
    result["Critical_Threshold_MSE"] = critical_threshold
    result["Indice_anomalia"] = ratio
    result["Indice_critico"] = critical_index
    result["Critical_Ratio"] = critical_ratio
    result["Estado_IA"] = state
    result["Dominant_Sensor"] = [f"S{i+1}" for i in dominant_sensor_idx]
    result["Dominant_Axis"] = axis_names[dominant_axis_idx]
    result["Dominant_Sensor_Contribution_%"] = sensor_pct[np.arange(len(sensor_pct)), dominant_sensor_idx]
    result["Dominant_Axis_Contribution_%"] = axis_pct[np.arange(len(axis_pct)), dominant_axis_idx]
    for si in range(n_sensors):
        result[f"S{si+1}_Contribution_%"] = sensor_pct[:, si]
    for ai, axis_name in enumerate(("X", "Y", "Z")):
        result[f"{axis_name}_Contribution_%"] = axis_pct[:, ai]
    for ch in range(n_channels):
        si = ch//3 + 1
        axis_name = ("X", "Y", "Z")[ch % 3]
        result[f"S{si}_{axis_name}_Error"] = channel_err[:, ch]

    os.makedirs(out_folder, exist_ok=True)
    xlsx = os.path.join(out_folder, "IA_AUTOENCODER.xlsx")
    write_report(xlsx, {"Ventanas": result})

    peaks = detect_autoencoder_peaks(result, ai_cfg) if ai_cfg.detect_peaks else pd.DataFrame()
    peaks_xlsx = os.path.join(out_folder, "IA_AUTOENCODER_PEAKS.xlsx")
    peaks_csv = os.path.join(out_folder, "IA_AUTOENCODER_PEAKS.csv")
    if ai_cfg.detect_peaks:
        write_report(peaks_xlsx, {"Picos": peaks})
        peaks.to_csv(peaks_csv, index=False, encoding="utf-8-sig")

    sensor_summary_rows = []
    for si in range(n_sensors):
        sname = f"S{si+1}"
        vals = sensor_pct[:, si]
        sensor_summary_rows.append({
            "Sensor": sname,
            "Mean_Contribution_%": float(np.mean(vals)),
            "Median_Contribution_%": float(np.median(vals)),
            "Max_Contribution_%": float(np.max(vals)),
            "Dominant_Windows": int(np.sum(dominant_sensor_idx == si)),
            "Dominant_Above_Threshold_Windows": int(np.sum((dominant_sensor_idx == si) & (ratio > 1.0))),
            "Dominant_Critical_Windows": int(np.sum((dominant_sensor_idx == si) & (ratio > critical_ratio))),
        })
    write_report(os.path.join(out_folder, "IA_AUTOENCODER_SENSOR_SUMMARY.xlsx"),
                 {"Contribución_sensores": pd.DataFrame(sensor_summary_rows)})

    max_i = int(np.argmax(ratio))
    p50 = float(np.percentile(ratio, 50))
    p95 = float(np.percentile(ratio, 95))
    p99 = float(np.percentile(ratio, 99))
    pct_alert = float(100*np.mean(mse > threshold))
    pct_critical = float(100*np.mean(mse > critical_threshold))

    # Robust record-level state: avoids flagging an entire record from a single
    # isolated spike while retaining the maximum ratio for traceability.
    if p95 > critical_ratio or pct_critical >= 5.0:
        robust_state = "CRITICAL"
    elif p95 > 1.0 or pct_alert >= 5.0:
        robust_state = "ALERT"
    else:
        robust_state = "NORMAL"

    summary = {
        "Registro": rec,
        "Ventanas": int(len(result)),
        "MSE_promedio": float(np.mean(mse)),
        "MSE_mediana": float(np.median(mse)),
        "MSE_P95": float(np.percentile(mse, 95)),
        "MSE_max": float(np.max(mse)),
        "Threshold": threshold,
        "Critical_Threshold": critical_threshold,
        "Critical_Ratio": critical_ratio,
        "Indice_promedio": float(np.mean(ratio)),
        "Indice_P50": p50,
        "Indice_P95": p95,
        "Indice_P99": p99,
        "Indice_max": float(np.max(ratio)),
        "Dominant_Sensor_at_Max": f"S{dominant_sensor_idx[max_i]+1}",
        "Dominant_Axis_at_Max": str(axis_names[dominant_axis_idx[max_i]]),
        "Dominant_Sensor_Contribution_at_Max_%": float(sensor_pct[max_i, dominant_sensor_idx[max_i]]),
        "Dominant_Axis_Contribution_at_Max_%": float(axis_pct[max_i, dominant_axis_idx[max_i]]),
        "Pct_ventanas_alerta_critico": pct_alert,
        "Pct_ventanas_critical": pct_critical,
        "Detected_peaks": int(len(peaks)) if ai_cfg.detect_peaks else 0,
        "Alert_peaks": int(np.sum(peaks["Level"].eq("ALERT"))) if ai_cfg.detect_peaks and not peaks.empty else 0,
        "Critical_peaks": int(np.sum(peaks["Level"].eq("CRITICAL"))) if ai_cfg.detect_peaks and not peaks.empty else 0,
        "Estado_global_IA_max": (
            "CRITICAL" if np.max(mse) > critical_threshold else
            "ALERT" if np.max(mse) > threshold else
            "NORMAL"
        ),
        "Estado_global_IA": robust_state,
        "Nota": "Algorithmic indicator; by itself it is not equivalent to a structural damage diagnosis.",
    }
    summary.update(source_metadata(group))
    write_report(os.path.join(out_folder, "IA_AUTOENCODER_RESUMEN.xlsx"), {"Resumen": pd.DataFrame([summary])})

    if logger:
        logger(
            f"[AI-AE] Record {rec}: global={summary['Estado_global_IA']}; "
            f"max event={summary['Estado_global_IA_max']} (index={summary['Indice_max']:.3f}); "
            f"peaks={summary['Detected_peaks']}"
        )
    return result, summary


def analyze_autoencoder_range(engine, groups, engine_cfg, ai_cfg: AIConfig, records=None, logger=None):
    """
    Evaluate a range of records using the trained Autoencoder without retraining
    and export global summary tables and plots (IA_AUTOENCODER_GLOBAL.*).
    """
    ai_cfg.normalize(engine_cfg.out_dir)
    requested = list(records) if records is not None else ai_cfg.analysis_list()
    requested = [int(r) for r in requested if 1 <= int(r) <= len(groups)]
    if not requested:
        raise RuntimeError("No valid analysis records are available.")

    model_path, scaler_path, cfg_path = _ae_paths(ai_cfg)
    if not (model_path.exists() and scaler_path.exists() and cfg_path.exists()):
        raise RuntimeError("No trained Autoencoder is available. Train the Autoencoder first.")

    baseline_set = set(ai_cfg.baseline_list())
    validation_set = set(ai_cfg.validation_list())
    rows = []
    sensor_rows = []

    for pos, rec in enumerate(requested, start=1):
        if logger:
            logger(f"[AI-AE] Global analysis R{rec} ({pos}/{len(requested)})...")
        folder = Path(engine_cfg.out_dir) / f"REGISTRO_{rec:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        result, summary = analyze_autoencoder_record(
            engine, groups[rec-1], rec, engine_cfg, ai_cfg, str(folder), logger=logger
        )
        summary = dict(summary)
        summary["Es_baseline_entrenamiento"] = rec in baseline_set
        summary["Es_validacion_umbral"] = rec in validation_set
        rows.append(summary)

        n_sensors = int(getattr(engine_cfg, "num_sensors", 5) or 5)
        for si in range(1, n_sensors + 1):
            col = f"S{si}_Contribution_%"
            if col in result:
                sensor_rows.append({
                    "Registro": rec,
                    "Sensor": f"S{si}",
                    "Contribucion_media_%": float(pd.to_numeric(result[col], errors="coerce").mean()),
                    "Contribucion_P95_%": float(pd.to_numeric(result[col], errors="coerce").quantile(0.95)),
                })
        # Keep only compact summaries between records; the cached model/scaler
        # remain resident for speed.
        del result
        gc.collect()

    summary_df = pd.DataFrame(rows).sort_values('Registro').reset_index(drop=True)
    sensor_df = pd.DataFrame(sensor_rows)

    out = Path(engine_cfg.out_dir)
    xlsx = out / "IA_AUTOENCODER_GLOBAL.xlsx"
    csv = out / "IA_AUTOENCODER_GLOBAL.csv"
    png = out / "IA_AUTOENCODER_GLOBAL.png"

    cfg_model = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_df = pd.DataFrame([
        {"Parametro": "Analysis records", "Valor": ai_cfg.analysis_records},
        {"Parametro": "Training baseline", "Valor": ai_cfg.baseline_records},
        {"Parametro": "Threshold validation", "Valor": ai_cfg.validation_records},
        {"Parametro": "Window seconds", "Valor": ai_cfg.window_seconds},
        {"Parametro": "Overlap", "Valor": ai_cfg.overlap},
        {"Parametro": "Warning percentile", "Valor": ai_cfg.threshold_percentile},
        {"Parametro": "Critical percentile", "Valor": ai_cfg.critical_threshold_percentile},
        {"Parametro": "Warning threshold MSE", "Valor": cfg_model.get("threshold", np.nan)},
        {"Parametro": "Critical threshold MSE", "Valor": cfg_model.get("critical_threshold", np.nan)},
        {"Parametro": "Threshold source", "Valor": cfg_model.get("threshold_source", "")},
    ])

    write_report(xlsx, {"Resumen_global": summary_df, "Contribucion_sensores": sensor_df, "Configuracion": cfg_df})

    summary_df.to_csv(csv, index=False, encoding="utf-8-sig")

    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 5.6), dpi=130)
    ax = fig.add_subplot(111)
    x = summary_df["Registro"].to_numpy(dtype=int)
    p95 = pd.to_numeric(summary_df["Indice_P95"], errors="coerce").to_numpy(float)
    vmax = pd.to_numeric(summary_df["Indice_max"], errors="coerce").to_numpy(float)
    crit_ratio = pd.to_numeric(summary_df["Critical_Ratio"], errors="coerce").median()
    if not np.isfinite(crit_ratio):
        crit_ratio = 1.5

    ax.plot(x, p95, marker="o", ms=3, lw=1.2, label='P95 anomaly index per record')
    ax.plot(x, vmax, lw=0.8, alpha=0.45, label='Maximum index')
    ax.axhline(1.0, ls="--", lw=1.0, label='Warning threshold')
    ax.axhline(float(crit_ratio), ls=":", lw=1.0, label='Calibrated critical threshold')

    for state, marker_style in (("NORMAL", "o"), ("ALERT", "s"), ("CRITICAL", "^")):
        m = summary_df["Estado_global_IA"].astype(str).str.upper().eq(state).to_numpy()
        if np.any(m):
            ax.scatter(x[m], p95[m], marker=marker_style, s=42, label=state, zorder=4)

    ax.set_xlabel('Record')
    ax.set_ylabel('Anomaly index = MSE / warning threshold')
    ax.set_title('Autoencoder · global record summary')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(png, dpi=220)

    if logger:
        logger(f"[AI-AE] Global Autoencoder summary saved: {xlsx}")

    return summary_df, {
        "excel": str(xlsx),
        "csv": str(csv),
        "png": str(png),
        "records": requested,
    }


# PER-RECORD MODAL FEATURES

MODAL_FEATURE_NAMES = [
    "f1", "f2", "f3",
    "damp1", "damp2", "damp3",
    "mac1", "mac2", "mac3",
    "polos1", "polos2", "polos3",
]


def modal_features_from_excel(xlsx_path):
    df = pd.read_excel(xlsx_path, sheet_name="05_Modos")
    df["Frecuencia_Hz"] = pd.to_numeric(df["Frecuencia_Hz"], errors="coerce")
    df = df[np.isfinite(df["Frecuencia_Hz"]) & (df["Frecuencia_Hz"] > 0)].sort_values("Frecuencia_Hz").head(3).reset_index(drop=True)

    vals = {}
    for i in range(3):
        if i < len(df):
            r = df.iloc[i]
            vals[f"f{i+1}"] = float(r.get("Frecuencia_Hz", np.nan))
            vals[f"damp{i+1}"] = float(r.get("Amortiguamiento_%", np.nan))
            vals[f"mac{i+1}"] = float(r.get("MAC_mediana", np.nan))
            vals[f"polos{i+1}"] = float(r.get("Polos", np.nan))
        else:
            vals[f"f{i+1}"] = np.nan
            vals[f"damp{i+1}"] = np.nan
            vals[f"mac{i+1}"] = np.nan
            vals[f"polos{i+1}"] = np.nan
    return vals


def collect_modal_history(out_dir):
    rows = []
    for rec, p in sorted(modal_paths(out_dir).items()):
        try:
            rec = int(p.parent.name.split("_")[-1])
            vals = modal_features_from_excel(str(p))
            vals["Registro"] = rec
            rows.append(vals)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values('Registro').reset_index(drop=True)
    return df


def _fill_modal(df):
    Xdf = df[MODAL_FEATURE_NAMES].copy()
    for c in Xdf.columns:
        Xdf[c] = pd.to_numeric(Xdf[c], errors="coerce")
        med = Xdf[c].median()
        Xdf[c] = Xdf[c].fillna(0.0 if not np.isfinite(med) else med)
    return Xdf.to_numpy(float)


# LSTM - FIRST MODAL FREQUENCY

def _lstm_paths(ai_cfg):
    d = Path(ai_cfg.model_dir)
    return d/"lstm_f1.keras", d/"lstm_scaler.joblib", d/"lstm_config.json"


def train_lstm(out_dir, ai_cfg: AIConfig, logger=None):
    from lstm_model import train
    return train(out_dir, ai_cfg, collect_modal_history, _tf, logger)


def predict_next_lstm(out_dir, ai_cfg: AIConfig, logger=None):
    from lstm_model import predict
    return predict(out_dir, ai_cfg, collect_modal_history, _tf, logger)


# OPTIONAL POST-ANALYSIS AI HOOK

def run_optional_ai_for_record(engine, group, rec, engine_cfg, ai_cfg: AIConfig, logger=None):
    """Run enabled AI modules with pre-trained models after standard modal analysis."""
    if not ai_cfg.enabled:
        return {}

    ai_cfg.normalize(engine_cfg.out_dir)
    folder = Path(engine_cfg.out_dir) / f"REGISTRO_{rec:03d}"
    folder.mkdir(parents=True, exist_ok=True)

    outputs = {}

    if ai_cfg.use_autoencoder:
        try:
            _, summary = analyze_autoencoder_record(
                engine, group, rec, engine_cfg, ai_cfg, str(folder), logger=logger
            )
            outputs["autoencoder"] = summary
        except Exception as e:
            if logger:
                logger(f"[AI-AE][WARNING] {e}")


    if ai_cfg.use_lstm:
        try:
            df = predict_next_lstm(engine_cfg.out_dir, ai_cfg, logger=logger)
            outputs["lstm"] = df.to_dict("records")[0]
        except Exception as e:
            if logger:
                logger(f"[AI-LSTM][WARNING] {e}")

    if outputs:
        (folder/"IA_RESUMEN.json").write_text(
            json.dumps(outputs, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
    return outputs
