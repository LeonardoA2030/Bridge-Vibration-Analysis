"""Chronological one-step validation and recursive multi-step LSTM frequency forecasting."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from _version import __version__
from excel_formatting import write_report

RESULT_COLUMNS = ['Registro', 'Etapa', "Real_f1_Hz", "Predicho_f1_Hz", "Error_Hz", "Error_absoluto_Hz", "APE_%"]


def prepare_history(history, end_record=0):
    if history.empty or not {'Registro', "f1"}.issubset(history):
        raise RuntimeError('No SSI-COV f1 frequencies are available. Process the records first.')
    h = history[["Registro", "f1"]].copy()
    h["Registro"] = pd.to_numeric(h["Registro"], errors="coerce")
    h["f1"] = pd.to_numeric(h["f1"], errors="coerce")
    h = h.dropna(subset=['Registro']).sort_values('Registro')
    if h["Registro"].duplicated().any():
        raise ValueError('The modal history contains duplicate records.')
    if end_record:
        h = h[h["Registro"] <= int(end_record)]
    h = h[np.isfinite(h["f1"]) & (h["f1"] > 0)].copy()
    h["Registro"] = h["Registro"].astype(int)
    if h.empty:
        raise RuntimeError('No valid f1 values are available within the selected cutoff.')
    if end_record and int(h["Registro"].iloc[-1]) != int(end_record):
        raise RuntimeError(f"Record {end_record} has no valid f1 frequency. Select an available record.")
    return h.reset_index(drop=True)


def sequence_windows(history, length):
    """Build sliding input windows over consecutive record indices only."""
    recs, values = history["Registro"].to_numpy(int), history["f1"].to_numpy(float)
    samples, targets, target_records = [], [], []
    for i in range(length, len(values)):
        if np.all(np.diff(recs[i-length:i+1]) == 1):
            samples.append(values[i-length:i])
            targets.append(values[i])
            target_records.append(recs[i])
    return np.asarray(samples, dtype=float).reshape(-1, length), np.asarray(targets, dtype=float), np.asarray(target_records, dtype=int)


def result_table(records, real, predicted, stage):
    real, predicted = np.asarray(real, float), np.asarray(predicted, float)
    error = predicted - real
    ape = np.full(len(real), np.nan)
    valid = np.isfinite(real) & (real != 0) & np.isfinite(predicted)
    ape[valid] = 100 * np.abs(error[valid]) / np.abs(real[valid])
    return pd.DataFrame({"Registro": np.asarray(records, int), "Etapa": stage, "Real_f1_Hz": real, "Predicho_f1_Hz": predicted, "Error_Hz": error, "Error_absoluto_Hz": np.abs(error), "APE_%": ape})


def metrics_table(results):
    rows = []
    for stage, group in results.groupby('Etapa', sort=False):
        valid = group[np.isfinite(group["Real_f1_Hz"]) & np.isfinite(group["Predicho_f1_Hz"])]
        err = valid["Error_Hz"].to_numpy(float)
        ape = valid["APE_%"].to_numpy(float)
        rows.append({"Etapa": stage, "Pares_comparados": len(valid), "MAE_Hz": float(np.mean(np.abs(err))) if len(err) else np.nan, "RMSE_Hz": float(np.sqrt(np.mean(err**2))) if len(err) else np.nan, "MAPE_%": float(np.nanmean(ape)) if np.isfinite(ape).any() else np.nan})
    return pd.DataFrame(rows)


def recursive_forecast(model, scaler, sequence, points):
    window = scaler.transform(np.asarray(sequence, float).reshape(-1, 1)).ravel()
    predictions = []
    for _ in range(points):
        inputs = window.reshape(1, len(window), 1)
        output = model(inputs, training=False) if callable(model) else model.predict(inputs, verbose=0)
        z = float(np.asarray(output).ravel()[0])
        value = float(scaler.inverse_transform([[z]])[0, 0])
        if not np.isfinite(value) or value <= 0:
            raise RuntimeError('The forecast produced a nonphysical frequency. Review the training and reduce the horizon.')
        predictions.append(value)
        # The next step uses the predicted value, never future observations.
        window = np.r_[window[1:], z]
    return np.asarray(predictions)


def train(out_dir, config, collect_history, tensorflow, logger=None):
    config.normalize(out_dir)
    tf = tensorflow()
    tf.keras.utils.set_random_seed(42)
    history = prepare_history(collect_history(out_dir), config.lstm_data_end_record)
    length = int(config.lstm_sequence_length)
    X, y, target_records = sequence_windows(history, length)
    if len(y) < 4:
        raise RuntimeError(f"At least {length + 4} consecutive records with valid f1 are required.")
    nval = min(int(config.lstm_validation_records), len(y) - 3)
    split = len(y) - nval
    train_end = int(target_records[split-1])
    scaler = StandardScaler().fit(history.loc[history["Registro"] <= train_end, ["f1"]].to_numpy(float))
    Xz = scaler.transform(X.reshape(-1, 1)).reshape(-1, length, 1)
    yz = scaler.transform(y.reshape(-1, 1)).ravel()
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(length, 1)), tf.keras.layers.LSTM(32), tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(Xz[:split], yz[:split], validation_data=(Xz[split:], yz[split:]), epochs=config.lstm_epochs, batch_size=min(16, split), shuffle=False, verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)])
    val_pred = scaler.inverse_transform(np.asarray(model.predict(Xz[split:], verbose=0)).reshape(-1, 1)).ravel()
    validation = result_table(target_records[split:], y[split:], val_pred, "VALIDACIÓN (1 PASO)")
    model_dir = Path(config.model_dir)
    model.save(model_dir / "lstm_f1.keras")
    joblib.dump(scaler, model_dir / "lstm_scaler.joblib")
    metadata = {"version": __version__, "model_id": str(uuid4()), "sequence_length": length, "records_used": history.loc[history["Registro"] <= train_end, "Registro"].tolist(), "training_end_record": train_end, "data_end_record": int(history["Registro"].iloc[-1]), "validation_records": target_records[split: ].tolist(), "validation_requested": int(config.lstm_validation_records), "validation_applied": nval, "validation_rows": validation.to_dict("records"), "target": "f1_Hz", "random_seed": 42, "validation_method": "Cronológica, un paso; escalador ajustado solo al entrenamiento"}
    (model_dir / "lstm_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if logger:
        logger(f"LSTM trained through R{train_end}; reserved validation: {nval} records; data through R{metadata['data_end_record']}.")
    return predict(out_dir, config, collect_history, tensorflow, logger)


def baseline_comparison_table(full_history, validation_df, future_df, train_end, cutoff_record):
    """Compare LSTM errors against persistence, moving-average (MA-3/MA-5), and training-mean baselines."""
    clean = prepare_history(full_history)
    series = clean.set_index("Registro")["f1"]
    train_vals = series.loc[series.index <= int(train_end)]
    train_mean = float(train_vals.mean()) if len(train_vals) else np.nan
    rows = []

    def _add(stage_name, model_name, obs, pred):
        obs_a = np.asarray(obs, dtype=float)
        pred_a = np.asarray(pred, dtype=float)
        valid = np.isfinite(obs_a) & np.isfinite(pred_a) & (obs_a != 0)
        if not np.any(valid):
            return
        err = pred_a[valid] - obs_a[valid]
        ape = 100.0 * np.abs(err) / np.abs(obs_a[valid])
        rows.append({
            "Etapa": stage_name,
            "Modelo": model_name,
            "Pares_comparados": int(np.sum(valid)),
            "Sesgo_mHz": float(np.mean(err) * 1000.0),
            "MAE_mHz": float(np.mean(np.abs(err)) * 1000.0),
            "RMSE_mHz": float(np.sqrt(np.mean(err ** 2)) * 1000.0),
            "MAPE_%": float(np.mean(ape)),
        })

    if not validation_df.empty:
        v = validation_df.sort_values("Registro")
        recs = v["Registro"].astype(int).tolist()
        obs = v["Real_f1_Hz"].to_numpy(float)
        _add("VALIDACIÓN (1 PASO)", "LSTM", obs, v["Predicho_f1_Hz"].to_numpy(float))
        _add("VALIDACIÓN (1 PASO)", "Persistence", obs, [series.get(r - 1, np.nan) for r in recs])
        _add("VALIDACIÓN (1 PASO)", "Moving Average (MA-3)", obs, [float(np.mean([series.get(k, np.nan) for k in range(r - 3, r)])) for r in recs])
        _add("VALIDACIÓN (1 PASO)", "Moving Average (MA-5)", obs, [float(np.mean([series.get(k, np.nan) for k in range(r - 5, r)])) for r in recs])
        _add("VALIDACIÓN (1 PASO)", "Training Mean", obs, [train_mean] * len(recs))

    if not future_df.empty:
        f = future_df.sort_values("Registro")
        obs = f["Real_f1_Hz"].to_numpy(float)
        horizon = len(f)
        _add("PRONÓSTICO RECURSIVO", "LSTM", obs, f["Predicho_f1_Hz"].to_numpy(float))
        last_obs = float(series.get(int(cutoff_record), np.nan))
        _add("PRONÓSTICO RECURSIVO", "Persistence", obs, [last_obs] * horizon)
        for k_win, label in ((3, "Recursive MA-3"), (5, "Recursive MA-5")):
            buf = [float(series.get(int(cutoff_record) - k_win + 1 + j, np.nan)) for j in range(k_win)]
            preds = []
            for _ in range(horizon):
                nxt = float(np.mean(buf[-k_win:])) if np.all(np.isfinite(buf[-k_win:])) else np.nan
                preds.append(nxt)
                buf.append(nxt)
            _add("PRONÓSTICO RECURSIVO", label, obs, preds)
        _add("PRONÓSTICO RECURSIVO", "Training Mean", obs, [train_mean] * horizon)

    return pd.DataFrame(rows)


def predict(out_dir, config, collect_history, tensorflow, logger=None):
    config.normalize(out_dir)
    model_dir = Path(config.model_dir)
    required = [model_dir / n for n in ("lstm_f1.keras", "lstm_scaler.joblib", "lstm_config.json")]
    if not all(p.exists() for p in required):
        raise RuntimeError("Train the LSTM before forecasting.")
    meta = json.loads(required[2].read_text(encoding="utf-8"))
    full_history = collect_history(out_dir)
    history = prepare_history(full_history, config.lstm_data_end_record)
    last = int(history["Registro"].iloc[-1])
    trained_end = int(meta.get("training_end_record", max(meta.get("records_used", [0]))))
    selected_end = int(meta.get("data_end_record", trained_end))
    if last < selected_end:
        raise RuntimeError(f"The model used training/validation through R{selected_end}. Retrain to use data only through R{last}.")
    length = int(meta["sequence_length"])
    if length != int(config.lstm_sequence_length):
        raise ValueError(f"The model uses sequence length {length}. Restore that value or retrain to use another sequence length.")
    tail = history.tail(length)
    if len(tail) < length or not np.all(np.diff(tail["Registro"].to_numpy(int)) == 1):
        raise RuntimeError(f"The forecast requires {length} consecutive records through R{last}; some observations are missing.")
    points = int(config.lstm_future_points)
    if config.lstm_prediction_end_record:
        points = int(config.lstm_prediction_end_record) - last
    if not 1 <= points <= 1000:
        raise ValueError('The horizon must contain 1–1000 records after the last observation.')
    tf = tensorflow()
    model = tf.keras.models.load_model(required[0])
    scaler = joblib.load(required[1])
    predicted = recursive_forecast(model, scaler, tail["f1"].to_numpy(float), points)
    records = np.arange(last + 1, last + points + 1)
    actual = full_history.set_index('Registro')["f1"] if not full_history.empty else pd.Series(dtype=float)
    real = pd.to_numeric(actual.reindex(records), errors="coerce").to_numpy(dtype=float, copy=True)
    real[~np.isfinite(real) | (real <= 0)] = np.nan
    future = result_table(records, real, predicted, "PRONÓSTICO RECURSIVO")
    validation = pd.DataFrame(meta.get("validation_rows", []), columns=RESULT_COLUMNS)
    combined = pd.concat([validation, future], ignore_index=True)
    metrics = metrics_table(combined)
    baselines = baseline_comparison_table(full_history, validation, future, trained_end, last)
    context = pd.DataFrame([{"Parametro": k, "Valor": v} for k, v in {"Último registro usado": last, "Entrenamiento hasta": trained_end, "Validación reservada": meta.get("validation_applied", "Modelo anterior: reentrenar"), "Longitud de secuencia": length, "Puntos futuros": points, "Predicción hasta": int(records[-1]), "Validación": "Un paso con datos observados anteriores", "Pronóstico": "Recursivo; cada paso usa la predicción anterior", "Error": "Predicho - real; vacío cuando no existe f1 real", "Fuente": "05_Modos de los Excel SSI-COV; primera frecuencia positiva identificada"}.items()])
    write_report(Path(out_dir) / "IA_LSTM_PREDICCION.xlsx", {"Real_vs_Predicho": combined, "Métricas": metrics, "Baselines": baselines, "Configuración": context})
    # Summary columns kept for compatibility with the results viewer
    future["Ultimo_registro"] = last
    future["Secuencia"] = length
    future["Frecuencia_f1_actual_Hz"] = float(tail["f1"].iloc[-1])
    future["Frecuencia_f1_predicha_siguiente_Hz"] = predicted
    if logger:
        logger(f"LSTM: recursive forecast R{last+1}–R{last+points}; results saved to IA_LSTM_PREDICCION.xlsx.")
    return future
