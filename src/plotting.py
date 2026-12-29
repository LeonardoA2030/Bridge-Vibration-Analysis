"""Interactive Matplotlib plotting helpers with hover readouts."""
from __future__ import annotations
import numpy as np
import pandas as pd
from gui_theme import palette_for

TEXT = '#E6EDF7'
BLUE = '#39A5DB'
YELLOW = '#E1AC48'
RED = '#D96B67'
GREEN = '#6EA684'
PURPLE = '#AAA1CA'


def number(value, digits=3):
    try:
        value = float(value)
        return f'{value:.{digits}f}' if np.isfinite(value) else '—'
    except (TypeError, ValueError):
        return '—'


def stage_name(value):
    text = str(value)
    if 'RECURSIV' in text.upper():
        return 'Recursive forecast'
    if 'VALID' in text.upper():
        return 'One-step validation'
    return text


def empty(panel, message):
    ax = panel.reset()
    ax.text(0.5, 0.5, message, ha='center', va='center', transform=ax.transAxes, color=TEXT)
    panel.draw()


def cursor_card(panel, ax, x, y, rows, describe, guides=None):
    """One handler covers all series; nearest points are found in screen pixels."""
    annotation = ax.annotate('', xy=(0, 0), xytext=(14, 14), textcoords='offset points',
                             color=palette_for(panel)['text'], fontsize=12, zorder=30,
                             bbox=dict(boxstyle='round,pad=.6', fc=palette_for(panel)['input'], ec=palette_for(panel)['border'], alpha=0.98))
    annotation.set_visible(False)
    points = np.c_[np.asarray(x, float), np.asarray(y, float)]
    valid = np.isfinite(points).all(axis=1)
    if ax.get_yscale() == 'log':
        valid &= points[:, 1] > 0
    guide_rows = [] if guides is None else guides
    guide_frequencies = np.array([r['Frecuencia_Hz'] for r in guide_rows], float)

    def hide(event=None):
        if annotation.get_visible():
            annotation.set_visible(False)
            panel.canvas.draw_idle()

    def motion(event):
        if event.inaxes != ax or event.x is None or event.y is None or panel.toolbar.mode:
            hide()
            return
        distance = np.array([])
        if valid.any():
            displayed = ax.transData.transform(points[valid])
            distance = np.linalg.norm(displayed - [event.x, event.y], axis=1)
        if len(distance) and distance.min() <= 12:
            index = np.flatnonzero(valid)[int(np.argmin(distance))]
            annotation.xy = tuple(points[index])
            value = describe(rows.iloc[index])
        elif len(guide_frequencies):
            guide_x = ax.get_xaxis_transform().transform(np.c_[guide_frequencies, np.zeros(len(guide_frequencies))])[:, 0]
            separation = np.abs(guide_x-event.x)
            nearest = int(np.argmin(separation))
            if separation[nearest] > 6:
                hide()
                return
            # Almost coincident SSI/FDD guides are reported together rather
            # than hiding a saved frequency behind another method's line.
            candidates = np.flatnonzero(separation <= min(6, separation[nearest]+1.25))
            selected = sorted(candidates, key=lambda i: separation[i])[: 4]
            annotation.xy = (guide_frequencies[nearest], event.ydata)
            value = '\n'.join(f"{guide_rows[i]['Source']}: {guide_frequencies[i]:.5f} Hz" for i in selected)
        else:
            hide()
            return
        right = event.x > (ax.bbox.x0 + ax.bbox.x1) / 2
        top = event.y > (ax.bbox.y0 + ax.bbox.y1) / 2
        annotation.set_position((-16 if right else 16, -16 if top else 16))
        annotation.set_ha('right' if right else 'left')
        annotation.set_va('top' if top else 'bottom')
        annotation.set_text(value)
        annotation.set_visible(True)
        panel.canvas.draw_idle()

    panel._plot_connections.append(panel.canvas.mpl_connect('motion_notify_event', motion))
    panel._plot_connections.append(panel.canvas.mpl_connect('figure_leave_event', hide))
    panel._cursor_annotation = annotation


def _log_limits(ax, values):
    positive = np.asarray(values, float)
    positive = positive[np.isfinite(positive) & (positive > 0)]
    ax.set_yscale('log')
    if len(positive):
        ax.set_ylim(float(positive.min()) * 0.65, float(positive.max()) * 1.4)


def draw_autoencoder(panel, df, peaks, rec, scale='Full', thresholds=True, show_peaks=True, metric='Normalized index'):
    if df.empty:
        empty(panel, 'Analyze this record or load its Autoencoder results.')
        return
    ax = panel.reset()
    raw = metric in ('Reconstruction MSE', 'MSE de reconstrucción')
    robust = scale in ('Robust (P99)', 'Robusta (P99)')
    logarithmic = scale in ('Logarithmic', 'Logarítmica')
    label = 'Robust (P99)' if robust else 'Logarithmic' if logarithmic else 'Full'
    x = 0.5 * (pd.to_numeric(df['time_start_s']) + pd.to_numeric(df['time_end_s']))
    y = pd.to_numeric(df['MSE_reconstruccion' if raw else 'Indice_anomalia'], errors='coerce')
    warning = float(pd.to_numeric(df['Threshold_MSE'], errors='coerce').median()) if raw else 1.0
    critical = float(pd.to_numeric(df['Critical_Threshold_MSE' if raw else 'Critical_Ratio'], errors='coerce').median())
    finite = y[np.isfinite(y)]
    if finite.empty:
        empty(panel, 'This record has no valid reconstruction-error values.')
        return
    cap = max(float(np.percentile(finite, 99))*1.15, critical*1.15, warning*1.25, np.finfo(float).eps)
    displayed = y.clip(upper=cap) if robust else y.copy()
    if logarithmic:
        displayed = displayed.where(displayed > 0)
    ax.plot(x, displayed, color=BLUE, marker='o', markersize=2.4, lw=0.9,
            label='Reconstruction MSE' if raw else 'Anomaly index')
    if thresholds:
        ax.axhline(warning, ls='--', color=YELLOW, lw=1.2, label='Warning threshold')
        ax.axhline(critical, ls='--', color=RED, lw=1.2, label='Calibrated critical threshold')
    if show_peaks and not peaks.empty:
        for level, color, name in [('NORMAL', '#9FACBC', 'Normal peaks'), ('ALERT', YELLOW, 'Alert peaks'), ('CRITICAL', RED, 'Critical peaks')]:
            subset = peaks[peaks['Level'].astype(str).str.upper() == level]
            values = pd.to_numeric(subset['MSE' if raw else 'Anomaly_Index'], errors='coerce')
            if robust:
                values = values.clip(upper=cap)
            if logarithmic:
                values = values.where(values > 0)
            if len(subset):
                ax.scatter(subset['Time_s'], values, marker='o', color=color, edgecolors='#DCE4EC',
                           linewidths=0.45, s=36, zorder=5, label=name)
    if logarithmic:
        _log_limits(ax, np.r_[finite.values, warning, critical])
    elif robust:
        ax.set_ylim(0, cap*1.06)
        mask = y > cap
        if mask.any():
            ax.scatter(x[mask], displayed[mask], marker='o', s=45, facecolors='none', edgecolors=RED, zorder=8)
            ax.text(0.01, 0.97, f'{mask.sum()} values above the display limit · actual maximum: {float(finite.max()):.5g}',
                    transform=ax.transAxes, va='top', color=TEXT, fontsize=9)
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Reconstruction MSE' if raw else 'Anomaly index (MSE / warning threshold)')
    ax.set_title(f'Autoencoder · Record {rec} · {label}', fontsize=12)
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.legend(loc='upper right', fontsize=9)

    def describe(row):
        return (f"Window: {number(row.get('time_start_s'),2)}–{number(row.get('time_end_s'),2)} s\n"
                f"Reconstruction MSE: {number(row.get('MSE_reconstruccion'),6)}\n"
                f"Normalized index: {number(row.get('Indice_anomalia'),4)}\n"
                f"Level: {row.get('Estado_IA','—')}\n"
                f"Dominant sensor: {row.get('Dominant_Sensor','—')} ({number(row.get('Dominant_Sensor_Contribution_%'),1)} %)\n"
                f"Dominant axis: {row.get('Dominant_Axis','—')} ({number(row.get('Dominant_Axis_Contribution_%'),1)} %)")
    cursor_card(panel, ax, x, displayed, df, describe)
    panel.draw()


def draw_summary(panel, summary, sensor_summary=None, current=None):
    """One full-size evolution graph. Gaps in saved records remain gaps."""
    if summary.empty:
        empty(panel, 'Refresh Autoencoder results to view the record summary.')
        return
    ax = panel.reset()
    data = summary.sort_values('Registro').drop_duplicates('Registro', keep='last').copy()
    timeline = data.set_index('Registro').reindex(range(int(data['Registro'].min()), int(data['Registro'].max())+1))
    p95 = pd.to_numeric(timeline['Indice_P95'], errors='coerce')
    maximum = pd.to_numeric(timeline['Indice_max'], errors='coerce')
    ax.plot(timeline.index, p95.where(p95 > 0), 'o-', color=BLUE, ms=3.5, lw=1.1, label='P95 per record')
    ax.plot(timeline.index, maximum.where(maximum > 0), 'o-', color=PURPLE, ms=2.6, lw=0.85, alpha=0.85, label='Point maximum')
    ax.axhline(1, color=YELLOW, ls='--', lw=1.2, label='Warning threshold')
    _log_limits(ax, np.r_[p95.values, maximum.values, 1])
    ax.set_title('Anomaly evolution across records', fontsize=12)
    ax.set_xlabel('Record')
    ax.set_ylabel('Normalized anomaly index · logarithmic scale')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(alpha=0.18, linewidth=0.6, which='major')
    rows = pd.concat([data.assign(_series='P95 per record', _value=data['Indice_P95']),
                      data.assign(_series='Point maximum', _value=data['Indice_max'])], ignore_index=True)
    cursor_card(panel, ax, rows['Registro'], rows['_value'], rows,
                lambda r: f"Record: {int(r['Registro'])}\n{r['_series']}: {number(r['_value'],5)}\n"
                          f"Record level: {r.get('Estado_global_IA','—')}\nWindows: {r.get('Ventanas','—')}")
    panel.draw()


def draw_lstm(panel, history, results, cutoff):
    ax = panel.reset()
    if history.empty:
        empty(panel, 'Process SSI-COV records to obtain the f1 history.')
        return
    h = history.set_index('Registro')['f1'].reindex(range(int(history['Registro'].min()), int(history['Registro'].max())+1))
    ax.plot(h.index, h.values, color=BLUE, marker='o', ms=3, lw=1, label='Observed f1 (SSI-COV)')
    hover_rows = [history.copy().assign(_series='Observed f1 (SSI-COV)', _value=history['f1'])]
    if not results.empty:
        for stage, group in results.groupby('Etapa', sort=False):
            name = stage_name(stage)
            ax.plot(group['Registro'], group['Predicho_f1_Hz'], '--o',
                    color=YELLOW if name == 'Recursive forecast' else GREEN, ms=4, lw=1.1, label=name)
        hover_rows.append(results.assign(_series=results['Etapa'].map(stage_name), _value=results['Predicho_f1_Hz']))
    if cutoff:
        ax.axvline(cutoff, ls=':', color=PURPLE, lw=1.1, label=f'Data cutoff: R{cutoff}')
    ax.set_title('LSTM · observed and predicted f1', fontsize=12)
    ax.set_xlabel('Record')
    ax.set_ylabel('Frequency f1 (Hz)')
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.legend(fontsize=9)
    rows = pd.concat(hover_rows, ignore_index=True)

    def describe(row):
        text = f"Record: {int(row['Registro'])}\n{row['_series']}\nf1: {number(row['_value'],6)} Hz"
        if row['_series'] != 'Observed f1 (SSI-COV)':
            text += (f"\nObserved f1: {number(row.get('Real_f1_Hz'),6)} Hz"
                     f"\nError (predicted − observed): {number(row.get('Error_Hz'),6)} Hz"
                     f"\nAPE: {number(row.get('APE_%'),3)} %")
        return text
    cursor_card(panel, ax, rows['Registro'], rows['_value'], rows, describe)
    panel.draw()


def frequency_labels(panel, frequencies):
    """Legacy entry point: the graph now uses hover values."""
    return None


def draw_ssi_data(panel, poles, frequencies, record, limits=None):
    ax = panel.reset()
    panel._article_heading = f'Modal identification SSI-DATA · Record {record}'
    if poles is None or poles.empty:
        empty(panel, 'No SSI-DATA poles are available for this record.')
        return
    stable = poles['Estable'].astype(str).str.lower().isin(['true', '1']) if 'Estable' in poles else pd.Series(False, index=poles.index)
    for mask, color, name in [(~stable, '#4786B0', 'Unstable poles'), (stable, YELLOW, 'Stable poles')]:
        ax.scatter(poles.loc[mask, 'Frecuencia_Hz'], poles.loc[mask, 'Orden'], s=12, alpha=0.65, color=color, label=name)
    for index, f in enumerate(frequencies):
        ax.axvline(f, color=BLUE, ls='--', alpha=0.35, lw=0.8,
                   label='SSI-DATA frequencies' if index == 0 else '_nolegend_')
    ax._frequency_values = list(frequencies)
    if limits:
        ax.set_xlim(*limits)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Model order')
    ax.set_title(f'SSI-DATA · Record {record}', fontsize=12)
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.legend(loc='upper left', fontsize=9)

    def describe(row):
        status = 'Stable' if str(row.get('Estable', '')).lower() in ('true', '1') else 'Unstable'
        text = f"Frequency: {number(row.get('Frecuencia_Hz'),4)} Hz\nModel order: {row.get('Orden','—')}\n{status} pole"
        damping = row.get('Amortiguamiento_%')
        if damping is not None:
            text += f"\nDamping: {number(damping,3)} %"
        if frequencies:
            closest = min(frequencies, key=lambda f: abs(f-float(row['Frecuencia_Hz'])))
            text += f"\nNearest identified frequency: {closest:.4f} Hz"
        return text
    cursor_card(panel, ax, poles['Frecuencia_Hz'], poles['Orden'], poles, describe)
    panel.draw()
