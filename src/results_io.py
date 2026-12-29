"""Result workbook discovery, modal shape loading, and AE/SSI-COV cross-comparison."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def source_metadata(group):
    items = group.get('items', [])
    return {'Archivos_base_datos': ' | '.join(f'S{i}: {Path(str(item.get("path", ""))).name}' for i, item in enumerate(items, 1)),
            'Inicio_base_datos': str(group.get('inicio', '')), 'Fin_base_datos': str(group.get('fin', '')),
            'Fuentes_JSON': json.dumps([{'Sensor': f'S{i}', 'Archivo': str(item.get('path', ''))} for i, item in enumerate(items, 1)], ensure_ascii=False)}


def modal_paths(out_dir):
    """Locate the latest modal results workbook for each processed record."""
    records = {}
    for pattern in ('REGISTRO_*/RESULTADOS_REGISTRO_*.xlsx', 'REGISTRO_*/RESULTS_REGISTRO_*.xlsx'):
        for path in sorted(Path(out_dir).glob(pattern)):
            try:
                rec = int(path.parent.name.rsplit('_', 1)[1])
                previous = records.get(rec)
                key = lambda p: (p.stat().st_mtime_ns, p.name.startswith('RESULTS_'))
                if previous is None or key(path) >= key(previous):
                    records[rec] = path
            except ValueError:
                continue
    return records


def autoencoder_summary(out_dir, groups=()):
    rows = {}
    global_path = Path(out_dir) / 'IA_AUTOENCODER_GLOBAL.xlsx'
    if global_path.exists():
        df = pd.read_excel(global_path, sheet_name='Resumen_global')
        rows.update({int(r['Registro']): r for r in df.to_dict('records')})
    for path in sorted(Path(out_dir).glob('REGISTRO_*/IA_AUTOENCODER_RESUMEN.xlsx')):
        df = pd.read_excel(path)
        for row in df.to_dict('records'):
            rows[int(row['Registro'])] = row
    for rec, row in rows.items():
        if 1 <= rec <= len(groups):
            row.update(source_metadata(groups[rec - 1]))
        if not row.get('Archivos_base_datos') or pd.isna(row.get('Archivos_base_datos')):
            row['Archivos_base_datos'] = 'No conservados: vuelva a escanear la base de datos'
    return pd.DataFrame([rows[r] for r in sorted(rows)])


def read_modal(path):
    """Load SSI-COV frequencies and normalized mode shapes from a record workbook."""
    with pd.ExcelFile(path) as book:
        modes = pd.read_excel(book, sheet_name='05_Modos')
        shape_sheet = next((s for s in ('07_Modal_Shapes_XYZ', '07_Formas_modales') if s in book.sheet_names), None)
        shapes = pd.read_excel(book, sheet_name=shape_sheet) if shape_sheet else pd.DataFrame()
    modes = modes.copy()
    modes['Frecuencia_Hz'] = pd.to_numeric(modes['Frecuencia_Hz'], errors='coerce')
    modes = modes[np.isfinite(modes['Frecuencia_Hz']) & (modes['Frecuencia_Hz'] > 0)].sort_values('Frecuencia_Hz')
    result = []
    for i, (_, row) in enumerate(modes.iterrows(), 1):
        mode = int(row.get('Modo', i))
        vector, labels = None, []
        if {'Mode', 'Sensor', 'X', 'Y', 'Z'}.issubset(shapes):
            subset = shapes[pd.to_numeric(shapes['Mode'], errors='coerce') == mode].copy()
            # Natural ordering also works for S10+.
            subset['_sort'] = subset['Sensor'].astype(str).str.extract(r'(\d+)', expand=False).astype(float)
            subset = subset.sort_values('_sort')
            labels = [(str(r['Sensor']), axis) for _, r in subset.iterrows() for axis in ('X', 'Y', 'Z')]
            values = subset[['X', 'Y', 'Z']].apply(pd.to_numeric, errors='coerce').to_numpy(float).ravel()
            if len(values) and np.isfinite(values).all() and np.linalg.norm(values) > 0 and len(set(labels)) == len(labels):
                vector = values / np.linalg.norm(values)
        result.append({'mode': mode, 'f': float(row['Frecuencia_Hz']), 'v': vector, 'labels': labels})
    return result


def mac(a, b):
    if a is None or b is None or len(a) != len(b):
        return np.nan
    denominator = float(np.dot(a, a) * np.dot(b, b))
    return float(abs(np.dot(a, b))**2 / denominator) if denominator > 0 else np.nan


@dataclass
class ComparisonConfig:
    frequency_change_pct: float = 2.0
    mac_min: float = 0.95
    local_shape_change: float = 0.20
    match_band_pct: float = 20.0
    baseline_min_records: int = 3

    def validate(self):
        if not (0 < self.frequency_change_pct < self.match_band_pct <= 50):
            raise ValueError('The matching band must exceed the frequency-change threshold (maximum 50%).')
        if not (0 < self.mac_min <= 1 and 0 < self.local_shape_change <= 2 and self.baseline_min_records >= 3):
            raise ValueError('MAC: 0–1; local change: 0–2; reference: at least 3 records.')
        return self


def match_modes(reference, candidates, band):
    if not reference or not candidates:
        return []
    cost = np.full((len(reference), len(candidates)), 1e6)
    for i, ref in enumerate(reference):
        for j, cur in enumerate(candidates):
            difference = abs(cur['f'] / ref['f'] - 1) * 100
            if difference <= band:
                similarity = mac(ref['v'], cur['v']) if ref['labels'] == cur['labels'] else np.nan
                cost[i, j] = difference / band + (1 - similarity if np.isfinite(similarity) else 0)
    rr, cc = linear_sum_assignment(cost)
    return [(int(i), int(j)) for i, j in zip(rr, cc) if cost[i, j] < 1e6]


def baseline_families(samples, config):
    if len(samples) < config.baseline_min_records:
        return []
    # A measured reference avoids inventing averaged mode identities.
    anchor = samples[sorted(samples)[len(samples)//2]]
    families = [[] for _ in anchor]
    for rec, sample in samples.items():
        for i, j in match_modes(anchor, sample, config.match_band_pct):
            families[i].append((rec, sample[j]))
    refs = []
    for original, family in zip(anchor, families):
        if len(family) < config.baseline_min_records:
            continue
        frequencies = np.asarray([mode['f'] for _, mode in family])
        f = float(np.median(frequencies))
        frequency_limit = max(config.frequency_change_pct, 3 * 1.4826 * float(np.median(abs(frequencies-f))) / f * 100)
        vectors = [mode['v'] for _, mode in family if mode['v'] is not None and mode['labels'] == original['labels']]
        shape = None
        local_limits = None
        if original['v'] is not None and len(vectors) >= config.baseline_min_records:
            aligned = np.asarray([v * (1 if np.dot(v, original['v']) >= 0 else -1) for v in vectors])
            shape = np.median(aligned, axis=0)
            shape /= np.linalg.norm(shape)
            deviations = abs(aligned - shape)
            local_limits = np.maximum(config.local_shape_change, np.median(deviations, axis=0) + 3*1.4826*np.median(abs(deviations-np.median(deviations, axis=0)), axis=0))
        refs.append({'mode': original['mode'], 'f': f, 'v': shape, 'labels': original['labels'], 'local_limits': local_limits, 'freq_limit': frequency_limit, 'n': len(family)})
    return refs


def compare(out_dir, ae_summary, baseline_records, config=None, logger=None):
    """One record/sensor/axis row: agree only when local SSI shape evidence exists."""
    config = (config or ComparisonConfig()).validate()
    paths = modal_paths(out_dir)
    baseline, failures = {}, []
    for rec in baseline_records:
        if rec in paths:
            try:
                modes = read_modal(paths[rec])
                if modes:
                    baseline[rec] = modes
            except Exception as error:
                failures.append(f'R{rec}: {error}')
    rows = []
    for summary in ae_summary.to_dict('records'):
        rec = int(summary['Registro'])
        # The evaluated record is never its own reference.
        refs = baseline_families({r: m for r, m in baseline.items() if r != rec}, config)
        current = []
        if rec in paths:
            try:
                current = read_modal(paths[rec])
            except Exception as error:
                failures.append(f'R{rec}: {error}')
        ae_path = Path(out_dir) / f'REGISTRO_{rec:03d}' / 'IA_AUTOENCODER.xlsx'
        locations = {}
        if ae_path.exists():
            usecols = ['Indice_anomalia', 'Estado_IA', 'Dominant_Sensor', 'Dominant_Axis']
            windows = pd.read_excel(ae_path, usecols=lambda col: col in usecols)
            if set(usecols).issubset(windows):
                for (sensor, axis), group in windows.groupby(['Dominant_Sensor', 'Dominant_Axis']):
                    index = pd.to_numeric(group['Indice_anomalia'], errors='coerce')
                    if not index.notna().any():
                        continue
                    highest = group.loc[index.idxmax()]
                    locations[(str(sensor), str(axis))] = (str(highest['Estado_IA']), float(index.max()))
        if not locations:
            locations[(str(summary.get('Dominant_Sensor_at_Max', '—')), str(summary.get('Dominant_Axis_at_Max', '—')))] = (str(summary.get('Estado_global_IA_max', 'NORMAL')), float(summary.get('Indice_max', np.nan)))
        evidence = {}
        matches = match_modes(refs, current, config.match_band_pct)
        for i, j in matches:
            ref, cur = refs[i], current[j]
            df = (cur['f'] / ref['f'] - 1) * 100
            usable = ref['v'] is not None and cur['v'] is not None and ref['labels'] == cur['labels']
            similarity = mac(ref['v'], cur['v']) if usable else np.nan
            global_alert = abs(df) >= ref['freq_limit'] or (np.isfinite(similarity) and similarity < config.mac_min)
            if usable:
                aligned = cur['v'] * (1 if np.dot(ref['v'], cur['v']) >= 0 else -1)
                local = abs(aligned-ref['v'])
                for k, location in enumerate(ref['labels']):
                    row = {'mode': cur['mode'], 'df': df, 'mac': similarity, 'local': float(local[k]), 'local_limit': float(ref['local_limits'][k]), 'global_alert': global_alert, 'local_alert': local[k] >= ref['local_limits'][k], 'n': ref['n']}
                    old = evidence.get(location)
                    if old is None or row['local']/row['local_limit'] > old['local']/old['local_limit']:
                        evidence[location] = row
                    if row['local_alert']:
                        locations.setdefault(location, ('SIN DOMINANCIA AE', np.nan))
        global_change = any(abs(current[j]['f']/refs[i]['f']-1)*100 >= refs[i]['freq_limit'] for i, j in matches)
        for (sensor, axis), (level, index) in sorted(locations.items()):
            ev = evidence.get((sensor, axis))
            ae_alert = level in ('ALERT', 'CRITICAL')
            if ev is None:
                state = 'EVIDENCIA INSUFICIENTE'
                indication = 'No localizable con los datos SSI-COV disponibles'
                reason = 'Cambio global de frecuencia; falta forma modal local' if global_change else 'Faltan base suficiente, modo emparejado o formas modales XYZ'
            elif ae_alert and ev['local_alert']:
                state = 'COINCIDENCIA LOCAL'
                indication = 'Potential anomaly: review the sensor measurements'
                reason = 'AE anómalo y cambio local de forma modal SSI-COV'
            elif ae_alert:
                state = 'SOLO AUTOENCODER'
                indication = 'Anomalía AE; SSI-COV no corrobora cambio local'
                reason = 'Cambio modal global' if ev['global_alert'] else 'Sin cambio local sobre el límite'
            elif ev['local_alert']:
                state = 'SOLO SSI-COV'
                indication = 'Cambio modal local; revisar zona del sensor'
                reason = 'Sin ventana AE anómala dominada por este sensor/eje'
            else:
                state = 'SIN COINCIDENCIA ANÓMALA'
                indication = 'Sin indicio conjunto con los límites actuales'
                reason = 'Evidencia disponible por debajo de los límites locales'
            rows.append({'Registro': rec, 'Sensor': sensor, 'Eje': axis, 'AE_nivel_evento': level, 'AE_indice_max_local': index,
                         'SSI_Modo': ev['mode'] if ev else np.nan, 'SSI_Delta_f_%': ev['df'] if ev else np.nan,
                         'SSI_MAC_base': ev['mac'] if ev else np.nan, 'SSI_Cambio_local': ev['local'] if ev else np.nan,
                         'SSI_Limite_local': ev['local_limit'] if ev else np.nan, 'Registros_base': ev['n'] if ev else len(baseline)-(rec in baseline),
                         'Coincidencia': state, 'Anomaly_indicator': indication, 'Evidencia': reason,
                         'AE_flag': bool(ae_alert), 'SSI_local_flag': bool(ev and ev['local_alert']),
                         'SSI_global_flag': bool(ev['global_alert'] if ev else global_change)})
        if logger:
            logger(f'AE / SSI-COV comparison: R{rec}.')
    notes = [{'Parametro': k, 'Valor': v} for k, v in asdict(config).items()]
    notes += [{'Parametro': 'Base solicitada', 'Valor': ', '.join(map(str, baseline_records))}, {'Parametro': 'Base disponible', 'Valor': ', '.join(map(str, sorted(baseline)))},
              {'Parametro': 'Interpretación', 'Valor': 'Indicadores para inspección; no diagnóstico. Cambios ambientales/operacionales pueden alterar frecuencias y formas.'},
              {'Parametro': 'Normalización', 'Valor': 'Formas de norma unitaria, signo alineado; cambio local = diferencia absoluta de componentes XYZ'},
              {'Parametro': 'Límite frecuencia', 'Valor': 'Máximo entre límite configurado y 3 MAD escalada de la base'},
              {'Parametro': 'Emparejamiento', 'Valor': 'Asignación única por frecuencia relativa y MAC; base excluye el propio registro'},
              {'Parametro': 'Limitaciones', 'Valor': 'Sin corrección ambiental, sin localización física más allá de la zona del sensor; AE sensor y eje son dominancias marginales'},
              {'Parametro': 'Incidencias', 'Valor': ' | '.join(failures) or 'Ninguna'}]
    return pd.DataFrame(rows), pd.DataFrame(notes)


def anomaly_rows(comparison):
    """Keep actual AE/local-SSI indicators, including AE with missing SSI evidence.

    Frequency-only changes remain contextual evidence: they cannot identify
    a particular sensor/axis. Ordinary and evidence-only rows are not alerts.
    """
    if comparison.empty:
        return comparison.copy()
    if {'AE_flag', 'SSI_local_flag'}.issubset(comparison):
        mask = comparison['AE_flag'].fillna(False).astype(bool) | comparison['SSI_local_flag'].fillna(False).astype(bool)
    else:
        ae = comparison.get('AE_nivel_evento', pd.Series('', index=comparison.index)).astype(str).str.upper().isin(['ALERT', 'CRITICAL'])
        state = comparison.get('Coincidencia', comparison.get('Agreement', pd.Series('', index=comparison.index))).astype(str).isin(['COINCIDENCIA LOCAL', 'SOLO AUTOENCODER', 'SOLO SSI-COV', 'LOCAL AGREEMENT', 'AUTOENCODER ONLY', 'SSI-COV ONLY'])
        mask = ae | state
    return comparison.loc[mask].drop_duplicates(['Registro', 'Sensor', 'Eje']).reset_index(drop=True)
