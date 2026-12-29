"""Channel-component subset selection for single-axis and joint OMA runs."""
from __future__ import annotations

import numpy as np

AXES = ('X', 'Y', 'Z')  # Stable legacy project keys; C1/C2/C3 are displayed.
CHOICES = {
    'C1 + C2 + C3 (joint)': 'XYZ',
    'C1 only (legacy X)': 'X',
    'C2 only (legacy Y)': 'Y',
    'C3 only (legacy Z)': 'Z',
    'C1 + C2': 'XY',
    'C1 + C3': 'XZ',
    'C2 + C3': 'YZ',
}
PLAN = ('X', 'Y', 'Z', 'XYZ')


def normalize(value='XYZ'):
    value = CHOICES.get(str(value), str(value)).upper().strip()
    if value not in CHOICES.values():
        raise ValueError('Choose at least one component: C1, C2, C3 or a joint combination.')
    return value


def label(value):
    value = normalize(value)
    return ' + '.join(f'C{AXES.index(axis)+1}' for axis in value)


def folder(value):
    value = normalize(value)
    return 'JOINT_C1_C2_C3' if value == 'XYZ' else label(value).replace(' + ', '_')


def indices(cfg):
    value = normalize(getattr(cfg, 'analysis_components', 'XYZ'))
    return [3*s + AXES.index(axis) for s in range(int(cfg.num_sensors)) for axis in value]


def select(matrix, cfg):
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != 3*int(cfg.num_sensors):
        raise ValueError('OMA selection requires three input components per configured sensor.')
    chosen = indices(cfg)
    # Preserve the full-input path exactly, avoiding an unnecessary copy.
    return matrix if len(chosen) == matrix.shape[1] else matrix[:, chosen]


def expand_vectors(vectors, cfg):
    """Expand reduced-channel modal vectors to 3N coordinates with NaN for excluded DOFs."""
    chosen = indices(cfg)
    count = 3*int(cfg.num_sensors)
    if len(chosen) == count:
        return vectors
    expanded = []
    for vector in vectors:
        vector = np.asarray(vector).reshape(-1)
        if len(vector) != len(chosen):
            raise ValueError('The estimated modal vector does not match the selected channels.')
        full = np.full(count, np.nan, dtype=vector.dtype)
        full[chosen] = vector
        expanded.append(full)
    return expanded


def same_support(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return len(a) == len(b) and np.array_equal(np.isfinite(a), np.isfinite(b))


def display_variable(app, variable):
    import tkinter as tk
    reverse = {code: name for name, code in CHOICES.items()}
    displayed = tk.StringVar(master=app, value=reverse[normalize(variable.get())])
    active = [False]
    def sync(source, target, mapping):
        if active[0]:
            return
        active[0] = True
        try:
            target.set(mapping[source.get()])
        finally:
            active[0] = False
    variable.trace_add('write', lambda *_: sync(variable, displayed, reverse))
    displayed.trace_add('write', lambda *_: sync(displayed, variable, CHOICES))
    return displayed


def metadata(cfg):
    import channel_mapping as directions
    selected = normalize(getattr(cfg, 'analysis_components', 'XYZ'))
    rows = directions.metadata_rows(cfg)
    for row in rows:
        axis = row['Canal_aplicativo']
        row['Processed_component'] = f'C{AXES.index(axis)+1}'
        row['Used_in_FDD_SSI_COV_SSI_DATA'] = axis in selected
        row['Analysis_components'] = label(selected)
        row['Modal_component_status'] = 'Estimated' if axis in selected else 'Not estimated'
    return rows


def write_plan_summary(root):
    """Combine per-component and joint modal workbooks into a single summary workbook."""
    from pathlib import Path
    import pandas as pd
    root = Path(root)
    modes, data_modes, peaks, sources = [], [], [], []
    for selected in PLAN:
        for path in sorted((root/folder(selected)).glob('REGISTRO_*/RESULTS_REGISTRO_*.xlsx')):
            record = int(path.parent.name.rsplit('_', 1)[1])
            with pd.ExcelFile(path) as book:
                for sheet, rows in [('05_Modos', modes), ('10_SSI_DATA_modes', data_modes), ('02_FDD_picos', peaks)]:
                    if sheet not in book.sheet_names:
                        continue
                    frame = pd.read_excel(book, sheet_name=sheet)
                    for row in frame.to_dict('records'):
                        rows.append({'Analysis': label(selected), 'Record': record,
                                     'Source': str(path), **row})
            sources.append({'Analysis': label(selected), 'Record': record, 'Source': str(path)})
    target = root/'COMPONENT_ANALYSES_SUMMARY.xlsx'
    with pd.ExcelWriter(target, engine='openpyxl') as writer:
        pd.DataFrame(modes).to_excel(writer, sheet_name='SSI_COV_estimates', index=False)
        pd.DataFrame(data_modes).to_excel(writer, sheet_name='SSI_DATA_estimates', index=False)
        pd.DataFrame(peaks).to_excel(writer, sheet_name='FDD_peaks', index=False)
        pd.DataFrame(sources).to_excel(writer, sheet_name='Sources', index=False)
        pd.DataFrame({'Note': [
            'Each component and joint set is identified independently.',
            'Mode numbers are local to each analysis; equal numbers do not establish a modal correspondence.',
            'Physical direction labels reflect the declared mapping and orientation status.',
            'Omitted components are not estimated; blank values are not zero amplitudes.',
            'Internal MAC does not confirm the installation axes.',
            'SSI-DATA is an additional method; the Cost-effective article uses FDD.',
        ]}).to_excel(writer, sheet_name='Interpretation', index=False)
    return target


def overview(panel, collection, method, cfg):
    """Show the four independent solutions from one record/window together."""
    import pandas as pd
    import re
    from plot_export import set_joint_cov_heading
    from gui_theme import palette_for
    p = palette_for(panel)
    panel.reset()
    panel.fig.clear()
    axes = panel.fig.subplots(2, 2)
    panel.ax = axes.flat[0]
    for axis, (scope, result) in zip(axes.flat, collection):
        if method == 'FDD':
            curves = result.get('fdd_curvas', pd.DataFrame())
            for column in curves:
                if str(column).startswith('SV'):
                    axis.semilogy(curves['Frecuencia_Hz'], curves[column], lw=1, label=column)
            axis.set_ylabel('Singular value')
        else:
            key = 'polos' if method == 'SSI-COV' else 'ssi_data_polos'
            poles = result.get(key, pd.DataFrame())
            if len(poles):
                stable = poles['Estable'].astype(str).str.lower().isin(['true', '1', '1.0'])
                for frame, color, size, alpha, name in [
                    (poles[~stable], p['blue'], 9, 0.25, 'Unstable poles'),
                    (poles[stable], p['yellow'], 22, 1, 'Stable poles')]:
                    if len(frame):
                        axis.scatter(frame['Frecuencia_Hz'], frame['Orden'],
                                     color=color, s=size, alpha=alpha, linewidths=0, label=name)
            axis.set_ylim(0, cfg.ordmax+3)
            axis.set_ylabel('Model order')
        axis.set_xlim(cfg.fmin, cfg.fmax)
        if method == "FDD":
            from fdd_labels import label_peaks
            label_peaks(axis, result.get("fdd_curvas"), result.get("fdd"), max_labels=8)
        axis.set_xlabel('Frequency (Hz)')
        selected = result.get('analysis_components', 'XYZ')
        import channel_mapping as directions
        suffix = '' if selected == 'XYZ' else ' · ' + directions.short_channel_label(selected, directions.mapping_from_config(cfg))
        record_number = result.get('registro', '')
        axis.set_title(f'{method} · Registro {record_number}{suffix}', fontsize=12)
        if method == 'SSI-COV' and scope.endswith(' · ' + label('XYZ')):
            record = re.match(r'^R(\d+)\s*·', scope)
            if record:
                set_joint_cov_heading(axis, record.group(1))
        axis.grid(alpha=0.15)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8, loc='upper right')
        panel._dark_axes(axis)
    panel.fig.tight_layout(pad=1.3)
    if method == "FDD":
        from fdd_labels import layout_labels
        layout_labels(panel.fig)
    panel.canvas.draw_idle()


def write_window_summary(root, collection):
    from pathlib import Path
    import pandas as pd
    target = Path(root)/'FOUR_TIME_WINDOW_RESULTS.xlsx'
    with pd.ExcelWriter(target, engine='openpyxl') as writer:
        for key, sheet in [('modos', 'SSI_COV'), ('ssi_data_modos', 'SSI_DATA'),
                           ('fdd', 'FDD'), ('ssi_cov_vs_data', 'COV_DATA_validation'),
                           ('modal_shapes_xyz', 'COV_shapes'), ('ssi_data_shapes_xyz', 'DATA_shapes')]:
            frames = []
            for scope, result in collection:
                frame = result.get(key)
                if frame is not None and len(frame):
                    frame = frame.copy()
                    frame.insert(0, 'Analysis', scope)
                    frames.append(frame)
            (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()).to_excel(writer, sheet_name=sheet, index=False)
        pd.DataFrame([{'Analysis': scope, 'Workbook': result.get('window_excel', ''),
                       'Status': 'Completed' if result else 'Failed'} for scope, result in collection]).to_excel(writer, sheet_name='Sources', index=False)
        pd.DataFrame({'Note':[
            'The same synchronized, calibrated and filtered interval is used in all four calculations.',
            'Each input set is identified independently; local mode numbers do not establish correspondence.',
            'Excluded modal components are not estimated and remain blank.',
        ]}).to_excel(writer, sheet_name='Interpretation', index=False)
    return target
