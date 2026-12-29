"""Notebook views for browsing joint and single-component OMA results."""
from __future__ import annotations

from pathlib import Path
import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
import component_selection as components
import channel_mapping as directions


TABLES = (
    ('results_tree', 'SSI-COV Modes', ('Record', 'Mode', 'Frequency_Hz', 'Period_s', 'Damping_%', 'Median_MAC', 'Poles', 'Cluster')),
    ('results_data_tree', 'SSI-DATA Modes', ('Record', 'Mode', 'Frequency_Hz', 'Period_s', 'Damping_%', 'Median_MAC', 'Poles', 'Cluster')),
    ('results_data_ordered_tree', 'SSI-DATA Validation', ('Record', 'Structural_Mode', 'COV_Frequency_Hz', 'DATA_Frequency_Hz', 'Difference_%', 'MAC_COV_DATA', 'Result', 'COV_Damping_%', 'DATA_Damping_%', 'DATA_Poles', 'DATA_Cluster')),
    ('results_fdd_tree', 'FDD Results', ('Record', 'FDD_Mode', 'SV', 'Frequency_Hz', 'Period_s', 'Singular_PSD')),
    ('results_shapes_tree', 'Modal Shapes', ('Record', 'Mode', 'Frequency_Hz', 'Sensor', 'X', 'Y', 'Z')),
    ('results_global_tree', 'Across-record Modes', ('Global_Mode', 'Median_Frequency_Hz', 'Period_s', 'Median_Damping_%', 'Records_Support', 'Persistence_%', 'Observations', 'Std_f_Hz', 'CV_f_%', 'Median_MAC', 'Cross_Record_MAC', 'FDD_Support', 'FDD_Median_Hz', 'FDD_vs_SSI_Error_%', 'Total_Poles')),
    ('results_definitive_tree', 'Definitive Modes', ('Structural_Mode', 'Median_Frequency_Hz', 'Period_s', 'Median_Damping_%', 'Records_Support', 'Persistence_%', 'CV_f_%', 'Cross_Record_MAC', 'FDD_SV1_SV2_Support', 'FDD_Validation_%', 'SSI_DATA_Validated', 'SSI_DATA_Validation_%', 'Status', 'Original_Global_Mode')),
    ('results_definitive_shapes_tree', 'Definitive Shapes', ('Structural_Mode', 'Frequency_Hz', 'Sensor', 'X', 'Y', 'Z', 'Shape_Records', 'Original_Global_Mode')),
)


def build_tables(notebook, include_totals=True):
    trees = {}
    for name, title, columns in (TABLES if include_totals else TABLES[:5]):
        page = ttk.Frame(notebook)
        notebook.add(page, text=title)
        page.rowconfigure(0, weight=1)
        page.columnconfigure(0, weight=1)
        tree = ttk.Treeview(page, columns=columns, show='headings')
        for column in columns:
            tree.heading(column, text=column)
            tree.column(column, width=145, minwidth=90, anchor='center')
        tree.grid(row=0, column=0, sticky='nsew')
        vertical = ttk.Scrollbar(page, orient='vertical', command=tree.yview)
        horizontal = ttk.Scrollbar(page, orient='horizontal', command=tree.xview)
        vertical.grid(row=0, column=1, sticky='ns')
        horizontal.grid(row=1, column=0, sticky='ew')
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        trees[name] = tree
    return trees


def build_charts(notebook, panel_type):
    page = ttk.Frame(notebook)
    notebook.add(page, text='Charts')
    methods = ttk.Notebook(page)
    methods.pack(fill='both', expand=True)
    plots = {}
    for method in ('SSI-COV', 'SSI-DATA', 'FDD'):
        frame = ttk.Frame(methods)
        methods.add(frame, text=method)
        panel = panel_type(frame)
        panel.pack(fill='both', expand=True)
        plots[method] = panel
    return plots


def build_components(app, parent, panel_type):
    app.component_results_nb = ttk.Notebook(parent)
    app.component_results_nb.pack(fill='both', expand=True)
    app.component_result_tabs = {}
    app.component_result_tables = {}
    app.component_result_plots = {}
    app.component_result_notes = {}
    for selected in components.PLAN[:3]:
        page = ttk.Frame(app.component_results_nb)
        app.component_results_nb.add(page, text=components.label(selected))
        app.component_result_tabs[selected] = page
        controls = ttk.Frame(page)
        controls.pack(fill='x', pady=4)
        ttk.Button(controls, text='Open component Excel', command=lambda value=selected: open_saved(app, value)).pack(side='left', padx=4)
        ttk.Button(controls, text='Open component folder', command=lambda value=selected: open_saved(app, value, folder=True)).pack(side='left', padx=4)
        note = tk.StringVar(master=app, value='Load saved analyses to view this component.')
        app.component_result_notes[selected] = note
        ttk.Label(page, textvariable=note, wraplength=1250).pack(fill='x', padx=6)
        notebook = ttk.Notebook(page)
        notebook.pack(fill='both', expand=True, pady=4)
        app.component_result_plots[selected] = build_charts(notebook, panel_type)
        app.component_result_tables[selected] = build_tables(notebook, include_totals=False)


def component_title(selected, cfg):
    return directions.short_channel_label(selected, directions.mapping_from_config(cfg))


def refresh_labels(app, cfg):
    if not hasattr(app, 'component_result_tabs'):
        return
    for selected, page in app.component_result_tabs.items():
        app.component_results_nb.tab(page, text=component_title(selected, cfg))
    mapping = directions.mapping_from_config(cfg)
    for trees in [app.total_result_tables, *app.component_result_tables.values()]:
        for name in ('results_shapes_tree', 'results_definitive_shapes_tree'):
            if name not in trees:
                continue
            for axis in directions.AXES:
                physical = mapping[axis]
                global_axis = {'Longitudinal': 'X', 'Transversal': 'Y', 'Vertical': 'Z'}.get(physical)
                title = global_axis if global_axis else components.label(axis)
                trees[name].heading(axis, text=title)


def draw_single(panel, result, method, selected, cfg):
    from gui_theme import palette_for
    from plot_export import set_joint_cov_heading
    panel.reset()
    panel.fig.clear()
    axis = panel.fig.add_subplot(111)
    panel.ax = axis
    palette = palette_for(panel)
    if method == 'FDD':
        curves = result.get('fdd_curvas', pd.DataFrame())
        if 'Frecuencia_Hz' in curves:
            for column in curves:
                if str(column).startswith('SV'):
                    axis.semilogy(curves['Frecuencia_Hz'], curves[column], lw=1.3, label=column)
        axis.set_ylabel('Singular value')
    else:
        poles = result.get('polos' if method == 'SSI-COV' else 'ssi_data_polos', pd.DataFrame())
        if len(poles):
            stable = poles['Estable'].astype(str).str.lower().isin(['true', '1', '1.0'])
            for frame, color, size, alpha, name in (
                (poles[~stable], palette['blue'], 10, 0.25, 'Unstable poles'),
                (poles[stable], palette['yellow'], 24, 1, 'Stable poles'),
            ):
                if len(frame):
                    axis.scatter(frame['Frecuencia_Hz'], frame['Orden'], color=color,
                                 s=size, alpha=alpha, linewidths=0, label=name)
        axis.set_ylim(0, cfg.ordmax + 3)
        axis.set_ylabel('Model order')
    record = result.get('registro', '')
    label = 'Joint C1 + C2 + C3' if selected == 'XYZ' else component_title(selected, cfg)
    axis.set_title((f'FDD · Registro {record}' if method == 'FDD' and selected == 'XYZ' else
                    f'{method} · Registro {record} · {label}'), fontsize=12)
    if method == 'SSI-COV' and selected == 'XYZ' and record:
        set_joint_cov_heading(axis, record)
    axis.set_xlim(cfg.fmin, cfg.fmax)
    if method == "FDD":
        from fdd_labels import label_peaks
        label_peaks(axis, result.get("fdd_curvas"), result.get("fdd"))
    axis.set_xlabel('Frequency (Hz)')
    axis.grid(alpha=0.15)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(fontsize=9, loc='upper right')
    else:
        axis.text(0.5, 0.5, 'No saved result for this analysis.', transform=axis.transAxes,
                  ha='center', va='center')
    panel._dark_axes(axis)
    panel.fig.tight_layout(pad=1.3)
    if method == "FDD":
        from fdd_labels import layout_labels
        layout_labels(panel.fig)
    panel.canvas.draw_idle()


def split_collection(collection):
    grouped = {selected: [] for selected in components.PLAN}
    for index, (scope, result) in enumerate(collection):
        selected = result.get('analysis_components')
        if not selected and len(collection) == 4:
            selected = components.PLAN[index]
        if selected in grouped:
            grouped[selected].append((scope, result))
    return grouped


def populate(app, collection, cfg, scope):
    grouped = split_collection(collection)
    app._populate_results_collection(grouped['XYZ'], scope_label=scope + ' · joint inputs')
    for selected in components.PLAN[:3]:
        app._populate_results_collection(
            grouped[selected], scope_label=scope + ' · ' + component_title(selected, cfg),
            trees=app.component_result_tables[selected], note=app.component_result_notes[selected])
    refresh_labels(app, cfg)
    for selected, plots in [('XYZ', app.total_result_plots), *app.component_result_plots.items()]:
        result = grouped[selected][-1][1] if grouped[selected] else {}
        for method, panel in plots.items():
            panel.render(lambda target, r=result, m=method, s=selected: draw_single(target, r, m, s, cfg))


def resolve_root(directory):
    root = Path(directory)
    if root.name in {components.folder(selected) for selected in components.PLAN}:
        root = root.parent
    if any((root / components.folder(selected)).is_dir() for selected in components.PLAN):
        return root
    candidates = [path for path in root.iterdir() if path.is_dir()
                  and any((path / components.folder(s)).is_dir() for s in components.PLAN)]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError('Select the analysis folder containing C1, C2, C3 and JOINT_C1_C2_C3.')


def saved_records(root):
    records = set()
    for selected in components.PLAN:
        for workbook in (Path(root) / components.folder(selected)).glob('REGISTRO_*/RESULTS_REGISTRO_*.xlsx'):
            records.add(int(workbook.parent.name.rsplit('_', 1)[1]))
    return sorted(records)


def open_saved(app, selected, folder=False):
    grouped = split_collection(getattr(app, '_four_results', []))
    result = grouped[selected][-1][1] if grouped[selected] else {}
    filename = result.get('window_excel') or result.get('excel')
    if filename:
        path = Path(filename).parent if folder else Path(filename)
    else:
        root = app._v('component_output_root', '').get().strip()
        if not root:
            messagebox.showinfo('Results', 'Load saved component analyses first.')
            return
        path = Path(root) / components.folder(selected) / f'REGISTRO_{app.current_record():03d}'
        if not folder:
            path = path / f'RESULTS_REGISTRO_{app.current_record():03d}.xlsx'
    if not path.exists():
        messagebox.showinfo('Results', 'No saved result is available for this component and record.')
        return
    os.startfile(str(path))
