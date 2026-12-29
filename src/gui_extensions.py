"""Results-tab layout mixin and interactive export toolbar for Matplotlib panels."""
from __future__ import annotations

import json
import pickle
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import pandas as pd

import ml_models as ai
import oma_engine as eng
import plotting as plots
import results_io as repo
from gui_theme import palette_for
from plot_export import readable_figure, layout_stabilization, export_figure, export_article_figure
from publication_style import stabilization_axes, method_name
from excel_formatting import write_report, format_workbook

PlotPanel = None


class FixedPane(ttk.Frame):
    """Weighted two-pane grid container without draggable sashes."""
    def __init__(self, parent, orient='horizontal', **kwargs):
        super().__init__(parent, **kwargs)
        self.orient = str(orient)
        self.count = 0
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def add(self, child, weight=1, **kwargs):
        vertical = self.orient == 'vertical'
        row, col = (self.count, 0) if vertical else (0, self.count)
        child.grid(row=row, column=col, sticky='nsew', padx=(0, 4) if not vertical else 0, pady=(0, 4) if vertical else 0)
        if vertical:
            self.rowconfigure(row, weight=weight)
        else:
            self.columnconfigure(col, weight=weight)
        self.count += 1


def with_export_toolbar(original):
    class InteractivePlotPanel(original):
        def __init__(self, parent, projection=None):
            super().__init__(parent, projection)
            self._plot_connections = []
            self._renderer = None
            self._manual_layout = False
            self._enlarged = None
            for child in self.toolbar.winfo_children():
                try:
                    p = palette_for(self)
                    child.configure(foreground=p['text'], activeforeground=p['text'], activebackground=p['selected'])
                    if getattr(child, '_image_file', None):
                        self.toolbar._set_image_for_button(child)
                except (tk.TclError, AttributeError):
                    pass
            self._resize_connection = self.canvas.mpl_connect('resize_event', lambda event: self.draw())
            # Keep ttk export actions outside Matplotlib's compact native toolbar.
            self.toolbar.pack_forget()
            self.action_strip = ttk.Frame(self, style='PlotActions.TFrame', padding=(12, 10))
            self.action_strip.pack(fill='x', pady=(4, 10))
            self.action_strip.columnconfigure(0, weight=1)
            self.toolbar.grid(in_=self.action_strip, row=0, column=0, sticky='w')
            self.export_actions = ttk.Frame(self.action_strip, style='PlotActions.TFrame')
            self.export_actions.grid(row=0, column=1, sticky='e')
            self.image_8k_button = ttk.Button(self.export_actions, text='Save PNG 8K…',
                style='GraphAction.TButton', command=lambda: self.export_hd('8k'))
            self.image_4k_button = ttk.Button(self.export_actions, text='Save PNG 4K…',
                style='GraphAction.TButton', command=lambda: self.export_hd('4k'))
            self.vector_button = ttk.Menubutton(self.export_actions, text='Save vector…', style='GraphAction.TMenubutton')
            vector_menu = tk.Menu(self.vector_button, tearoff=False)
            vector_menu.add_command(label='Save SVG…', command=lambda: self.export_hd('svg'))
            vector_menu.add_command(label='Save PDF…', command=lambda: self.export_hd('pdf'))
            self.vector_button.configure(menu=vector_menu)
            self.enlarge_button = ttk.Button(self.export_actions, text='Enlarge graph ↗',
                style='GraphPrimary.TButton', command=self.enlarge)
            self.article_button = ttk.Menubutton(self.export_actions, text='Export for article ▾', style='GraphAction.TMenubutton')
            article_menu = tk.Menu(self.article_button, tearoff=False)
            article_menu.add_command(label='Main chart · editable size…', command=self.article_export_dialog)
            article_menu.add_command(label='Chart + modal parameters table…', command=lambda: self.article_export_dialog(include_table=True), state='disabled')
            article_menu.add_separator()
            self._article_menu = article_menu
            for width, height, label in ((140, 80, 'Compact figure · 14 × 8 cm'), (170, 100, 'Wide figure · 17 × 10 cm'), (85, 65, 'Single column · 8.5 × 6.5 cm')):
                for extension in ('png', 'pdf', 'svg'):
                    article_menu.add_command(label=f'{label} · {extension.upper()}' + (' · 600 dpi' if extension == 'png' else ' vector'),
                        command=lambda w=width, h=height, e=extension: self.export_article(e, w, h))
                article_menu.add_separator()
            self.article_button.configure(menu=article_menu)
            self._export_buttons = (self.article_button, self.image_8k_button, self.image_4k_button, self.vector_button, self.enlarge_button)
            for column, button in enumerate(self._export_buttons):
                button.grid(row=0, column=column, padx=(8, 0), sticky='ns')
            self._actions_narrow = None
            self.action_strip.bind('<Configure>', self._layout_actions)

        def _layout_actions(self, event):
            available = max(1, event.width-24)
            widths = [button.winfo_reqwidth()+8 for button in self._export_buttons]
            rows = []
            row = []
            used = 0
            for index, width in enumerate(widths):
                if row and used+width > available:
                    rows.append(row)
                    row = []
                    used = 0
                row.append(index)
                used += width
            rows.append(row)
            narrow = len(rows) > 1 or sum(widths)+self.toolbar.winfo_reqwidth()+12 > available
            layout = (narrow, tuple(tuple(row) for row in rows))
            if layout == self._actions_narrow:
                return
            self._actions_narrow = layout
            for row_index, row in enumerate(rows):
                for column, index in enumerate(row):
                    self._export_buttons[index].grid(row=row_index, column=column, padx=(8, 0), pady=(0 if row_index == 0 else 8, 0), sticky='ns')
            self.toolbar.grid(row=1 if narrow else 0, column=0, columnspan=2 if narrow else 1,
                              sticky='w', pady=(8, 0) if narrow else 0)
            self.export_actions.grid(row=0, column=0 if narrow else 1, columnspan=2 if narrow else 1, sticky='e')

        def reset(self, projection=None):
            for cid in self._plot_connections:
                self.canvas.mpl_disconnect(cid)
            self._plot_connections.clear()
            self._manual_layout = False
            self._article_table = None
            return super().reset(projection)

        def draw(self):
            if hasattr(self, '_article_menu'):
                table = getattr(self, '_article_table', None)
                self._article_menu.entryconfigure(1, state='normal' if table is not None and not table.empty else 'disabled')
            readable_figure(self.fig)
            for ax in self.fig.axes:
                self._dark_axes(ax)
                legend = ax.get_legend()
                if legend is not None:
                    legend.get_frame().set_facecolor(palette_for(self)['panel2'])
                    legend.get_frame().set_edgecolor(palette_for(self)['border'])
                    for label in legend.get_texts():
                        label.set_color(plots.TEXT)
            if not self._manual_layout:
                try:
                    self.fig.tight_layout(pad=1.5)
                except (ValueError, RuntimeError):
                    pass
            layout_stabilization(self)
            self.canvas.draw_idle()

        def export_hd(self, kind='8k'):
            formats = {
                '8k':('Save PNG · 8K (7680 × 4320)', '.png', 'bridge_graph_8K.png', '8K PNG image'),
                '4k':('Save PNG · 4K (3840 × 2160)', '.png', 'bridge_graph_4K.png', '4K PNG image'),
                'svg':('Save vector graph · SVG', '.svg', 'bridge_graph.svg', 'Scalable vector graph'),
                'pdf':('Save vector graph · PDF', '.pdf', 'bridge_graph.pdf', 'Vector PDF graph')}
            title, extension, initialfile, label = formats[kind]
            filename = filedialog.asksaveasfilename(parent=self, title=title,
                defaultextension=extension, initialfile=initialfile, filetypes=[(label, '*'+extension)])
            if not filename:
                return
            try:
                export_figure(self, filename, resolution=kind if kind in ('4k', '8k') else '4k')
            except Exception as exc:
                messagebox.showerror('Graph export', str(exc), parent=self)

        def export_article(self, extension='png', width_mm=170, height_mm=100):
            filename = filedialog.asksaveasfilename(parent=self, title='Export chart for article · white background',
                defaultextension='.'+extension, initialfile=f'bridge_article_{width_mm}mm.'+extension,
                filetypes=[('Chart '+extension.upper(), '*.'+extension)])
            if not filename:
                return
            try:
                export_article_figure(self, filename, width_mm=width_mm, height_mm=height_mm, dpi=600)
            except Exception as exc:
                messagebox.showerror('Article export', str(exc), parent=self)

        def article_export_dialog(self, include_table=False):
            window = tk.Toplevel(self)
            window.title('Export figure for an A4 article')
            window.resizable(False, False)
            frame = ttk.Frame(window, padding=18)
            frame.pack(fill='both', expand=True)
            graph_method = method_name(self.fig)
            is_ssi = bool(list(stabilization_axes(self.fig)))
            is_cluster_3d = graph_method in ('DBSCAN', 'HDBSCAN') and any(hasattr(axis, 'zaxis') for axis in self.fig.axes)
            is_mac = graph_method == 'MAC'
            main_ssi = not include_table and is_ssi
            caption = (graph_method+' · main chart for article') if not include_table else 'Chart and table · printed dimensions'
            ttk.Label(frame, text=caption, font=('Segoe UI', 13, 'bold')).grid(row=0, column=0, columnspan=2, sticky='w', pady=(0, 12))
            width = tk.StringVar(value='14')
            height = tk.StringVar(value='11' if include_table else '14' if is_mac else '10' if is_cluster_3d else '8')
            font = tk.StringVar(value='9')
            output_format = tk.StringVar(value='PNG')
            show_unstable = tk.BooleanVar(value=False)
            full_3d_legend = tk.BooleanVar(value=False)
            show_3d_title = tk.BooleanVar(value=False)
            keep_3d_view = tk.BooleanVar(value=False)
            show_mac_values = tk.BooleanVar(value=True)
            show_mac_frequencies = tk.BooleanVar(value=False)
            first = tk.StringVar(value='1')
            count = tk.StringVar(value='6')
            fields = [('Width (cm)', width), ('Height (cm)', height), ('Font size (points)', font)]
            if include_table:
                fields.extend((('First mode row', first), ('Number of rows (1–12)', count)))
            for row, (label, value) in enumerate(fields, 1):
                ttk.Label(frame, text=label).grid(row=row, column=0, sticky='w', pady=4)
                ttk.Entry(frame, textvariable=value, width=14).grid(row=row, column=1, sticky='e', padx=(20, 0), pady=4)
            row = len(fields)+1
            ttk.Label(frame, text='Format').grid(row=row, column=0, sticky='w', pady=4)
            ttk.Combobox(frame, textvariable=output_format, values=('PNG', 'PDF', 'SVG'), state='readonly', width=12).grid(row=row, column=1, sticky='e', pady=4)
            if is_ssi:
                ttk.Checkbutton(frame, text='Include unstable poles', variable=show_unstable).grid(row=row+1, column=0, columnspan=2, sticky='w', pady=(8, 0))
            note_row = row+2 if is_ssi else row+1
            if is_cluster_3d:
                for offset, (text, variable) in enumerate((
                    ('Show complete cluster legend', full_3d_legend),
                    ('Show 3D chart title', show_3d_title),
                    ('Keep current camera angle', keep_3d_view))):
                    ttk.Checkbutton(frame, text=text, variable=variable).grid(row=note_row+offset, column=0, columnspan=2, sticky='w', pady=(5, 0))
                note_row += 3
            if is_mac:
                for offset, (text, variable) in enumerate((
                    ('Show cell values', show_mac_values),
                    ('Include mode frequencies in axis labels', show_mac_frequencies))):
                    ttk.Checkbutton(frame, text=text, variable=variable).grid(row=note_row+offset, column=0, columnspan=2, sticky='w', pady=(5, 0))
                note_row += 2
            ttk.Label(frame, text='PNG at 600 dpi · PDF/SVG with vector text and graphics.\nInsert the figure in Word at the selected width to preserve the printed font size.', wraplength=570).grid(row=note_row, column=0, columnspan=2, sticky='w', pady=(12, 8))
            def export():
                try:
                    dimensions = [float(value.get().replace(',', '.')) for value in (width, height, font)]
                    w, h, letters = dimensions
                    if not (6 <= w <= 21 and 4 <= h <= 25 and 7 <= letters <= 14):
                        raise ValueError('Use a width of 6–21 cm, a height of 4–25 cm and a font size of 7–14 points.')
                    extension = output_format.get().lower()
                    filename = filedialog.asksaveasfilename(parent=window,
                        title='Save module figure' if include_table else 'Save chart',
                        defaultextension='.'+extension,
                        initialfile=('bridge_module' if include_table else graph_method.upper().replace('-', '_'))+f'_{w:g}cm.'+extension,
                        filetypes=[('Figure '+output_format.get(), '*.'+extension)])
                    if not filename:
                        return
                    export_article_figure(self, filename, width_mm=w*10, height_mm=h*10, dpi=600,
                        font_size=letters, include_table=include_table,
                        table_start=int(first.get()), table_rows=int(count.get()),
                        show_unstable=show_unstable.get(), full_3d_legend=full_3d_legend.get(),
                        show_3d_title=show_3d_title.get(), keep_3d_view=keep_3d_view.get(),
                        show_mac_values=show_mac_values.get(), show_mac_frequencies=show_mac_frequencies.get())
                    window.destroy()
                except Exception as exc:
                    messagebox.showerror('Article export', str(exc), parent=window)
            buttons = ttk.Frame(frame)
            buttons.grid(row=note_row+1, column=0, columnspan=2, sticky='e')
            ttk.Button(buttons, text='Cancel', command=window.destroy).pack(side='left', padx=5)
            ttk.Button(buttons, text='Export figure', command=export).pack(side='left', padx=5)
            window.transient(self)
            window.grab_set()
            return window

        def render(self, callback):
            self._renderer = callback
            callback(self)
            if self._enlarged and self._enlarged.winfo_exists():
                callback(self._enlarged.plot)

        def enlarge(self):
            if self._enlarged and self._enlarged.winfo_exists():
                self._enlarged.lift()
                return
            window = tk.Toplevel(self)
            window.title('Enlarged graph · Bridge Vibration Analysis')
            window.geometry('1800x1000')
            window.minsize(1000, 650)
            try:
                window.state('zoomed')
            except tk.TclError:
                pass
            panel = InteractivePlotPanel(window)
            panel.pack(fill='both', expand=True)
            window.plot = panel
            self._enlarged = window
            if self._renderer:
                self._renderer(panel)
            else:
                # Matplotlib's Figure pickle excludes the Tk canvas/manager.
                # Copy the current artists, preserving data, axes and zoom.
                figure = pickle.loads(pickle.dumps(self.fig))
                panel.fig = figure
                panel.ax = figure.axes[0]
                panel.canvas.figure = figure
                figure.set_canvas(panel.canvas)
                panel.draw()
            def close():
                self._enlarged = None
                window.destroy()
            window.protocol('WM_DELETE_WINDOW', close)

        def destroy(self):
            if self._enlarged and self._enlarged.winfo_exists():
                self._enlarged.destroy()
            for cid in self._plot_connections:
                self.canvas.mpl_disconnect(cid)
            self.canvas.mpl_disconnect(self._resize_connection)
            self._plot_connections.clear()
            self._renderer = None
            super().destroy()
    global PlotPanel
    PlotPanel = InteractivePlotPanel
    return InteractivePlotPanel


AE_COLUMNS = {
    'Registro': ('Record', 75), 'Estado_global_IA': ('Record level', 145),
    'Estado_global_IA_max': ('Point maximum', 130), 'Indice_P95': ('P95 index', 100),
    'Indice_max': ('Maximum index', 110), 'MSE_max': ('Maximum MSE', 110),
    'Alert_peaks': ('Alert peaks', 95), 'Critical_peaks': ('Critical peaks', 100),
    'Dominant_Sensor_at_Max': ('Sensor at maximum', 135), 'Dominant_Axis_at_Max': ('Axis at maximum', 125),
    'Ventanas': ('Windows', 90), 'Archivos_base_datos': ('Source measurement files', 420)}
PEAK_COLUMNS = {'Peak': ('Peak', 65), 'Time_s': ('Time (s)', 95), 'MSE': ('MSE', 100), 'Anomaly_Index': ('Index', 90),
                'Level': ('Level', 100), 'Dominant_Sensor': ('Dominant sensor', 135), 'Dominant_Axis': ('Dominant axis', 120),
                'Dominant_Sensor_Contribution_%': ('Sensor (%)', 100), 'Dominant_Axis_Contribution_%': ('Axis (%)', 100),
                'Prominence': ('Prominence', 100), 'Start_s': ('Start (s)', 95), 'End_s': ('End (s)', 95)}
COMPARISON_COLUMNS = {'Registro': ('Record', 75), 'Sensor': ('Sensor', 70), 'Eje': ('Axis', 60),
                      'AE_nivel_evento': ('AE: point level', 155), 'AE_indice_max_local': ('AE: local index', 115),
                      'SSI_Modo': ('SSI: mode', 80), 'SSI_Delta_f_%': ('SSI: Δf (%)', 100), 'SSI_MAC_base': ('SSI: reference MAC', 115),
                      'SSI_Cambio_local': ('SSI: local change', 125), 'SSI_Limite_local': ('SSI: local threshold', 125),
                      'Registros_base': ('Reference records', 120), 'Coincidencia': ('Agreement', 205),
                      'Anomaly_indicator': ('Potential anomaly / indicator', 380), 'Evidencia': ('Evidence', 400)}
LSTM_COLUMNS = {'Registro': ('Record', 85), 'Etapa': ('Stage', 230), 'Real_f1_Hz': ('Observed f1 (Hz)', 150),
                'Predicho_f1_Hz': ('Predicted f1 (Hz)', 155), 'Error_Hz': ('Error (Hz)', 140), 'Error_absoluto_Hz': ('Absolute error (Hz)', 160), 'APE_%': ('APE (%)', 130)}
METRIC_COLUMNS = {'Etapa': ('Stage', 230), 'Pares_comparados': ('Compared pairs', 140), 'MAE_Hz': ('MAE (Hz)', 150), 'RMSE_Hz': ('RMSE (Hz)', 150), 'MAPE_%': ('MAPE (%)', 150)}


class ResultsLayoutMixin:
    def _build_ia(self):
        super()._build_ia()
        self.ai_control_frames = []
        for index in (1, 2):
            tab = self.ia_nb.nametowidget(self.ia_nb.tabs()[index])
            for child in tab.winfo_children():
                child.destroy()
        self._report_busy = False
        for name in ('_ae_summary', '_ae_current', '_ae_peaks', '_ae_sensors', '_comparison', '_comparison_notes', '_lstm_history', '_lstm_results', '_lstm_metrics'):
            setattr(self, name, pd.DataFrame())
        self._ae_record_loaded = None
        self.ae_scale = tk.StringVar(value='Full')
        self.ae_metric = tk.StringVar(value='Normalized index')
        self.ae_show_thresholds = tk.BooleanVar(value=True)
        self.ae_show_peaks = tk.BooleanVar(value=True)
        self.comparison_config = repo.ComparisonConfig()
        for key, value in vars(self.comparison_config).items():
            self._v('compare_'+key, value)
        ae_tab = self.ia_nb.nametowidget(self.ia_nb.tabs()[1])
        bar = ttk.Frame(ae_tab)
        bar.pack(fill='x', pady=5)
        for text, action in [('Edit parameters…', self.edit_ai_parameters), ('Train Autoencoder', self.train_autoencoder_ui),
                             ('Analyze record', self.analyze_ai_current), ('Analyze range', self.analyze_ai_range),
                             ('Autoencoder results →', lambda: self.go_results(0))]:
            ttk.Button(bar, text=text, command=action).pack(side='left', padx=3)
        self._graph_controls(ae_tab)
        self.ae_plot = PlotPanel(ae_tab)
        self.ae_plot.pack(fill='both', expand=True, pady=5)
        ttk.Label(ae_tab, textvariable=self.ae_status, wraplength=1300).pack(anchor='w')
        self.lstm_cutoff_note = tk.StringVar(value='Refresh data to view available SSI-COV records and files. 0 = last available record.')
        lstm_tab = self.ia_nb.nametowidget(self.ia_nb.tabs()[2])
        controls = ttk.LabelFrame(lstm_tab, text='LSTM · data cutoff and forecast horizon', padding=10)
        controls.pack(fill='x')
        for key, value in [('ai_lstm_data_end', 0), ('ai_lstm_points', 10), ('ai_lstm_prediction_end', 0), ('ai_lstm_validation', 10)]:
            self._v(key, value)
        labels = [('Data through record (0 = last)', 'ai_lstm_data_end'), ('Future points', 'ai_lstm_points'),
                  ('Forecast through record (0 = use points)', 'ai_lstm_prediction_end'), ('Sequence length', 'ai_lstm_seq'),
                  ('Epochs', 'ai_lstm_epochs'), ('Validation records', 'ai_lstm_validation')]
        for i, (label, key) in enumerate(labels):
            if key == 'ai_lstm_data_end':
                ttk.Label(controls, text=label).grid(row=0, column=0, sticky='w', padx=4, pady=5)
                self.lstm_cutoff_combo = ttk.Combobox(controls, textvariable=self.vars[key], values=('0', ), width=12)
                self.lstm_cutoff_combo.grid(row=0, column=1, padx=4, pady=5)
                self.lstm_cutoff_combo.bind('<<ComboboxSelected>>', lambda event: self._lstm_limit_changed())
            else:
                self._entry(controls, i//3, (i%3)*2, label, key, width=12)
        ttk.Checkbutton(controls, text='Include LSTM in automatic analysis', variable=self.vars['ai_lstm']).grid(row=2, column=0, columnspan=3, sticky='w', pady=6)
        bar = ttk.Frame(lstm_tab)
        bar.pack(fill='x', pady=6)
        for text, action in [('Refresh data', self.refresh_lstm_data), ('Train and predict', self.train_lstm_ui), ('Predict horizon', self.predict_lstm_ui), ('LSTM results →', lambda: self.go_results(4))]:
            ttk.Button(bar, text=text, command=action).pack(side='left', padx=4)
        ttk.Label(lstm_tab, textvariable=self.lstm_cutoff_note, wraplength=1300).pack(anchor='w')
        self.lstm_plot = PlotPanel(lstm_tab)
        self.lstm_plot.pack(fill='both', expand=True, pady=5)
        plots.empty(self.ae_plot, 'Autoencoder · edit parameters and analyze records.')
        plots.empty(self.lstm_plot, 'LSTM · select the data cutoff and future points.')

    def _graph_controls(self, parent):
        bar = ttk.Frame(parent)
        bar.pack(fill='x', pady=3)
        ttk.Label(bar, text='Scale:').pack(side='left')
        combo = ttk.Combobox(bar, textvariable=self.ae_scale, values=('Full', 'Robust (P99)', 'Logarithmic'), state='readonly', width=19)
        combo.pack(side='left', padx=5)
        combo.bind('<<ComboboxSelected>>', lambda e: self._draw_ae_cached())
        combo = ttk.Combobox(bar, textvariable=self.ae_metric, values=('Normalized index', 'Reconstruction MSE'), state='readonly', width=24)
        combo.pack(side='left', padx=5)
        combo.bind('<<ComboboxSelected>>', lambda e: self._draw_ae_cached())
        ttk.Checkbutton(bar, text='Thresholds', variable=self.ae_show_thresholds, command=self._draw_ae_cached).pack(side='left', padx=5)
        ttk.Checkbutton(bar, text='Peaks', variable=self.ae_show_peaks, command=self._draw_ae_cached).pack(side='left', padx=5)
        ttk.Button(bar, text='Load selected record', command=self.plot_autoencoder_result).pack(side='right', padx=3)

    def _table(self, parent, columns, height=8):
        frame = ttk.Frame(parent)
        frame.pack(fill='both', expand=True)
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=tuple(columns), show='headings', height=height)
        for key, (label, width) in columns.items():
            tree.heading(key, text=label)
            tree.column(key, width=width, minwidth=65, stretch=False, anchor='center')
        tree.grid(row=0, column=0, sticky='nsew')
        vertical = ttk.Scrollbar(frame, orient='vertical', command=tree.yview)
        vertical.grid(row=0, column=1, sticky='ns')
        horizontal = ttk.Scrollbar(frame, orient='horizontal', command=tree.xview)
        horizontal.grid(row=1, column=0, sticky='ew')
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.tag_configure('ALERT', foreground=plots.YELLOW)
        tree.tag_configure('CRITICAL', foreground=plots.RED)
        tree.tag_configure('NORMAL', foreground=plots.GREEN)
        return tree

    def _build_resultados(self):
        tab = self.tab['resultados']
        bar = ttk.Frame(tab)
        bar.pack(fill='x', pady=(0, 6))
        ttk.Button(bar, text='Refresh Autoencoder', command=self.plot_autoencoder_global_result).pack(side='left', padx=3)
        ttk.Button(bar, text='Export tables to Excel', command=self.export_analysis_report).pack(side='left', padx=3)
        ttk.Button(bar, text='Format existing Excel files…', command=self.format_existing_excel).pack(side='left', padx=3)
        self.report_note = tk.StringVar(value='Autoencoder results is the main table. Each table has one location.')
        ttk.Label(tab, textvariable=self.report_note, wraplength=1300).pack(anchor='w', pady=3)
        self.results_main_nb = ttk.Notebook(tab)
        self.results_main_nb.pack(fill='both', expand=True)
        frames = []
        for title in ('Autoencoder results', 'Autoencoder graph', 'AE anomaly evolution', 'Autoencoder / SSI-COV', 'LSTM results', 'Modal results'):
            frame = ttk.Frame(self.results_main_nb, padding=6)
            frames.append(frame)
            self.results_main_nb.add(frame, text=title)
        pane = FixedPane(frames[0], orient='vertical')
        pane.pack(fill='both', expand=True)
        records = ttk.LabelFrame(pane, text='Record summary · select a record to view its peaks', padding=5)
        details = ttk.LabelFrame(pane, text='Selected record peaks', padding=5)
        pane.add(records, weight=3)
        pane.add(details, weight=2)
        self.ae_global_tree = self._table(records, AE_COLUMNS, height=9)
        self.ae_global_tree.bind('<<TreeviewSelect>>', self._select_ae_record)
        detailbar = ttk.Frame(details)
        detailbar.pack(fill='x')
        self.peak_note = tk.StringVar(value='No record is loaded.')
        ttk.Label(detailbar, textvariable=self.peak_note).pack(side='left')
        ttk.Button(detailbar, text='View source files', command=self.show_record_sources).pack(side='right', padx=3)
        ttk.Button(detailbar, text='View graph →', command=lambda: self.go_results(1)).pack(side='right', padx=3)
        self.ae_peak_tree = self._table(details, PEAK_COLUMNS, height=6)
        self._graph_controls(frames[1])
        self.ae_result_plot = PlotPanel(frames[1])
        self.ae_result_plot.pack(fill='both', expand=True)
        self.ae_global_plot = PlotPanel(frames[2])
        self.ae_global_plot.pack(fill='both', expand=True)
        top = ttk.Frame(frames[3])
        top.pack(fill='x', pady=4)
        ttk.Button(top, text='Compare AE records with SSI-COV', command=self.compare_results_ui).pack(side='left', padx=4)
        ttk.Button(top, text='Edit criteria…', command=self.edit_comparison_parameters).pack(side='left', padx=4)
        ttk.Label(frames[3], text='Potential-anomaly indicators. Local agreement requires XYZ modal shapes and sufficient reference records.', wraplength=1300).pack(anchor='w', pady=5)
        self.comparison_tree = self._table(frames[3], COMPARISON_COLUMNS, height=15)
        top = ttk.Frame(frames[4])
        top.pack(fill='x', pady=4)
        ttk.Button(top, text='Load LSTM results', command=self.plot_lstm_result).pack(side='left', padx=4)
        ttk.Button(top, text='LSTM controls and graph →', command=lambda: self.go_ai(2)).pack(side='left', padx=4)
        ttk.Label(frames[4], text='Error = predicted minus observed. Future observations and errors remain blank until measurements are available.', wraplength=1300).pack(anchor='w', pady=5)
        pane = FixedPane(frames[4], orient='vertical')
        pane.pack(fill='both', expand=True)
        real = ttk.LabelFrame(pane, text='Observed vs. predicted', padding=5)
        metrics = ttk.LabelFrame(pane, text='Metrics · validation and forecast evaluated separately', padding=5)
        pane.add(real, weight=4)
        pane.add(metrics, weight=1)
        self.lstm_results_tree = self._table(real, LSTM_COLUMNS, height=13)
        self.lstm_metrics_tree = self._table(metrics, METRIC_COLUMNS, height=3)
        original = self.tab['resultados']
        self.tab['resultados'] = frames[5]
        try:
            super()._build_resultados()
        finally:
            self.tab['resultados'] = original

    def go_results(self, index=0):
        self.nb.select(self.tab['resultados'])
        self.results_main_nb.select(index)

    def go_ai(self, index=1):
        self.nb.select(self.tab['ia'])
        self.ia_nb.select(index)

    def _fill(self, tree, df, columns, state_column=None):
        tree.delete(*tree.get_children())
        if df is None or df.empty:
            return
        for row in df.to_dict('records'):
            values = []
            for key in columns:
                value = row.get(key, '')
                if value is None or (not isinstance(value, (str, list, dict)) and pd.isna(value)):
                    value = '—'
                elif isinstance(value, (float, np.floating)):
                    value = plots.number(value, 5 if 'Hz' in key or key == 'MSE' else 3)
                if isinstance(value, str):
                    from report_labels import display_value
                    value = display_value(value)
                values.append(value)
            state = str(row.get(state_column, '')) if state_column else ''
            tree.insert('', 'end', values=values, tags=(state, ))

    def _run_report_job(self, title, worker, finish):
        if self._report_busy or self.processing_active or self.scanning_active:
            messagebox.showinfo(title, 'Wait for the current operation to finish.')
            return
        self._report_busy = True
        self.progress.start(10)
        self.status_var.set(title+'…')
        def done(value, error):
            self._report_busy = False
            self.progress.stop()
            if error:
                self.status_var.set(title+': error')
                messagebox.showerror(title, error)
            else:
                self.status_var.set(title+': complete')
                try:
                    finish(value)
                except Exception as e:
                    messagebox.showerror(title, str(e))
        def run():
            try:
                value = worker()
                error = None
            except Exception as e:
                value = None
                error = str(e)
            try:
                self.after(0, lambda: done(value, error))
            except RuntimeError:
                pass
        threading.Thread(target=run, daemon=True).start()

    def start_processing(self, *args, **kwargs):
        if getattr(self, '_report_busy', False):
            messagebox.showinfo('Processing', 'Wait for the current analysis or export to finish.')
            return
        return super().start_processing(*args, **kwargs)

    def build_ai_config(self):
        cfg = super().build_ai_config()
        cfg.lstm_data_end_record = int(self.vars['ai_lstm_data_end'].get())
        cfg.lstm_future_points = int(self.vars['ai_lstm_points'].get())
        cfg.lstm_prediction_end_record = int(self.vars['ai_lstm_prediction_end'].get())
        cfg.lstm_validation_records = int(self.vars['ai_lstm_validation'].get())
        cfg.normalize(self.build_config().out_dir)
        return cfg

    def edit_ai_parameters(self):
        window = tk.Toplevel(self)
        window.title('Edit parameters · Autoencoder')
        window.resizable(False, False)
        frame = ttk.Frame(window, padding=18)
        frame.pack(fill='both', expand=True)
        bools = ['ai_enabled', 'ai_autoencoder', 'ai_lstm', 'ai_detect_peaks', 'ai_peak_above_threshold']
        fields = [('Window (s)', 'ai_window_seconds'), ('Overlap (0–0.95)', 'ai_overlap'), ('Epochs', 'ai_epochs'), ('Batch', 'ai_batch'),
                ('Latent dimension', 'ai_latent'), ('Warning percentile', 'ai_threshold_pct'), ('Critical percentile', 'ai_critical_threshold_pct'),
                ('Training records', 'ai_baseline_records'), ('Threshold-calibration records', 'ai_validation_records'), ('Analysis records', 'ai_analysis_records'),
                ('Max. training windows per record', 'ai_max_windows_per_record'), ('Minimum prominence', 'ai_peak_prominence'), ('Peak distance (windows)', 'ai_peak_distance')]
        temporary = {key: tk.BooleanVar(value=self.vars[key].get()) if key in bools else tk.StringVar(value=self.vars[key].get()) for key in bools+[key for _, key in fields]}
        for i, (key, label) in enumerate(zip(bools, ['Enable advanced AI', 'Autoencoder', 'LSTM', 'Detect peaks', 'Only peaks above the threshold'])):
            ttk.Checkbutton(frame, text=label, variable=temporary[key]).grid(row=i//3, column=(i%3)*2, columnspan=2, sticky='w', pady=5)
        for i, (label, key) in enumerate(fields):
            row, col = 3+i//2, (i%2)*3
            ttk.Label(frame, text=label).grid(row=row, column=col, sticky='w', padx=4, pady=5)
            ttk.Entry(frame, textvariable=temporary[key], width=20).grid(row=row, column=col+1, padx=6, pady=5)
        ttk.Label(frame, text='Training and calibration must represent the reference condition.\nSave applies settings; retrain to apply changes to the model.', wraplength=700).grid(row=11, column=0, columnspan=6, sticky='w', pady=10)
        def save():
            try:
                values = {k: v.get() for k, v in temporary.items()}
                def value(k): return float(str(values[k]).replace(',', '.'))
                if not (value('ai_window_seconds') >= 1 and 0 <= value('ai_overlap') <= 0.95 and 50 <= value('ai_threshold_pct') < value('ai_critical_threshold_pct') <= 99.99):
                    raise ValueError('Check the window, overlap and percentiles (warning < critical).')
                for key in ('ai_epochs', 'ai_batch', 'ai_latent', 'ai_peak_distance', 'ai_max_windows_per_record'):
                    if value(key) != int(value(key)) or value(key) < (0 if key == 'ai_max_windows_per_record' else 1):
                        raise ValueError('Sizes, epochs and distances must be valid integers.')
                if value('ai_peak_prominence') < 0 or value('ai_latent') < 2:
                    raise ValueError('Prominence must be ≥ 0 and latent dimension ≥ 2.')
                for key in ('ai_baseline_records', 'ai_validation_records', 'ai_analysis_records'):
                    if not ai.AIConfig._record_spec_list(values[key], single_as_prefix=(key == 'ai_baseline_records')):
                        raise ValueError('Enter valid record ranges.')
                for key, value_ in values.items():
                    self.vars[key].set(value_)
                self._toggle_ai_controls()
                window.destroy()
            except Exception as e:
                messagebox.showerror('Parameters', str(e), parent=window)
        buttons = ttk.Frame(frame)
        buttons.grid(row=12, column=0, columnspan=6, sticky='e')
        ttk.Button(buttons, text='Cancel', command=window.destroy).pack(side='left', padx=5)
        ttk.Button(buttons, text='Save parameters', command=save).pack(side='left', padx=5)
        window.transient(self)
        window.grab_set()

    def train_autoencoder_ui(self):
        try:
            self._require_groups()
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            groups = list(self.groups)
            if not aicfg.enabled or not aicfg.use_autoencoder:
                raise ValueError('Enable AI and Autoencoder in Edit parameters.')
            self._run_report_job('Train Autoencoder', lambda: ai.train_autoencoder(eng, groups, cfg, aicfg, aicfg.baseline_list(), logger=self._set_status_thread),
                                 lambda meta: self.ae_status.set(f"Trained · MSE threshold: {meta['threshold']:.6g} · critical: {meta.get('critical_threshold', np.nan):.6g} · windows: {meta['trained_windows']}"))
        except Exception as e:
            messagebox.showerror('Autoencoder', str(e))

    def analyze_ai_current(self):
        self._analyze_ae(False)

    def analyze_ai_range(self):
        self._analyze_ae(True)

    def _analyze_ae(self, multiple):
        try:
            self._require_groups()
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            groups = list(self.groups)
            rec = self.current_record()
            if not aicfg.enabled or not aicfg.use_autoencoder:
                raise ValueError('Enable AI and Autoencoder in Edit parameters.')
            requested = aicfg.analysis_list() if multiple else [rec]
            if not requested or any(r < 1 or r > len(groups) for r in requested):
                raise ValueError(f'The range must be between 1 and {len(groups)}; it will not be trimmed automatically.')
            def worker():
                if multiple:
                    ai.analyze_autoencoder_range(eng, groups, cfg, aicfg, records=requested, logger=self._set_status_thread)
                else:
                    ai.analyze_autoencoder_record(eng, groups[rec-1], rec, cfg, aicfg, str(Path(cfg.out_dir)/f'REGISTRO_{rec:03d}'), logger=self._set_status_thread)
                return self._read_ae(cfg, aicfg, rec, groups)
            def finish(data):
                self._apply_ae(data)
                self.ae_status.set(f'Analysis complete · {len(requested)} record(s). Tables are in Autoencoder results.')
                self.go_results(0)
            self._run_report_job('Analyze Autoencoder', worker, finish)
        except Exception as e:
            messagebox.showerror('Autoencoder', str(e))

    def _read_ae(self, cfg, aicfg, rec, groups):
        summary = repo.autoencoder_summary(cfg.out_dir, groups)
        folder = Path(cfg.out_dir)/f'REGISTRO_{rec:03d}'
        path = folder/'IA_AUTOENCODER.xlsx'
        current = pd.read_excel(path) if path.exists() else pd.DataFrame()
        peaks = ai.detect_autoencoder_peaks(current, aicfg) if not current.empty and aicfg.detect_peaks else pd.DataFrame()
        sensor_path = Path(cfg.out_dir)/'IA_AUTOENCODER_GLOBAL.xlsx'
        sensors = pd.DataFrame()
        if sensor_path.exists():
            sensors = pd.read_excel(sensor_path, sheet_name='Contribucion_sensores')
        elif (folder/'IA_AUTOENCODER_SENSOR_SUMMARY.xlsx').exists():
            sensors = pd.read_excel(folder/'IA_AUTOENCODER_SENSOR_SUMMARY.xlsx')
        return rec, summary, current, peaks, sensors

    def _apply_ae(self, data):
        rec, self._ae_summary, self._ae_current, self._ae_peaks, self._ae_sensors = data
        self._ae_record_loaded = rec
        self._populate_autoencoder_global_table(self._ae_summary)
        self._populate_autoencoder_peak_table(self._ae_peaks)
        self.peak_note.set(f'Record {rec} · {len(self._ae_peaks)} peaks · current criteria')
        self.report_note.set(f'{len(self._ae_summary)} Autoencoder records · unique tables; source files included when available.')
        self._draw_ae_cached()
        self._draw_summary_cached()

    def plot_autoencoder_result(self):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            rec = self.current_record()
            groups = list(self.groups)
            self._run_report_job('Load Autoencoder results', lambda: self._read_ae(cfg, aicfg, rec, groups), self._apply_ae)
        except Exception as e:
            messagebox.showerror('Autoencoder', str(e))

    def plot_autoencoder_global_result(self):
        self.plot_autoencoder_result()

    def _populate_autoencoder_peak_table(self, peaks):
        self._fill(self.ae_peak_tree, peaks, PEAK_COLUMNS, 'Level')

    def _populate_autoencoder_global_table(self, df):
        self._fill(self.ae_global_tree, df, AE_COLUMNS, 'Estado_global_IA')

    def _select_ae_record(self, event=None):
        selected = self.ae_global_tree.selection()
        if selected and not self._report_busy:
            rec = int(self.ae_global_tree.item(selected[0], 'values')[0])
            self.record_var.set(str(rec))
            self.plot_autoencoder_result()

    def _draw_ae_cached(self):
        df = self._ae_current
        peaks = self._ae_peaks
        rec = self._ae_record_loaded
        scale = self.ae_scale.get()
        metric = self.ae_metric.get()
        thresholds = self.ae_show_thresholds.get()
        show = self.ae_show_peaks.get()
        callback = lambda panel: plots.draw_autoencoder(panel, df, peaks, rec, scale, thresholds, show, metric)
        self.ae_plot.render(callback)
        if hasattr(self, 'ae_result_plot'):
            self.ae_result_plot.render(callback)

    def _draw_summary_cached(self):
        summary, sensors, current = self._ae_summary, self._ae_sensors, self._ae_current
        self.ae_global_plot.render(lambda panel: plots.draw_summary(panel, summary, sensors, current))

    def show_record_sources(self):
        rec = self._ae_record_loaded
        if self._ae_summary.empty or rec is None:
            return
        row = self._ae_summary[self._ae_summary['Registro'] == rec]
        if row.empty:
            return
        row = row.iloc[0]
        sources = []
        try:
            sources = json.loads(row.get('Fuentes_JSON', '[]'))
        except (ValueError, TypeError):
            pass
        window = tk.Toplevel(self)
        window.title(f'Source measurement files · Record {rec}')
        window.geometry('1000x350')
        ttk.Label(window, text=f"Interval: {row.get('Inicio_base_datos', '—')} to {row.get('Fin_base_datos', '—')}", wraplength=950).pack(anchor='w', padx=10, pady=8)
        if sources:
            self._fill(self._table(window, {'Sensor':('Sensor', 80), 'Archivo':('File path', 850)}), pd.DataFrame(sources), {'Sensor': None, 'Archivo': None})
        else:
            ttk.Label(window, text=str(row.get('Archivos_base_datos', 'No source metadata is available.')), wraplength=950).pack(padx=10, pady=10)

    def refresh_lstm_data(self):
        self.plot_lstm_result()

    def train_lstm_ui(self):
        self._lstm_action(True)

    def predict_lstm_ui(self):
        self._lstm_action(False)

    def _lstm_action(self, train):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            def worker():
                action = ai.train_lstm if train else ai.predict_next_lstm
                action(cfg.out_dir, aicfg, logger=self._set_status_thread)
                return self._read_lstm(cfg.out_dir, aicfg.lstm_data_end_record)
            self._run_report_job('Train and predict LSTM' if train else 'Predict LSTM', worker, self._apply_lstm)
        except Exception as e:
            messagebox.showerror('LSTM', str(e))

    def _read_lstm(self, out_dir, cutoff):
        hist = ai.collect_modal_history(out_dir)
        path = Path(out_dir)/'IA_LSTM_PREDICCION.xlsx'
        results, metrics, context = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        if path.exists():
            with pd.ExcelFile(path) as book:
                if 'Real_vs_Predicho' in book.sheet_names:
                    results = pd.read_excel(book, sheet_name='Real_vs_Predicho')
                    metrics = pd.read_excel(book, sheet_name='Métricas')
                    context = pd.read_excel(book, sheet_name='Configuración')
        if not context.empty:
            selected = context[context['Parametro'] == 'Último registro usado']
            if not selected.empty:
                cutoff = int(selected['Valor'].iloc[0])
        elif not cutoff and not hist.empty:
            cutoff = int(hist['Registro'].max())
        paths = repo.modal_paths(out_dir)
        return hist, results, metrics, context, cutoff, paths

    def _apply_lstm(self, data):
        self._lstm_history, self._lstm_results, self._lstm_metrics, self._lstm_context, cutoff, self._lstm_source_paths = data
        path = str(self._lstm_source_paths.get(cutoff, 'No SSI-COV file available'))
        self.lstm_cutoff_combo.configure(values=['0']+self._lstm_history.get('Registro', pd.Series(dtype=int)).astype(int).astype(str).tolist())
        self._fill(self.lstm_results_tree, self._lstm_results, LSTM_COLUMNS)
        self._fill(self.lstm_metrics_tree, self._lstm_metrics, METRIC_COLUMNS)
        self.lstm_cutoff_note.set(f'Available data: {len(self._lstm_history)} records · last applied cutoff: R{cutoff}\nCutoff file: {path}')
        hist, results = self._lstm_history, self._lstm_results
        self.lstm_plot.render(lambda panel: plots.draw_lstm(panel, hist, results, cutoff))

    def _lstm_limit_changed(self):
        try:
            rec = int(self.vars['ai_lstm_data_end'].get())
            if not rec and not self._lstm_history.empty:
                rec = int(self._lstm_history['Registro'].max())
            path = getattr(self, '_lstm_source_paths', {}).get(rec, 'Refresh data to find the available file')
            self.lstm_cutoff_note.set(f'Selected cutoff: R{rec} · SSI-COV file: {path}\nTrain or predict applies this cutoff; the graph retains the last calculated result.')
        except ValueError:
            pass

    def plot_lstm_result(self):
        try:
            cfg = self.build_config()
            cutoff = int(self.vars['ai_lstm_data_end'].get())
            self._run_report_job('Load LSTM history', lambda: self._read_lstm(cfg.out_dir, cutoff), self._apply_lstm)
        except Exception as e:
            messagebox.showerror('LSTM', str(e))

    def edit_comparison_parameters(self):
        window = tk.Toplevel(self)
        window.title('AE / SSI-COV comparison criteria')
        frame = ttk.Frame(window, padding=18)
        frame.pack()
        fields = [('Minimum frequency change (%)', 'frequency_change_pct'), ('Minimum modal-shape MAC', 'mac_min'), ('Minimum local change (unit norm)', 'local_shape_change'), ('Mode-matching frequency band (%)', 'match_band_pct'), ('Minimum reference records', 'baseline_min_records')]
        values = {key: tk.StringVar(value=getattr(self.comparison_config, key)) for _, key in fields}
        for i, (label, key) in enumerate(fields):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky='w', pady=5)
            ttk.Entry(frame, textvariable=values[key], width=15).grid(row=i, column=1, padx=8)
        ttk.Label(frame, text='The Autoencoder reference records are used; the evaluated record is excluded.\nThese are adjustable exploration criteria for possible anomalies.', wraplength=600).grid(row=5, column=0, columnspan=2, pady=12)
        def save():
            try:
                args = {key: float(var.get().replace(',', '.')) for key, var in values.items()}
                if args['baseline_min_records'] != int(args['baseline_min_records']):
                    raise ValueError('The number of records must be an integer.')
                args['baseline_min_records'] = int(args['baseline_min_records'])
                self.comparison_config = repo.ComparisonConfig(**args).validate()
                for key, value in args.items():
                    self.vars['compare_'+key].set(value)
                self._comparison = pd.DataFrame()
                self.comparison_tree.delete(*self.comparison_tree.get_children())
                window.destroy()
            except Exception as e:
                messagebox.showerror('Criteria', str(e), parent=window)
        ttk.Button(frame, text='Save', command=save).grid(row=6, column=1, sticky='e')
        window.transient(self)
        window.grab_set()

    def compare_results_ui(self):
        try:
            cfg = self.build_config()
            aicfg = self.build_ai_config()
            groups = list(self.groups)
            args = {key: float(self.vars['compare_'+key].get()) for key in vars(self.comparison_config)}
            args['baseline_min_records'] = int(args['baseline_min_records'])
            criteria = repo.ComparisonConfig(**args).validate()
            def worker():
                summary = repo.autoencoder_summary(cfg.out_dir, groups)
                if summary.empty:
                    raise ValueError('Analyze records with Autoencoder before comparing.')
                comparison, notes = repo.compare(cfg.out_dir, summary, aicfg.baseline_list(), criteria, logger=self._set_status_thread)
                comparison = repo.anomaly_rows(comparison)
                from report_labels import report_frame
                write_report(Path(cfg.out_dir)/'COMPARACION_AUTOENCODER_SSI_COV.xlsx', {'Potential anomalies': report_frame(comparison), 'Criteria': report_frame(notes)})
                return comparison, notes
            def finish(data):
                self._comparison, self._comparison_notes = data
                self._fill(self.comparison_tree, self._comparison, COMPARISON_COLUMNS)
                self.go_results(3)
                self.report_note.set(f'Comparison complete · {len(self._comparison)} potential-anomaly indicators. One row per record, sensor and axis.')
            self._run_report_job('Compare Autoencoder / SSI-COV', worker, finish)
        except Exception as e:
            messagebox.showerror('Comparison', str(e))

    def export_analysis_report(self):
        if self._ae_summary.empty and self._lstm_results.empty:
            messagebox.showinfo('Excel', 'Load the results first.')
            return
        path = filedialog.asksaveasfilename(title='Export organized results', defaultextension='.xlsx', initialfile='Bridge_Modal_Analysis_Results.xlsx', filetypes=[('Excel', '*.xlsx')])
        if not path:
            return
        sheets = {}
        if not self._ae_summary.empty:
            sheets['Autoencoder records'] = self._ae_summary.copy()
        if not self._ae_peaks.empty:
            peaks = self._ae_peaks.copy()
            peaks.insert(0, 'Registro', self._ae_record_loaded)
            sheets['Selected record peaks'] = peaks
        if not self._comparison.empty:
            sheets['AE vs SSI-COV anomalies'] = repo.anomaly_rows(self._comparison)
            sheets['Comparison criteria'] = self._comparison_notes.copy()
        if not self._lstm_results.empty:
            sheets['LSTM observed vs predicted'] = self._lstm_results.copy()
            sheets['LSTM metrics'] = self._lstm_metrics.copy()
            sheets['LSTM configuration'] = self._lstm_context.copy()
        sheets['Guide'] = pd.DataFrame([{'Concepto': 'Autoencoder', 'Interpretación': 'Index = MSE / warning threshold. Record level uses P95 and window proportions; point maximum is reported separately.'},
                                     {'Concepto': 'Peaks', 'Interpretación': f'Details for loaded record R{self._ae_record_loaded}; the record summary is not repeated.'},
                                     {'Concepto': 'Comparison', 'Interpretación': 'One row per record/sensor/axis; potential-anomaly indicators prioritize measurements for review.'},
                                     {'Concepto': 'LSTM', 'Interpretación': 'One-step validation and recursive forecast are evaluated separately. Unknown observations and errors remain blank.'}])
        from report_labels import report_frame
        sheets = {name: report_frame(frame) for name, frame in sheets.items()}
        self._run_report_job('Export Excel', lambda: write_report(path, sheets), lambda p: self.report_note.set(f'Excel saved: {p}'))

    def format_existing_excel(self):
        directory = filedialog.askdirectory(title='Select the folder containing Excel files to format')
        if not directory:
            return
        def worker():
            paths = sorted(Path(directory).rglob('*.xlsx'))
            errors = []
            count = 0
            for path in paths:
                if path.name.startswith('~$'):
                    continue
                try:
                    format_workbook(path)
                    count += 1
                except Exception as e:
                    errors.append(f'{path.name}: {e}')
            return count, errors
        def finish(data):
            count, errors = data
            messagebox.showinfo('Excel', f'{count} workbooks formatted.'+ ('\nCould not modify:\n'+'\n'.join(errors[:8]) if errors else ''))
        self._run_report_job('Format existing Excel files', worker, finish)

    def plot_ssi_data(self, result=None):
        result = result or self.load_result_from_excel()
        # Keep the existing SSI-DATA results table in its single location.
        super().plot_ssi_data(result)
        if not result:
            return
        modes = result.get('ssi_data_modos')
        poles = result.get('ssi_data_polos')
        frequencies = pd.to_numeric(modes['Frecuencia_Hz'], errors='coerce').dropna().tolist() if modes is not None and len(modes) else []
        limits = self.ssi_data_plot.ax.get_xlim()
        rec = self.current_record()
        self.ssi_data_plot.render(lambda panel: plots.draw_ssi_data(panel, poles, frequencies, rec, limits))
