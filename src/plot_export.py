"""Stabilization-diagram rendering and high-resolution/vector figure export."""
from __future__ import annotations
import pickle
import io
import copyreg
from pathlib import Path
import numpy as np
import pandas as pd
from gui_theme import palette_for
from publication_style import normalize_pole_labels, layout_article_charts


def clone_export_figure(source):
    """Clone plot data without restoring a pyplot window or manager.

    Figure pickling normally re-registers pyplot figures in Gcf. That keeps
    each export alive and also changes which figure plt.close() will close.
    Remove only that restoration flag; retain axes, artists and numerical data.
    """
    from matplotlib.figure import Figure

    class ExportPickler(pickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, Figure):
                state = obj.__getstate__()
                state.pop('_restore_to_pylab', None)
                return copyreg.__newobj__, (type(obj), ), state
            return NotImplemented

    buffer = io.BytesIO()
    ExportPickler(buffer, protocol=pickle.HIGHEST_PROTOCOL).dump(source)
    return pickle.loads(buffer.getvalue())


def readable_figure(fig):
    """Apply consistent screen font sizes to axes, legends, and annotations."""
    for ax in fig.axes:
        from mac_plots import is_mac_axis, screen_style
        ax.tick_params(labelsize=12)
        ax.xaxis.label.set_fontsize(14)
        ax.yaxis.label.set_fontsize(14)
        ax.title.set_fontsize(16)
        if hasattr(ax, 'zaxis'):
            ax.zaxis.label.set_fontsize(14)
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_fontsize(12)
        for text in ax.texts:
            if not is_mac_axis(ax):
                text.set_fontsize(max(12, text.get_fontsize()))
        if is_mac_axis(ax):
            screen_style(fig, ax)


def layout_stabilization(panel):
    """Adjust subplot margins for stabilization diagrams."""
    for ax in panel.fig.axes:
        if getattr(ax, '_frequency_values', None) is not None:
            panel.fig.subplots_adjust(left=0.07, right=0.985, bottom=0.10, top=0.90)


def set_joint_cov_heading(axis, record):
    """Set the joint SSI-COV figure title for ``record``."""
    axis._joint_cov_heading = f'SSI-COV · Registro {record}'
    axis.set_title(axis._joint_cov_heading)


def joint_cov_heading(axis, show_unstable=False):
    heading = getattr(axis, '_joint_cov_heading', '')
    return heading + (' · polos estables' if heading and not show_unstable else '')


def draw_stabilization(panel, poles, modes, fdd, record, max_order, fmin, fmax,
                       analysis_components=None):
    import plotting as plots
    p = palette_for(panel)
    ax = panel.reset()
    panel._article_table = modes.copy() if modes is not None else pd.DataFrame()
    panel._article_heading = f'Modal identification SSI-COV · Record {record}'
    panel._manual_layout = True
    data = poles.copy()
    data['Frecuencia_Hz'] = pd.to_numeric(data['Frecuencia_Hz'], errors='coerce')
    data['Orden'] = pd.to_numeric(data['Orden'], errors='coerce')
    data = data[data['Orden'] <= max_order]
    stable = data['Estable'].astype(str).str.lower().isin(['true', '1', '1.0'])
    for subset, color, size, alpha, name in [
        (data[~stable], p['blue'], 14, 0.36, 'Unstable poles'),
        (data[stable], p['yellow'], 34, 1, 'Stable poles')]:
        if len(subset):
            ax.scatter(subset['Frecuencia_Hz'], subset['Orden'], s=size, color=color,
                       alpha=alpha, linewidths=0, label=name)
    frequencies = []
    if modes is not None and len(modes):
        frequencies = pd.to_numeric(modes['Frecuencia_Hz'], errors='coerce').dropna().tolist()
    for i, f in enumerate(frequencies):
        ax.axvline(f, color=p['blue'], ls='--', lw=0.85, alpha=0.60,
                   label='SSI-COV frequencies' if i == 0 else '_nolegend_')
    ax.set_xlim(fmin, fmax)
    ax.set_ylim(0, max_order+3)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Model order')
    if analysis_components == 'XYZ':
        set_joint_cov_heading(ax, record)
        ax.set_title('')
    ax.grid(alpha=0.16)
    ax.legend(loc='lower left', ncols=2, fontsize=12)
    ax._frequency_values = frequencies
    fig_title = panel.fig.suptitle(
        (ax._joint_cov_heading if analysis_components == 'XYZ' else
         f'SSI-COV stabilization diagram  |  Record {record}  |  Maximum order {max_order}'),
        x=0.065, y=0.982, ha='left', fontsize=16, fontweight='normal', color=p['text'])
    fig_title.set_in_layout(False)
    hover = data.copy()
    hover['Source'] = np.where(stable, 'Stable pole', 'Unstable pole')
    def describe(row):
        text = f"{row['Source']}\nFrequency: {float(row['Frecuencia_Hz']):.5f} Hz"
        if row['Source'] != 'FDD peak':
            text += f"\nModel order: {int(row['Orden'])}"
        return text
    guides = [{'Source': 'SSI-COV', 'Frecuencia_Hz': f} for f in frequencies]
    plots.cursor_card(panel, ax, hover['Frecuencia_Hz'], hover['Orden'], hover, describe, guides=guides)
    panel.draw()


def export_figure(panel, filename, resolution='4k'):
    """Render 4K/8K or vector from figure data, preserving the active UI view."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from types import SimpleNamespace
    target = Path(filename)
    dpi = {'4k': 240, '8k': 480}[resolution.lower()]
    fig = clone_export_figure(panel.fig)
    fig.set_size_inches(16, 9)
    fig.set_dpi(dpi)
    canvas = FigureCanvasAgg(fig)
    proxy = SimpleNamespace(fig=fig, canvas=canvas, _ui_palette=palette_for(panel))
    readable_figure(fig)
    for ax in fig.axes:
        # Cursor cards are temporary interactive values, not publication labels.
        for text in ax.texts:
            if text.get_zorder() == 30:
                text.set_visible(False)
    if any(hasattr(ax, '_frequency_values') for ax in fig.axes):
        layout_stabilization(proxy)
    else:
        fig.tight_layout(pad=1.6)
    from fdd_labels import layout_labels
    layout_labels(fig)
    fig.savefig(target, dpi=dpi, bbox_inches=None, facecolor=fig.get_facecolor())
    return target


def export_article_figure(panel, filename, width_mm=170, height_mm=100, dpi=600,
                          font_size=9, include_table=False, table_start=1, table_rows=6,
                          show_unstable=False, full_3d_legend=False, show_3d_title=False,
                          keep_3d_view=False, show_mac_values=True, show_mac_frequencies=False):
    """Native chart export sized for an A4 article, independently of screen pixels."""
    import textwrap
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from matplotlib.text import Text
    from gui_theme import PALETTES
    if width_mm <= 0 or height_mm <= 0 or dpi < 300:
        raise ValueError('Use positive physical dimensions and at least 300 dpi.')
    target = Path(filename)
    if target.suffix.lower() not in ('.png', '.pdf', '.svg'):
        raise ValueError('Article exports support PNG, PDF and SVG.')
    if not 7 <= font_size <= 14:
        raise ValueError('Use a print font size between 7 and 14 points.')
    table_data = getattr(panel, '_article_table', pd.DataFrame())
    if include_table:
        if table_data is None or table_data.empty:
            raise ValueError('Load a stabilization diagram before exporting its modal parameters table.')
        if not 1 <= table_start <= len(table_data) or not 1 <= table_rows <= 12:
            raise ValueError('Select a valid first row and 1–12 table rows.')
        selection = table_data.iloc[table_start-1:table_start-1+table_rows].copy()
        table_height_mm = (len(selection)+1)*font_size*25.4/72*1.45
        if height_mm < table_height_mm + 60:
            raise ValueError(f'For these rows and font size, use at least {(table_height_mm+60)/10:.1f} cm in height or reduce the row count.')
    fig = clone_export_figure(panel.fig)
    fig.set_size_inches(width_mm / 25.4, height_mm / 25.4)
    fig.set_dpi(dpi)
    FigureCanvasAgg(fig)
    fig.set_facecolor('white')
    normalize_pole_labels(fig)
    colors = {'blue': '#0072B2', 'green': '#007A4D', 'yellow': '#A45A00', 'red': '#BA3038', 'purple': '#6C4594'}
    translations = [(to_rgba(palette[key])[:3], to_rgba(value)[:3])
                    for palette in PALETTES.values() for key, value in colors.items()]

    def print_color(value):
        try:
            original = to_rgba(value)
            for source, destination in translations:
                if np.allclose(original[:3], source):
                    return (*destination, original[3])
        except (ValueError, TypeError):
            pass
        return value

    def sharpen_poles(collection):
        label = collection.get_label()
        if label == 'Stable poles':
            collection.set_sizes(np.full_like(np.asarray(collection.get_sizes()), 5.0))
            collection.set_alpha(1.0)
            collection.set_linewidths(0.22)
            collection.set_edgecolors('white')
        elif label == 'Unstable poles':
            collection.set_sizes(np.full_like(np.asarray(collection.get_sizes()), 1.65))
            collection.set_alpha(0.5)
            collection.set_linewidths(0.0)
        else:
            collection.set_sizes(np.asarray(collection.get_sizes())*0.10)

    for text in fig.findobj(Text):
        text.set_color('#17212A')
        text.set_fontsize(font_size)
        if text.get_zorder() == 30:
            text.set_visible(False)
    for ax in fig.axes:
        ax.set_facecolor('white')
        ax.tick_params(colors='#17212A', labelsize=font_size-0.5, width=0.6)
        for spine in ax.spines.values():
            spine.set_color('#73818C')
            spine.set_linewidth(0.6)
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_fontsize(font_size)
        if hasattr(ax, 'zaxis'):
            ax.zaxis.label.set_fontsize(font_size)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        ax.set_title(textwrap.fill(ax.get_title(), width=75 if width_mm >= 130 else 38), fontsize=font_size+1)
        for line in ax.lines:
            line.set_color(print_color(line.get_color()))
            line.set_markerfacecolor(print_color(line.get_markerfacecolor()))
            line.set_markeredgecolor(print_color(line.get_markeredgecolor()))
            line.set_linewidth(min(1.2, max(0.65, line.get_linewidth())))
            line.set_markersize(min(3.2, line.get_markersize()))
            if hasattr(ax, '_frequency_values'):
                line.set_linewidth(0.5)
                line.set_alpha(0.4 if line.get_linestyle() == '--' else 0.28)
        for collection in ax.collections:
            # Preserve quantitative colormaps such as the MAC heatmap.
            if collection.get_array() is not None:
                continue
            if hasattr(ax, '_frequency_values') and hasattr(collection, 'set_sizes'):
                sharpen_poles(collection)
            for getter, setter in ((collection.get_facecolors, collection.set_facecolors),
                                   (collection.get_edgecolors, collection.set_edgecolors)):
                values = getter()
                if len(values):
                    setter([print_color(value) for value in values])
        for gridline in ax.get_xgridlines() + ax.get_ygridlines():
            gridline.set_color('#AAB4BD')
            gridline.set_alpha(0.35)
            gridline.set_linewidth(0.45)
        legend = ax.get_legend()
        if legend is not None:
            if width_mm < 110:
                # A screen legend can exceed a single printed column.
                handles = legend.legend_handles
                labels = [textwrap.fill(text.get_text(), width=25) for text in legend.get_texts()]
                legend = ax.legend(handles, labels, loc='upper left', fontsize=font_size-1,
                                   handlelength=1.3, handletextpad=0.5,
                                   labelspacing=0.3, borderpad=0.4)
            legend.get_frame().set_facecolor('white')
            legend.get_frame().set_edgecolor('#AAB4BD')
            legend.get_frame().set_alpha(0.95)
            for text in legend.get_texts():
                text.set_fontsize(font_size-1)
            for handle in legend.legend_handles:
                if hasattr(handle, 'get_color'):
                    handle.set_color(print_color(handle.get_color()))
                if hasattr(handle, 'get_facecolors') and len(handle.get_facecolors()):
                    handle.set_facecolors([print_color(c) for c in handle.get_facecolors()])
                if hasattr(ax, '_frequency_values') and hasattr(handle, 'set_sizes'):
                    sharpen_poles(handle)
    if not show_unstable:
        for ax in fig.axes:
            if not hasattr(ax, '_frequency_values'):
                continue
            for collection in ax.collections:
                if collection.get_label() == 'Unstable poles':
                    collection.set_visible(False)
            legend = ax.get_legend()
            if legend is not None:
                items = [(handle, text.get_text()) for handle, text in zip(legend.legend_handles, legend.get_texts())
                       if text.get_text() != 'Unstable poles']
                if items:
                    ax.legend([item[0] for item in items], [item[1] for item in items],
                              loc='lower left', ncols=2, fontsize=font_size-1)
    for ax in fig.axes:
        if getattr(ax, '_joint_cov_heading', ''):
            heading = joint_cov_heading(ax, show_unstable)
            if len(fig.axes) == 1 and getattr(fig, '_suptitle', None) is not None:
                fig._suptitle.set_text(heading)
                ax.set_title('')
            else:
                ax.set_title(heading)
    title = getattr(fig, '_suptitle', None)
    if title is None and len(fig.axes) == 1 and hasattr(fig.axes[0], '_frequency_values'):
        title = fig.suptitle(fig.axes[0].get_title(), color='#17212A')
        fig.axes[0].set_title('')
    if title is not None:
        title.set_fontsize(font_size+1)
        title.set_text(textwrap.fill(title.get_text(), width=80 if width_mm >= 150 else 40))
        title.set_position((0.5, 0.98))
        title.set_ha('center')
        title.set_in_layout(True)
    try:
        if not any(hasattr(ax, 'zaxis') for ax in fig.axes):
            fig.tight_layout(pad=0.65, rect=(0, 0, 1, 0.97))
    except (ValueError, RuntimeError):
        fig.subplots_adjust(left=0.12, right=0.96, bottom=0.13, top=0.86)
    # Matplotlib tight_layout does not reserve space for rotated 3D axis labels.
    # Leave print margins without changing camera orientation or plotted values.
    for ax in fig.axes:
        if hasattr(ax, 'zaxis'):
            if len(fig.axes) == 1:
                ax.set_position((0.08, 0.22, 0.78, 0.60))
            else:
                position = ax.get_position()
                ax.set_position((position.x0+0.04*position.width,
                                 position.y0+0.17*position.height,
                                 position.width*0.82, position.height*0.65))
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.label.set_fontsize(font_size-1.5 if width_mm < 110 else font_size)
                axis.labelpad = 2
            ax.tick_params(labelsize=font_size-2 if width_mm < 110 else font_size-1, pad=1)
    if not include_table and len(fig.axes) == 1 and hasattr(fig.axes[0], '_frequency_values'):
        # Keep the stabilization diagram as the main printed content.
        # Short labels and a separate legend leave every pole visible.
        graph = fig.axes[0]
        graph.set_xlabel('Frequency (Hz)')
        graph.set_ylabel('Model order')
        if title is not None:
            heading = joint_cov_heading(graph, show_unstable)
            if not heading:
                heading = getattr(panel, '_article_heading', None) or title.get_text() or 'SSI'
                heading = heading.replace('Modal identification ', '')
                if not show_unstable:
                    heading += ' · stable poles'
            title.set_text(heading)
            title.set_position((0.5, 1-2/height_mm))
        legend = graph.get_legend()
        if legend is not None:
            labels = {'Unstable poles': 'Unstable poles', 'Stable poles': 'Stable poles',
                      'SSI-COV frequencies': 'SSI-COV', 'SSI-DATA frequencies': 'SSI-DATA', 'FDD peaks': 'FDD'}
            texts = [labels.get(text.get_text(), text.get_text()) for text in legend.get_texts()]
            graph.legend(legend.legend_handles, texts, loc='lower center',
                bbox_to_anchor=(0.5, 1.025), ncols=4 if width_mm >= 110 else 2,
                fontsize=font_size-1, handlelength=1.3, handletextpad=0.4,
                columnspacing=0.8, borderpad=0.2, frameon=False)
        left_mm = max(15.0, font_size*1.8)
        bottom_mm = max(12.0, font_size*1.5)
        top_mm = max(13.0 if width_mm >= 110 else 17.0, font_size*1.5)
        graph.set_position((left_mm/width_mm, bottom_mm/height_mm,
                            1-(left_mm+5)/width_mm, 1-(bottom_mm+top_mm)/height_mm))
    if not include_table:
        layout_article_charts(fig, width_mm, height_mm, font_size,
            full_3d_legend=full_3d_legend, show_3d_title=show_3d_title, keep_3d_view=keep_3d_view,
            show_mac_values=show_mac_values, show_mac_frequencies=show_mac_frequencies)
    if include_table:
        data_axes = list(fig.axes)
        # A module figure combines native chart artists and a typeset result table.
        # Its physical font size stays readable when inserted at the chosen width.
        if len(data_axes) != 1 or hasattr(data_axes[0], 'zaxis'):
            raise ValueError('The chart and table export is available for the 2D stabilization diagram.')
        graph = data_axes[0]
        table_fraction = table_height_mm/height_mm
        graph_top = 0.83 if width_mm >= 110 else 0.79
        graph.set_position((0.10, table_fraction+0.20, 0.87, graph_top-table_fraction-0.20))
        graph.set_title('')
        graph.set_xlabel('Frequency (Hz)')
        graph.set_ylabel('Model order')
        legend = graph.get_legend()
        if legend is not None:
            labels = {'Unstable poles': 'Unstable poles', 'Stable poles': 'Stable poles',
                    'SSI-COV frequencies': 'SSI-COV', 'FDD peaks': 'FDD'}
            texts = [labels.get(text.get_text(), text.get_text()) for text in legend.get_texts()]
            legend = graph.legend(legend.legend_handles, texts, loc='lower center',
                bbox_to_anchor=(0.5, 1.015), ncols=4 if width_mm >= 110 else 2, fontsize=font_size-1,
                handlelength=1.3, handletextpad=0.4, columnspacing=0.8, borderpad=0.2, frameon=False)
        if title is not None:
            title.set_visible(False)
        fig.text(0.5, 0.965, 'BRIDGE VIBRATION ANALYSIS', ha='center', va='top',
                 fontsize=font_size+1, fontweight='bold', color='#17212A')
        heading = joint_cov_heading(graph, show_unstable)
        if not heading:
            heading = getattr(panel, '_article_heading', 'Modal identification')
            if not show_unstable:
                heading += ' · stable poles'
        fig.text(0.5, 0.915, heading,
                 ha='center', va='top', fontsize=font_size, color='#17212A')
        table_axis = fig.add_axes((0.035, 0.085, 0.93, table_fraction))
        table_axis.axis('off')
        columns = [('Modo', 'Mode', 0), ('Frecuencia_Hz', 'f (Hz)', 4),
                   ('Periodo_s', 'T (s)', 4), ('Amortiguamiento_%', 'ζ (%)', 3),
                   ('MAC_mediana', 'MAC', 3), ('Polos', 'Poles', 0), ('Cluster', 'Cluster', 0)]
        columns = [item for item in columns if item[0] in selection.columns]
        if not columns:
            raise ValueError('The loaded table does not contain the expected modal parameters.')
        def value_text(value, digits):
            try:
                numeric = float(value)
                if not np.isfinite(numeric):
                    return '—'
                return f'{numeric:.{digits}f}'
            except (ValueError, TypeError):
                return str(value)
        cells = [[value_text(row[key], digits) for key, _, digits in columns]
                 for _, row in selection.iterrows()]
        table = table_axis.table(cellText=cells, colLabels=[label for _, label, _ in columns],
                                 cellLoc='center', colLoc='center', bbox=(0, 0, 1, 1))
        table.auto_set_font_size(False)
        table.set_fontsize(font_size)
        for (row, column), cell in table.get_celld().items():
            cell.set_edgecolor('#BCCAD8')
            cell.set_linewidth(0.4)
            cell.set_facecolor('#E8EFF8' if row == 0 else 'white')
            cell.get_text().set_color('#17212A')
            if row == 0:
                cell.get_text().set_fontweight('bold')
        end = table_start+len(selection)-1
        note = f'Rows {table_start}–{end} of {len(table_data)} modes · complete table in the results workbook'
        fig.text(0.035, 0.025, textwrap.fill(note, width=85 if width_mm >= 130 else 44),
                 fontsize=font_size-1, color='#374B60', ha='left', va='bottom')
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        if any(cell.get_text().get_window_extent(renderer).width > cell.get_window_extent(renderer).width*0.94
               for cell in table.get_celld().values()):
            raise ValueError('The text does not fit in the table. Increase the width or reduce the font size.')
    from fdd_labels import layout_labels
    layout_labels(fig)
    with mpl.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'}):
        fig.savefig(target, dpi=dpi, facecolor='white', transparent=False, bbox_inches=None)
    return target
