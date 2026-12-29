"""Publication figure formatting utilities operating on cloned Matplotlib figures."""
from __future__ import annotations
import re
import textwrap
import numpy as np


def stabilization_axes(fig):
    """Yield axes in ``fig`` that represent stabilization diagrams."""
    for axis in fig.axes:
        labels = {item.get_label() for item in axis.collections}
        order_axis = axis.get_ylabel().lower() in ('order', 'model order', 'orden', 'orden del modelo')
        if hasattr(axis, '_frequency_values') or (order_axis and labels & {'Stable', 'Unstable', 'Stable poles', 'Unstable poles'}):
            yield axis


def method_name(fig):
    title = getattr(fig, '_suptitle', None)
    headings = ' '.join([title.get_text() if title else ''] + [axis.get_title() for axis in fig.axes])
    if 'mac matrix' in headings.lower():
        return 'MAC'
    for name in ('HDBSCAN', 'DBSCAN', 'LSTM', 'Autoencoder', 'SSI-DATA', 'FDD', 'SSI-COV'):
        if name.lower() in headings.lower():
            return name
    if 'anomaly' in headings.lower():
        return 'Autoencoder'
    return 'Graph'


def translate(text):
    """Map Spanish plot labels to English for publication figure export."""
    exact = {'Noise -1': 'Noise (-1)', 'Calibrated critical threshold': 'Critical threshold',
 'SSI-COV frequencies': 'SSI-COV', 'SSI-DATA frequencies': 'SSI-DATA',
 'Normalized anomaly index · logarithmic scale': 'Anomaly index · log scale',
 'Amortiguamiento (%)': 'Damping (%)',
 'Autoencoder · evolución entre registros': 'Anomaly evolution across records',
 'Frecuencia (Hz)': 'Frequency (Hz)',
 'Frecuencia FDD (Hz)': 'FDD Frequency (Hz)',
 'Frecuencia SSI-COV (Hz)': 'SSI-COV frequency (Hz)',
 'Frecuencia SSI-DATA (Hz)': 'SSI-DATA frequency (Hz)',
 'Frecuencia f₁ (Hz)': 'Frequency f1 (Hz)',
 'Frecuencia modal (Hz)': 'Modal frequency (Hz)',
 'LSTM · frecuencia observada y predicha': 'LSTM · observed and predicted f1',
 'MSE de reconstrucción': 'Reconstruction MSE',
 'Máximo puntual': 'Point maximum',
 'Orden del modelo': 'Model order',
 'P95 por registro': 'P95 per record',
 'Picos FDD': 'FDD peaks',
 'Picos críticos': 'Critical peaks',
 'Picos de alerta': 'Alert peaks',
 'Picos normales': 'Normal peaks',
 'Polos estables': 'Stable poles',
 'Polos inestables': 'Unstable poles',
 'Predicción de un paso': 'One-step validation',
 'Pronóstico recursivo': 'Recursive forecast',
 'Registro': 'Record',
 'Ruido (-1)': 'Noise (-1)',
 'SSI-COV': 'SSI-COV',
 'SSI-DATA': 'SSI-DATA',
 'Tiempo (s)': 'Time (s)',
 'Umbral crítico': 'Calibrated critical threshold',
 'Umbral de alerta': 'Warning threshold',
 'Valor singular / PSD': 'Singular value / PSD',
 'f₁ observada (SSI-COV)': 'Observed f1 (SSI-COV)',
 'Índice de anomalía': 'Anomaly index',
 'Índice de anomalía (MSE / umbral)': 'Anomaly index (MSE / warning threshold)',
 'Índice de anomalía · escala logarítmica': 'Anomaly index · logarithmic scale'}
    if text in exact:
        return exact[text]
    result = str(text).replace('Registro ', 'Record ').replace('Clúster ', 'Cluster ')
    result = result.replace('picos modales', 'modal peaks').replace('polos estables', 'stable poles')
    result = result.replace('Identificación modal ', 'Modal identification ')
    result = result.replace('3D Stabilization + ', 'SSI-COV 3D · ')
    result = result.replace('Corte de datos: ', 'Data cutoff: ')
    result = result.replace(' · escala completa', ' · Full').replace(' · escala robusta (P99)', ' · Robust (P99)')
    return result


def normalize_pole_labels(fig):
    for axis in stabilization_axes(fig):
        for item in axis.collections:
            if item.get_label() in ('Stable', 'Unstable'):
                item.set_label(item.get_label() + ' poles')
        if not hasattr(axis, '_frequency_values'):
            axis._frequency_values = []
        # Labels and handles must agree before the export hides optional poles.
        axis.legend(loc='lower left', ncols=2)


def print_markers(axis):
    """Scale scatter marker areas for print output while keeping relative sizes."""
    if hasattr(axis, '_frequency_values'):
        return
    for item in axis.collections:
        if item.get_array() is not None or not hasattr(item, 'set_sizes'):
            continue
        sizes = np.asarray(item.get_sizes(), dtype=float)
        positive = sizes[sizes > 0]
        if len(positive):
            item.set_sizes(sizes * 5.0 / np.median(positive))
        item.set_alpha(1.0)
        if 'noise' in item.get_label().lower():
            item.set_edgecolors('#59636D')
            item.set_linewidths(0.5)
        else:
            item.set_edgecolors('white')
            item.set_linewidths(0.18)
    for line in axis.lines:
        if line.get_marker() not in ('None', 'none', '', ' '):
            line.set_markersize(min(3.0, max(2.0, line.get_markersize())))
            line.set_markeredgewidth(0.2)


def _outside_legend(fig, axis, width_mm, font_size, y):
    handles, labels = axis.get_legend_handles_labels()
    pairs = [(handle, translate(label)) for handle, label in zip(handles, labels)]
    if not pairs:
        return None
    # Estimate columns from printed label width, then measure the rendered legend.
    compact_clusters = sum(label.startswith('Cluster ') for _, label in pairs) > 8
    if compact_clusters:
        pairs = [(handle, label.replace('Cluster ', 'C') if label.startswith('Cluster ') else '-1' if label == 'Noise (-1)' else label)
               for handle, label in pairs]
    longest = max(len(label) for _, label in pairs)
    cell_mm = max(12.0 if compact_clusters else 18.0, longest * (font_size-1) * 0.17 + 9.0)
    # Measure actual columns; mixed label lengths need less room than a grid
    # based on the longest label in every column.
    columns = max(1, min(10 if compact_clusters else 6, len(pairs),
                         int((width_mm-8)/(12.0 if compact_clusters else 18.0))))
    while True:
        legend = axis.legend([p[0] for p in pairs], [p[1] for p in pairs],
            loc='upper center', bbox_to_anchor=(0.5, y), bbox_transform=fig.transFigure,
            ncols=columns, fontsize=font_size-1, frameon=False, borderpad=0.15,
            handlelength=1.3, handletextpad=0.4, columnspacing=0.8,
            labelspacing=0.18 if compact_clusters else 0.4, markerscale=1.0,
            title='Cluster (−1: noise)' if compact_clusters else None,
            title_fontsize=font_size-1)
        fig.canvas.draw()
        bounds = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        if bounds.width <= 1-8/width_mm or columns == 1:
            return bounds
        columns -= 1


def layout_cluster_3d(fig, axis, width_mm, height_mm, font_size,
                      full_legend=False, show_title=False, keep_view=False):
    """A publication cube with fine grids and optional full category legend."""
    import math
    from matplotlib.markers import MarkerStyle
    from matplotlib.text import Text
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter

    title = getattr(fig, '_suptitle', None)
    heading = translate(axis.get_title() or (title.get_text() if title else ''))
    axis.set_title('')
    if title is not None:
        title.set_visible(False)
    if show_title:
        fig.suptitle(heading, x=0.5, y=1-2/height_mm, fontsize=font_size,
                     color='black', ha='center', va='top').set_visible(True)
    legend = axis.get_legend()
    if legend is not None:
        legend.remove()
    cluster_count = 0
    has_noise = False
    for item in axis.collections:
        if item.get_array() is not None or not hasattr(item, 'set_sizes'):
            continue
        sizes = np.asarray(item.get_sizes(), dtype=float)
        positive = sizes[sizes > 0]
        if len(positive):
            item.set_sizes(sizes * 2.4 / np.median(positive))
        item.set_alpha(1.0)
        if hasattr(item, 'set_depthshade'):
            item.set_depthshade(False)
        noise = 'noise' in item.get_label().lower() or 'ruido' in item.get_label().lower()
        if noise:
            has_noise = True
            marker = MarkerStyle('x')
            item.set_paths([marker.get_path().transformed(marker.get_transform())])
            item.set_facecolors('#666666')
            item.set_edgecolors('#666666')
            item.set_linewidths(0.4)
        else:
            cluster_count += 1
            item.set_edgecolors('none')
            item.set_linewidths(0.0)
    axis.set_xlabel('Frequency (Hz)')
    axis.set_ylabel('Damping (%)')
    axis.set_zlabel('MAC')
    if not keep_view:
        axis.view_init(elev=22, azim=-135, roll=0)
    axis.set_proj_type('ortho')
    axis.set_box_aspect((1, 1, 1), zoom=1.06)
    axis.grid(True)
    for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
        coordinate.set_pane_color((1.0, 1.0, 1.0, 1.0))
        coordinate.pane.set_edgecolor('#B8B8B8')
        coordinate.pane.set_linewidth(0.35)
        coordinate.line.set_color('#777777')
        coordinate.line.set_linewidth(0.45)
        coordinate._axinfo['grid'].update(color=(0.83, 0.83, 0.83, 1.0), linewidth=0.25, linestyle='-')
        coordinate._axinfo['tick'].update(inward_factor=0.0, outward_factor=0.16)
        coordinate.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        coordinate.labelpad = 1.0
        coordinate.label.set_fontsize(font_size)
    axis.zaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10], min_n_ticks=3))
    axis.zaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    axis.tick_params(colors='black', labelsize=font_size-1.5, pad=0.5, width=0.35)
    top_mm = 7.0 if show_title else 2.0
    bottom_mm = 13.0
    left_mm, right_mm = 3.0, 5.0
    if full_legend:
        handles, labels = axis.get_legend_handles_labels()
        labels = [translate(label).replace('Cluster ', 'C') for label in labels]
        letter_size = max(6.0, font_size-2.0)
        rows = max(1, int((height_mm-top_mm-bottom_mm)/(letter_size*25.4/72*1.35)))
        columns = max(1, math.ceil(len(labels)/rows))
        side_legend = axis.legend(handles, labels, loc='upper right',
            bbox_to_anchor=(1-2/width_mm, 1-top_mm/height_mm), bbox_transform=fig.transFigure,
            ncols=columns, fontsize=letter_size, frameon=False, borderpad=0.1,
            handlelength=0.8, handletextpad=0.35, columnspacing=0.55, labelspacing=0.2,
            title='Cluster', title_fontsize=letter_size)
        fig.canvas.draw()
        bounds = side_legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        right_mm = (1-bounds.x0)*width_mm+3.0
    if min(width_mm-left_mm-right_mm, height_mm-top_mm-bottom_mm) < 30:
        raise ValueError('Increase the figure size or disable the complete 3D legend.')
    axis.set_position((left_mm/width_mm, bottom_mm/height_mm,
        1-(left_mm+right_mm)/width_mm, 1-(top_mm+bottom_mm)/height_mm))
    note = f'Colors: {cluster_count} clusters'
    if has_noise:
        note += ' · gray ×: noise (-1)'
    fig.text(0.5, 2.5/height_mm, note, ha='center', va='bottom', fontsize=max(6.0, font_size-2.0))
    for text in fig.findobj(Text):
        text.set_fontfamily(['Times New Roman', 'DejaVu Serif'])
        text.set_color('black')
        text.set_fontweight('normal')
    fig._article_3d_paper = True
    fig._article_3d_full_legend = full_legend
    fig._article_3d_cluster_count = cluster_count
    fig.canvas.draw()
    # 3D labels project beyond the axes box, especially in square column figures.
    # Fit their rendered bounds while retaining the requested physical page size.
    for _ in range(6):
        renderer = fig.canvas.get_renderer()
        labels = [coordinate.label for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis)]
        for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
            lower, upper = sorted(coordinate.get_view_interval())
            labels.extend(tick.label1 for tick in coordinate.get_major_ticks()
                          if lower <= tick.get_loc() <= upper and tick.label1.get_visible())
        bounds = [label.get_window_extent(renderer).transformed(fig.transFigure.inverted())
                  for label in labels if label.get_visible() and label.get_text()]
        if not bounds:
            break
        left_over = max(0.0, 1.0/width_mm - min(box.x0 for box in bounds))
        right_over = max(0.0, max(box.x1 for box in bounds) - (1.0-1.0/width_mm))
        bottom_over = max(0.0, 7.0/height_mm - min(box.y0 for box in bounds))
        top_over = max(0.0, max(box.y1 for box in bounds) - (1.0-top_mm/height_mm))
        if max(left_over, right_over, bottom_over, top_over) < 0.001:
            break
        position = axis.get_position(original=True)
        axis.set_position((position.x0 + left_over, position.y0 + bottom_over,
                           position.width - left_over - right_over,
                           position.height - bottom_over - top_over))
        fig.canvas.draw()


def layout_article_charts(fig, width_mm, height_mm, font_size,
                          full_3d_legend=False, show_3d_title=False, keep_3d_view=False,
                          show_mac_values=True, show_mac_frequencies=False):
    """Apply the SSI-COV print hierarchy to other chart types without discarding artists."""
    axes = [axis for axis in fig.axes if axis.get_label() != '<colorbar>']
    kind = method_name(fig)
    from mac_plots import is_mac_axis, layout_mac
    mac_axis = next((axis for axis in axes if is_mac_axis(axis)), None)
    if mac_axis is not None:
        layout_mac(fig, mac_axis, width_mm, height_mm, font_size, show_mac_values, show_mac_frequencies)
        return
    for axis in axes:
        axis.set_xlabel(translate(axis.get_xlabel()))
        axis.set_ylabel(translate(axis.get_ylabel()))
        if hasattr(axis, 'zaxis'):
            axis.set_zlabel(translate(axis.get_zlabel()))
        print_markers(axis)
        if kind in ('DBSCAN', 'HDBSCAN'):
            for item in axis.collections:
                if item.get_array() is None and len(item.get_facecolors()):
                    colors = item.get_facecolors().copy()
                    light = np.mean(colors[:, :3], axis=1) > 0.6
                    colors[light, :3] *= 0.78
                    item.set_facecolors(colors)
            if hasattr(axis, 'zaxis'):
                axis.set_xlabel('f (Hz)')
                axis.set_ylabel('ζ (%)')
        if kind in ('FDD', 'DBSCAN', 'HDBSCAN'):
            for label in axis.texts:
                if (re.fullmatch(r'\d+(?:[.,]\d+)?\s*Hz', label.get_text())
                        and not getattr(label, '_fdd_peak_label', False)):
                    label.set_visible(False)
        if kind == 'FDD':
            guides = []
            for line in axis.lines:
                x = np.asarray(line.get_xdata())
                if len(x) == 2 and x[0] == x[1]:
                    line.set_color('#A45A00')
                    line.set_linewidth(0.5)
                    line.set_alpha(0.35)
                    guides.append(line)
            if guides:
                guides[0].set_label('FDD peaks')
    # SSI pole plots already have the approved physical layout in bridge_graphics.
    if len(axes) == 1 and hasattr(axes[0], '_frequency_values'):
        return
    if len(axes) == 1 and hasattr(axes[0], 'zaxis') and kind in ('DBSCAN', 'HDBSCAN'):
        layout_cluster_3d(fig, axes[0], width_mm, height_mm, font_size,
                         full_3d_legend, show_3d_title, keep_3d_view)
        return
    if len(axes) != 1:
        for axis in axes:
            heading = axis.get_title()
            if not getattr(axis, '_joint_cov_heading', ''):
                heading = translate(heading)
            axis.set_title(textwrap.fill(heading, width=55 if width_mm >= 130 else 30), fontsize=font_size+1)
            legend = axis.get_legend()
            if legend:
                for text in legend.get_texts():
                    text.set_text(translate(text.get_text()))
        return
    axis = axes[0]
    current_title = getattr(fig, '_suptitle', None)
    heading = axis.get_title() or (current_title.get_text() if current_title else '')
    heading = translate(heading)
    if kind in ('DBSCAN', 'HDBSCAN') and width_mm < 110:
        record = re.search(r'Record\s+([^·|]+)', heading)
        if record:
            heading = f'{kind} · Record {record.group(1).strip()}'
    line_width = max(25, int((width_mm-12)/(font_size*0.18)))
    heading = textwrap.fill(heading, width=line_width)
    axis.set_title('')
    fig.suptitle(heading, x=0.5, y=1-2/height_mm, ha='center', va='top',
                 fontsize=font_size+1, color='#17212A')
    title_lines = max(1, heading.count('\n')+1)
    title_mm = 3 + title_lines*(font_size+1)*25.4/72*1.25
    bounds = _outside_legend(fig, axis, width_mm, font_size, 1-title_mm/height_mm)
    top_mm = max(10.0, (1-bounds.y0)*height_mm+2 if bounds else title_mm+2)
    left_mm = max(15.0, font_size*1.8)
    bottom_mm = max(12.0, font_size*1.5)
    right_mm = 5.0
    if len(fig.axes) > 1:
        # Keep a quantitative colorbar and its ticks; reserve its printed width.
        right_mm = 20.0
        for colorbar in fig.axes:
            if colorbar is not axis:
                colorbar.set_position((1-15/width_mm, bottom_mm/height_mm,
                    3/width_mm, 1-(bottom_mm+top_mm)/height_mm))
    if hasattr(axis, 'zaxis'):
        left_mm = 9.0
        right_mm = 12.0
        bottom_mm = max(bottom_mm, 16.0)
        for coordinate in (axis.xaxis, axis.yaxis, axis.zaxis):
            coordinate.labelpad = 2
        axis.tick_params(labelsize=font_size-1.5, pad=1)
    if height_mm-top_mm-bottom_mm < 22:
        raise ValueError(f'{kind}: for this legend, use at least {(top_mm+bottom_mm+22)/10:.1f} cm in height or increase the width.')
    axis.set_position((left_mm/width_mm, bottom_mm/height_mm,
                       1-(left_mm+right_mm)/width_mm, 1-(bottom_mm+top_mm)/height_mm))
    fig.canvas.draw()
    fig._article_method = kind

