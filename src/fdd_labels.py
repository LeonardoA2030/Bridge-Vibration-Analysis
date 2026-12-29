"""Peak frequency annotation and collision-free label placement for FDD spectra."""
import numpy as np
import pandas as pd


def label_peaks(axis, curves, peaks, max_labels=12):
    """Annotate the strongest identified FDD singular-value peaks on ``axis``."""
    for artist in list(axis.texts) + list(axis.lines):
        if getattr(artist, '_fdd_peak_label', False):
            artist.remove()
    if curves is None or peaks is None or not len(curves) or not len(peaks):
        return []
    frequency = pd.to_numeric(curves['Frecuencia_Hz'], errors='coerce').to_numpy()
    candidates = []
    for _, row in peaks.iterrows():
        column = str(row.get('Valor_singular', 'SV1'))
        if column not in curves:
            continue
        value = float(row['Frecuencia_FDD_Hz'])
        if not np.isfinite(value) or not axis.get_xlim()[0] <= value <= axis.get_xlim()[1]:
            continue
        index = int(np.nanargmin(abs(frequency - value)))
        height = float(curves[column].iloc[index])
        if not np.isfinite(height) or height <= 0:
            continue
        candidates.append((height, value, column))
    # One label for a repeated frequency, located on the strongest SV peak.
    unique = {}
    for candidate in sorted(candidates, reverse=True):
        unique.setdefault(round(candidate[1], 9), candidate)
    selected = sorted(unique.values(), reverse=True)
    if int(max_labels) > 0:
        selected = selected[:int(max_labels)]
    selected.sort(key=lambda item: item[1])
    curve_colors = {line.get_label(): line.get_color() for line in axis.lines}
    labels = []
    # Reserve headroom for the label over the largest peak.
    if selected:
        bottom, top = axis.get_ylim()
        axis.set_ylim(bottom, max(top, max(item[0] for item in selected) * 3))
    for height, value, column in selected:
        color = curve_colors.get(column, '#0072B2')
        marker, = axis.plot([value], [height], marker='o', markersize=3.5,
                            linestyle='none', color=color, label='_nolegend_')
        marker._fdd_peak_label = True
        annotation = axis.annotate(f'{value:.3f} Hz', xy=(value, height),
            xytext=(0, 9), textcoords='offset points',
            ha='center', va='bottom', fontsize=8, color='#17212A',
            bbox={'boxstyle': 'round,pad=.16', 'fc': 'white', 'ec': color, 'lw': 0.5, 'alpha': 0.95},
            arrowprops={'arrowstyle': '-', 'color': color, 'lw': 0.6},
            annotation_clip=True, zorder=15)
        annotation._fdd_peak_label = True
        labels.append({'frequency_Hz': value, 'SV': column, 'PSD': height})
    return labels


def layout_labels(figure):
    """Fit peak labels at the final screen/print size without overlapping text."""
    from matplotlib.text import Text
    annotations = [(axis, [text for text in axis.texts
                           if getattr(text, '_fdd_peak_label', False) and text.get_visible()])
                   for axis in figure.axes]
    if not any(items for _, items in annotations):
        return
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis, items in annotations:
        occupied = []
        for annotation in sorted(items, key=lambda item: -item.xy[1]):
            offsets = [(0, 9), (0, 24), (0, -24), (24, 9), (-24, 9),
                       (0, 40), (32, 24), (-32, 24), (0, -40),
                       (45, 9), (-45, 9), (0, 56), (45, 40), (-45, 40)]
            for offset in offsets:
                annotation.set_position(offset)
                annotation.update_positions(renderer)
                box = Text.get_window_extent(annotation, renderer).expanded(1.10, 1.25)
                contained = (box.x0 >= axis.bbox.x0 + 2 and box.x1 <= axis.bbox.x1 - 2
                             and box.y0 >= axis.bbox.y0 + 2 and box.y1 <= axis.bbox.y1 - 2)
                if contained and not any(box.overlaps(other) for other in occupied):
                    break
            occupied.append(box)
