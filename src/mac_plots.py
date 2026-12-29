"""Modal Assurance Criterion (MAC) matrix screen and print plotting."""
import copy
import numpy as np


def draw_mac(panel, values, frequencies, record):
    import pandas as pd
    import plotting as plots
    axis = panel.reset()
    panel._manual_layout = True
    panel.fig.subplots_adjust(left=0.10, right=0.88, bottom=0.15, top=0.91)
    rows, columns = values.shape
    axis._mac_matrix_plot = True
    axis._mac_frequencies = list(frequencies)
    image = axis.imshow(values, vmin=0, vmax=1, cmap='viridis', interpolation='nearest')
    axis.set_xticks(np.arange(columns), labels=[f'M{i+1}' for i in range(columns)])
    axis.set_yticks(np.arange(rows), labels=[f'M{i+1}' for i in range(rows)])
    axis.set(xlabel='Mode j', ylabel='Mode i', title=f'MAC Matrix · Record {record}')
    for i in range(rows):
        for j in range(columns):
            value = values[i, j]
            if np.isfinite(value):
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.2126*red+0.7152*green+0.0722*blue
                axis.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=8,
                          color='black' if luminance > 0.55 else 'white')
    bar = panel.fig.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    bar.ax.set_title('MAC', fontsize=10)
    cells = pd.DataFrame([{'i': i, 'j': j, 'MAC': values[i, j]}
                          for i in range(rows) for j in range(columns)])
    def describe(row):
        i, j = int(row['i']), int(row['j'])
        text = f'M{i+1} × M{j+1}\nMAC: {row["MAC"]:.5f}'
        for index in (i, j):
            if index < len(frequencies) and np.isfinite(frequencies[index]):
                text += f'\nM{index+1}: {frequencies[index]:.5f} Hz'
        return text
    plots.cursor_card(panel, axis, cells['j'], cells['i'], cells, describe)
    panel.draw()


def is_mac_axis(axis):
    return bool(getattr(axis, '_mac_matrix_plot', False) or
                ('mac matrix' in axis.get_title().lower() and len(axis.images) == 1))


def screen_style(fig, axis):
    if not axis.images:
        return
    values = np.asarray(axis.images[0].get_array())
    rows, columns = values.shape
    points = min(axis.bbox.width/columns, axis.bbox.height/rows)*72/fig.dpi
    letters = min(8.0, points/2.65)
    axis.tick_params(labelsize=min(9.0, max(6.0, points*0.7)), pad=2)
    for tick in axis.get_xticklabels():
        tick.set_rotation(90)
        tick.set_ha('center')
        tick.set_va('top')
    for text in axis.texts:
        if text.get_zorder() != 30:
            text.set_fontsize(letters)
            text.set_visible(letters >= 4.5)


def layout_mac(fig, axis, width_mm, height_mm, font_size,
               show_values=True, show_frequencies=False):
    from matplotlib.ticker import FixedLocator, FormatStrFormatter
    image = axis.images[0]
    values = np.asarray(image.get_array()).copy()
    rows, columns = values.shape
    cmap, norm = image.get_cmap(), copy.copy(image.norm)
    heading = axis.get_title().replace('Registro ', 'Record ')
    frequencies = getattr(axis, '_mac_frequencies', None)
    left = 21.0 if show_frequencies else 12.0
    bottom = 24.0 if show_frequencies else 14.0
    right, top = 13.0, 10.0
    size = min(width_mm-left-right, height_mm-bottom-top)
    cell_mm = size/max(rows, columns)
    number_size = min(font_size-1.0, cell_mm*72/25.4/2.65)
    if size < 28:
        raise ValueError('Increase the MAC figure width and height.')
    if show_values and number_size < 5.0:
        minimum = max(rows, columns)*5.0*2.65*25.4/72
        raise ValueError(f'For readable cell values, use at least {(minimum+left+right)/10:.1f} cm in width '
                         f'and {(minimum+bottom+top)/10:.1f} cm in height, or clear "Show cell values".')
    # Render native vector cells instead of enlarging a screenshot or bitmap.
    for other in list(fig.axes):
        if other is not axis and other.get_label() == '<colorbar>':
            fig.delaxes(other)
    for text in list(axis.texts):
        text.remove()
    image.remove()
    mesh = axis.pcolormesh(np.arange(columns+1)-0.5, np.arange(rows+1)-0.5,
                          values, cmap=cmap, norm=norm, shading='flat',
                          linewidth=0.18, edgecolors='#EDF0F3', rasterized=False,
                          antialiased=False)
    axis.set(xlim=(-0.5, columns-0.5), ylim=(rows-0.5, -0.5), aspect='equal')
    axis.set_title('')
    axis.grid(False)
    axis.set_xticks(np.arange(columns))
    axis.set_yticks(np.arange(rows))
    def labels(count):
        return [f'M{i+1}\n{frequencies[i]:.2f} Hz'
                if show_frequencies and frequencies is not None and i < len(frequencies)
                and np.isfinite(frequencies[i]) else f'M{i+1}' for i in range(count)]
    axis.set_xticklabels(labels(columns), rotation=90, ha='center', va='top')
    axis.set_yticklabels(labels(rows))
    tick_size = min(font_size-1.0, max(5.5, cell_mm*72/25.4*0.7))
    axis.tick_params(axis='both', labelsize=tick_size, length=0, pad=2)
    axis.set_xlabel('Mode j', fontsize=font_size, labelpad=3)
    axis.set_ylabel('Mode i', fontsize=font_size, labelpad=3)
    for spine in axis.spines.values():
        spine.set_color('#7F8B94')
        spine.set_linewidth(0.4)
    axis.set_position((left/width_mm, (bottom+(height_mm-bottom-top-size)/2)/height_mm,
                       size/width_mm, size/height_mm))
    position = axis.get_position()
    color_axis = fig.add_axes((position.x1+3.0/width_mm, position.y0,
                              3.0/width_mm, position.height), label='<colorbar>')
    bar = fig.colorbar(mesh, cax=color_axis)
    if bar.solids is not None:
        bar.solids.set_rasterized(False)
    bar.locator = FixedLocator(np.linspace(0, 1, 6))
    bar.formatter = FormatStrFormatter('%.1f')
    bar.update_ticks()
    color_axis.tick_params(labelsize=font_size-1.5, length=2, width=0.4, pad=2)
    color_axis.set_title('MAC', fontsize=font_size-1.0, pad=4)
    bar.outline.set_linewidth(0.4)
    if show_values:
        for i in range(rows):
            for j in range(columns):
                value = values[i, j]
                if np.isfinite(value):
                    red, green, blue, _ = cmap(norm(value))
                    luminance = 0.2126*red+0.7152*green+0.0722*blue
                    axis.text(j, i, f'{value:.2f}', ha='center', va='center',
                              fontsize=number_size, color='black' if luminance > 0.55 else 'white')
    previous = getattr(fig, '_suptitle', None)
    if previous is not None:
        previous.set_visible(False)
    fig.suptitle(heading, x=0.5, y=1.0-2.0/height_mm, fontsize=font_size+1.0,
                 ha='center', va='top', color='#17212A').set_visible(True)
    fig._article_mac_values = values
    fig._article_mac_number_size = number_size if show_values else None
    fig._article_mac_show_frequencies = show_frequencies
    fig.canvas.draw()
