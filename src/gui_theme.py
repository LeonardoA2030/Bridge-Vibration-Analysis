"""Light and dark ttk themes and DPI-aware widget styling."""
from __future__ import annotations
import ctypes
import os
import sys
import tkinter as tk
from tkinter import ttk, font as tkfont

PALETTES = {
    'Light · Ocean blue': {
        'bg': '#F2F5FA', 'panel': '#FFFFFF', 'panel2': '#E8EFF8',
        'input': '#FFFFFF', 'border': '#C9D7E7', 'text': '#1B304A',
        'muted': '#586D87', 'accent': '#176BD1', 'active': '#0D55AE',
        'on_accent': '#FFFFFF', 'selected': '#DDEBFF',
        'blue': '#1474C4', 'green': '#218761', 'yellow': '#A77008',
        'red': '#C6434B', 'purple': '#8167BE',
    },
    'Dark · Cyan': {
        'bg': '#0C1828', 'panel': '#12243A', 'panel2': '#1A304A',
        'input': '#162D46', 'border': '#334C69', 'text': '#EAF3FD',
        'muted': '#A9BBD0', 'accent': '#24BED4', 'active': '#61D6E6',
        'on_accent': '#09242D', 'selected': '#254B68',
        'blue': '#53C4F2', 'green': '#6CCC9D', 'yellow': '#F0BD58',
        'red': '#F08991', 'purple': '#C4AFF4',
    },
}


def enable_windows_dpi():
    """Set DPI awareness before Tk exists; manifest is preferred for frozen builds."""
    if os.name != 'nt':
        return
    try:
        fn = ctypes.windll.user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_bool
        if fn(ctypes.c_void_p(-4)):
            return
        # An executable manifest may already have established awareness.
        if ctypes.windll.kernel32.GetLastError() == 5:
            return
    except (OSError, AttributeError):
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (OSError, AttributeError):
        pass


def palette_for(widget):
    current = widget
    while current is not None:
        if hasattr(current, '_ui_palette'):
            return current._ui_palette
        current = getattr(current, 'master', None)
    return PALETTES['Light · Ocean blue']


def descendants(widget):
    for child in widget.winfo_children():
        yield child
        yield from descendants(child)


def recolor_artist(artist, color_map):
    """Recolor existing lines, scatter points and legend keys on theme change."""
    import numpy as np
    from matplotlib.colors import to_rgba
    try:
        value = artist.get_color()
        if isinstance(value, str) and value in color_map:
            artist.set_color(color_map[value])
    except (AttributeError, ValueError):
        pass
    for component in ('facecolors', 'edgecolors'):
        try:
            colors = getattr(artist, 'get_'+component)().copy()
            for old, new in color_map.items():
                matches = np.isclose(colors[:, :3], to_rgba(old)[:3]).all(axis=1)
                colors[matches, :3] = to_rgba(new)[:3]
            getattr(artist, 'set_'+component)(colors)
        except (AttributeError, ValueError, IndexError):
            pass


def configure_styles(app, name):
    main = sys.modules[app.__class__.__module__]
    import plotting as plots
    import matplotlib
    from cycler import cycler
    p = PALETTES[name]
    app._ui_palette = p
    app._ui_theme_name = name
    for constant, value in {
        'DARK_BG': p['bg'], 'DARK_PANEL': p['panel'], 'DARK_PANEL_2': p['panel2'],
        'DARK_INPUT': p['input'], 'DARK_BORDER': p['border'], 'DARK_TEXT': p['text'],
        'DARK_MUTED': p['muted'], 'ACCENT': p['accent'], 'ACCENT_ACTIVE': p['active'],
        'SUCCESS': p['green'], 'WARNING': p['yellow'], 'DANGER': p['red'],
    }.items():
        setattr(main, constant, value)
    for constant, key in {'TEXT': 'text', 'BLUE': 'blue', 'GREEN': 'green', 'YELLOW': 'yellow', 'RED': 'red', 'PURPLE': 'purple'}.items():
        setattr(plots, constant, p[key])
    matplotlib.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 14, 'axes.labelsize': 14,
        'axes.titlesize': 16, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
        'figure.facecolor': p['panel'], 'axes.facecolor': p['panel'],
        'text.color': p['text'], 'axes.labelcolor': p['text'],
        'xtick.color': p['text'], 'ytick.color': p['text'],
        'grid.color': p['muted'], 'savefig.dpi': 300,
        'savefig.facecolor': 'auto', 'savefig.edgecolor': 'auto',
        'axes.prop_cycle': cycler(color=[p['blue'], p['yellow'], p['green'], p['red'], p['purple']]),
    })
    app.configure(bg=p['bg'])
    for family in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkCaptionFont'):
        tkfont.nametofont(family, root=app).configure(family='Segoe UI', size=13)
    tkfont.nametofont('TkFixedFont', root=app).configure(family='Consolas', size=13)
    st = ttk.Style(app)
    st.configure('.', font=('Segoe UI', 13), background=p['bg'], foreground=p['text'], fieldbackground=p['input'])
    st.configure('TFrame', background=p['bg'])
    st.configure('PlotActions.TFrame', background=p['panel2'])
    st.configure('TLabel', background=p['bg'], foreground=p['text'])
    st.configure('Title.TLabel', background=p['bg'], foreground=p['text'], font=('Segoe UI', 24, 'bold'), padding=(0, 4))
    st.configure('Note.TLabel', background=p['bg'], foreground=p['muted'], font=('Segoe UI', 12))
    for style in ('TLabelframe', 'Section.TLabelframe'):
        st.configure(style, background=p['bg'], bordercolor=p['border'], lightcolor=p['border'], darkcolor=p['border'], borderwidth=1)
        st.configure(style+'.Label', foreground=p['blue'], background=p['bg'], font=('Segoe UI', 13, 'bold'), padding=(0, 4))
    for style in ('TEntry', 'TSpinbox', 'TCombobox'):
        st.configure(style, fieldbackground=p['input'], foreground=p['text'], insertcolor=p['text'],
                     background=p['panel2'], arrowcolor=p['text'], bordercolor=p['border'], padding=(9, 8))
    st.map('TCombobox', fieldbackground=[('readonly', p['input']), ('disabled', p['panel2'])],
           foreground=[('disabled', p['muted']), ('readonly', p['text'])],
           selectbackground=[('readonly', p['selected'])], selectforeground=[('readonly', p['text'])])
    for style in ('TCheckbutton', 'TRadiobutton'):
        st.configure(style, background=p['bg'], foreground=p['text'], font=('Segoe UI', 13), padding=(3, 4))
        st.map(style, background=[('active', p['bg'])], foreground=[('disabled', p['muted'])])
    for style in ('TButton', 'Bold.TButton', 'GraphAction.TButton', 'GraphPrimary.TButton', 'GraphAction.TMenubutton'):
        primary = style in ('Bold.TButton', 'GraphPrimary.TButton')
        graph_action = style.startswith('Graph')
        st.configure(style, font=('Segoe UI', 14 if graph_action else 13, 'bold'),
                     padding=(22, 13) if graph_action else (20, 13), borderwidth=1,
                     background=p['accent'] if primary else p['panel'],
                     foreground=p['on_accent'] if primary else p['blue'],
                     bordercolor=p['accent'] if primary else p['border'],
                     lightcolor=p['accent'] if primary else p['border'],
                     darkcolor=p['accent'] if primary else p['border'])
        st.map(style, background=[('disabled', p['panel2']), ('pressed', p['active']), ('active', p['active'] if primary else p['selected'])],
               foreground=[('disabled', p['muted']), ('pressed', p['on_accent']), ('active', p['on_accent'] if primary else p['blue'])])
    st.configure('TNotebook', background=p['bg'], borderwidth=0, tabmargins=(0, 5, 0, 5))
    st.configure('TNotebook.Tab', font=('Segoe UI', 11, 'bold'), padding=(16, 12),
                 background=p['panel2'], foreground=p['muted'], borderwidth=0)
    st.map('TNotebook.Tab', background=[('selected', p['accent']), ('active', p['selected'])],
           foreground=[('selected', p['on_accent']), ('active', p['text'])])
    st.configure('Treeview', font=('Segoe UI', 13), background=p['panel'], fieldbackground=p['panel'],
                 foreground=p['text'], rowheight=42, bordercolor=p['border'])
    st.map('Treeview', background=[('selected', p['selected'])], foreground=[('selected', p['text'])])
    st.configure('Treeview.Heading', font=('Segoe UI', 12, 'bold'), padding=(10, 13),
                 background=p['panel2'], foreground=p['blue'], relief='flat', bordercolor=p['border'])
    st.map('Treeview.Heading', background=[('active', p['selected'])])
    st.configure('Horizontal.TProgressbar', troughcolor=p['panel2'], background=p['accent'],
                 bordercolor=p['panel2'], lightcolor=p['accent'], darkcolor=p['accent'], thickness=8)
    for style in ('Vertical.TScrollbar', 'Horizontal.TScrollbar'):
        st.configure(style, background=p['border'], troughcolor=p['panel2'], arrowcolor=p['text'], bordercolor=p['panel2'], arrowsize=17)
    app.option_add('*TCombobox*Listbox.font', ('Segoe UI', 13))
    app.option_add('*TCombobox*Listbox.background', p['input'])
    app.option_add('*TCombobox*Listbox.foreground', p['text'])


def apply_theme(app, name):
    old = getattr(app, '_ui_palette', PALETTES['Light · Ocean blue'])
    configure_styles(app, name)
    p = app._ui_palette
    color_map = {old[key]: p[key] for key in ('text', 'blue', 'green', 'yellow', 'red', 'purple')}
    primary = ('Train and predict', 'Analyze records', 'Refresh Autoencoder', 'Compare AE records with SSI-COV', 'Process all')
    for widget in descendants(app):
        if isinstance(widget, ttk.Button) and widget.cget('text') in primary:
            widget.configure(style='Bold.TButton')
        if isinstance(widget, ttk.Treeview):
            for tag, key in [('NORMAL', 'green'), ('ALERT', 'yellow'), ('CRITICAL', 'red')]:
                widget.tag_configure(tag, foreground=p[key])
            if not hasattr(widget, '_hd_column_sizes'):
                widget._hd_column_sizes = {}
            heading_font = tkfont.Font(root=app, family='Segoe UI', size=12, weight='bold')
            for column in widget['columns']:
                original = widget._hd_column_sizes.setdefault(column, int(widget.column(column, 'width')))
                heading = widget.heading(column, 'text')
                widget.column(column, width=max(round(original*1.18), heading_font.measure(heading)+24))
        if isinstance(widget, (tk.Text, tk.Listbox)):
            widget.configure(background=p['input'], foreground=p['text'], selectbackground=p['selected'], selectforeground=p['text'])
            if isinstance(widget, tk.Text):
                widget.configure(insertbackground=p['text'])
        if isinstance(widget, ScrollPage):
            widget.canvas.configure(background=p['bg'])
        if isinstance(widget, (ttk.Label, ttk.Entry, ttk.Combobox, ttk.Spinbox, tk.Text)):
            try:
                spec = widget.cget('font')
                if spec and str(spec) not in ('TkDefaultFont', 'TkTextFont', 'TkFixedFont'):
                    font = tkfont.Font(root=app, font=spec).actual()
                    if 0 < font['size'] < 12:
                        font['size'] = 12
                        widget.configure(font=(font['family'], font['size'], font['weight'], font['slant']))
            except (tk.TclError, KeyError):
                pass
        if hasattr(widget, 'fig') and hasattr(widget, 'canvas') and hasattr(widget, 'toolbar'):
            widget.fig.patch.set_facecolor(p['panel'])
            if widget.fig._suptitle is not None:
                widget.fig._suptitle.set_color(p['text'])
            widget.canvas.get_tk_widget().configure(background=p['panel'])
            widget.toolbar.configure(background=p['panel2'])
            for child in widget.toolbar.winfo_children():
                try:
                    child.configure(background=p['panel2'], foreground=p['text'], activebackground=p['selected'], activeforeground=p['text'])
                    if getattr(child, '_image_file', None):
                        widget.toolbar._set_image_for_button(child)
                except (tk.TclError, AttributeError):
                    pass
            for ax in widget.fig.axes:
                for artist in [*ax.lines, *ax.texts, *ax.collections]:
                    recolor_artist(artist, color_map)
                legend = ax.get_legend()
                if legend:
                    for artist in legend.legend_handles:
                        recolor_artist(artist, color_map)
                    for label in legend.get_texts():
                        label.set_fontsize(max(label.get_fontsize(), 12))
                for text in ax.texts:
                    text.set_fontsize(max(text.get_fontsize(), 12))
                    if text is getattr(widget, '_cursor_annotation', None):
                        text.set_color(p['text'])
                        patch = text.get_bbox_patch()
                        if patch:
                            patch.set_facecolor(p['input'])
                            patch.set_edgecolor(p['border'])
            widget.draw()
    app.update_idletasks()


def install_theme_control(app):
    # Reuse the existing header row so the extra control does not consume graph height.
    header = app.winfo_children()[0]
    bar = next(child for child in header.winfo_children() if isinstance(child, ttk.Frame))
    control = ttk.Frame(bar)
    control.pack(side='right', padx=(12, 12))
    app.ui_theme_var = tk.StringVar(value=app._ui_theme_name)
    ttk.Label(control, text='Appearance').pack(side='left', padx=(0, 8))
    combo = ttk.Combobox(control, textvariable=app.ui_theme_var, values=tuple(PALETTES), state='readonly', width=20)
    combo.pack(side='left')
    combo.bind('<<ComboboxSelected>>', lambda event: apply_theme(app, app.ui_theme_var.get()))
    app.ui_theme_combo = combo
    apply_theme(app, app._ui_theme_name)


class ScrollPage(ttk.Frame):
    """Keep larger configuration controls reachable on smaller laptop displays."""
    def __init__(self, parent):
        super().__init__(parent)
        self.pack(fill='both', expand=True)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.canvas.configure(background=palette_for(parent)['bg'])
        self.scrollbar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.scrollbar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.content = ttk.Frame(self.canvas, padding=(0, 0, 10, 12))
        self.window = self.canvas.create_window((0, 0), window=self.content, anchor='nw')
        self.content.bind('<Configure>', lambda event: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda event: self.canvas.itemconfigure(self.window, width=event.width))
        self.bind_all('<MouseWheel>', self._wheel, add='+')

    def _wheel(self, event):
        # Scroll only while the pointer is over this page, not a plot or another tab.
        try:
            # Tcl owns the combobox popdown and its listbox. They are real Tk
            # windows but are absent from Tkinter's Python children dictionary;
            # winfo_containing() would try nametowidget() and raise KeyError.
            # Walk native window paths without converting them to Python objects.
            path = str(self.tk.call('winfo', 'containing', event.x_root, event.y_root))
            if not path:
                return
            if str(self.tk.call('winfo', 'toplevel', path)) != str(self.winfo_toplevel()):
                return
            while path:
                if path == str(self):
                    delta = getattr(event, 'delta', 0)
                    if delta:
                        steps = int(delta/120)
                        if not steps:
                            steps = 1 if delta > 0 else -1
                        self.canvas.yview_scroll(-steps, 'units')
                    return
                native_class = str(self.tk.call('winfo', 'class', path))
                # Controls with their own wheel behavior and plot canvases keep
                # their normal bindings; the enclosing page must not also scroll.
                if native_class in ('TCombobox', 'Combobox', 'Listbox', 'Text',
                                    'Treeview', 'TSpinbox', 'Spinbox', 'Menu'):
                    return
                if native_class == 'Canvas' and path != str(self.canvas):
                    return
                path = str(self.tk.call('winfo', 'parent', path))
        except tk.TclError:
            # A popup or page may have been destroyed between lookup and use.
            return
