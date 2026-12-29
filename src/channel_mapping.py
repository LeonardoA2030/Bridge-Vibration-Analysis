"""Physical axis mapping metadata (longitudinal, transverse, vertical) for sensor channels."""
from __future__ import annotations

AXES = ("X", "Y", "Z")
DIRECTIONS = ("Sin asignar", "Longitudinal", "Transversal", "Vertical")
STATUSES = ("No confirmada", "Asumida", "Confirmada")
GLOBAL_OFFSETS = {"Longitudinal": 0, "Transversal": 1, "Vertical": 2}
DISPLAY_NAMES = {"Sin asignar": "Unassigned", "Longitudinal": "Longitudinal",
    "Transversal": "Transverse", "Vertical": "Vertical", "No confirmada": "Unconfirmed",
    "Asumida": "Assumed", "Confirmada": "Confirmed"}


def display_name(value):
    return DISPLAY_NAMES.get(value, value)


def display_variable(app, variable):
    """Create an English display StringVar synchronized with an internal channel code."""
    import tkinter as tk
    if not hasattr(app, '_axis_display_variables'):
        app._axis_display_variables = {}
    key = str(variable)
    if key in app._axis_display_variables:
        return app._axis_display_variables[key]
    displayed = tk.StringVar(master=app, value=display_name(variable.get()))
    reverse = {label: code for code, label in DISPLAY_NAMES.items()}
    active = [False]
    def from_model(*_):
        if active[0]:
            return
        active[0] = True
        try:
            displayed.set(display_name(variable.get()))
        finally:
            active[0] = False
    def to_model(*_):
        if active[0]:
            return
        active[0] = True
        try:
            variable.set(reverse.get(displayed.get(), displayed.get()))
        finally:
            active[0] = False
    variable.trace_add('write', from_model)
    displayed.trace_add('write', to_model)
    app._axis_display_variables[key] = displayed
    return displayed


def mapping_from_config(cfg):
    return {axis: getattr(cfg, f"axis_{axis.lower()}_direction", "Sin asignar") for axis in AXES}


def validate_mapping(mapping, status="No confirmada"):
    if set(mapping) != set(AXES) or any(value not in DIRECTIONS for value in mapping.values()):
        raise ValueError("Select a valid physical direction for each X, Y and Z channel.")
    if status not in STATUSES:
        raise ValueError("Select an orientation status: unconfirmed, assumed or confirmed.")
    assigned = [value for value in mapping.values() if value != "Sin asignar"]
    if len(assigned) != len(set(assigned)):
        raise ValueError("Assign each physical direction to only one channel. Choose 'Unassigned' when information is missing.")
    return dict(mapping)


def channel_label(axis, mapping):
    return f"{short_channel_label(axis, mapping)} · {display_name(mapping.get(axis, 'Sin asignar'))}"


def short_channel_label(axis, mapping):
    component = f"C{AXES.index(axis)+1}"
    physical = {'Longitudinal': 'X', 'Transversal': 'Y', 'Vertical': 'Z'}.get(mapping.get(axis))
    return physical if physical else component


def table_scope_label(value, mapping):
    """Display physical axes in record captions, preserving saved identifiers."""
    import re
    if not isinstance(value, str):
        return value
    value = re.sub(r'\bC1\s*\+\s*C2\s*\+\s*C3\b', 'Joint', value)
    return re.sub(r'\bC([1-3])\b',
                  lambda match: short_channel_label(AXES[int(match.group(1))-1], mapping), value)


def install_view_labels(app, mapping):
    """Display physical names while preserving the original selection keys."""
    import tkinter as tk
    shown = tk.StringVar(master=app)
    app._view_label_state = {'shown': shown, 'active': False, 'labels': {}}
    def from_model(*_):
        state = app._view_label_state
        if state['active']:
            return
        state['active'] = True
        try:
            shown.set(state['labels'].get(app.axis_var.get(), app.axis_var.get()))
        finally:
            state['active'] = False
    def to_model(*_):
        state = app._view_label_state
        if state['active']:
            return
        reverse = {value: key for key, value in state['labels'].items()}
        if shown.get() in reverse:
            app.axis_var.set(reverse[shown.get()])
    app.axis_var.trace_add('write', from_model)
    shown.trace_add('write', to_model)
    app.axis_combo.configure(textvariable=shown, width=16)
    refresh_view_labels(app, mapping)


def refresh_view_labels(app, mapping):
    if not hasattr(app, '_view_label_state'):
        return
    state = app._view_label_state
    state['labels'] = {'XYZ': 'X + Y + Z', **{axis: short_channel_label(axis, mapping) for axis in AXES}}
    app.axis_combo['values'] = list(state['labels'].values())
    state['active'] = True
    try:
        state['shown'].set(state['labels'].get(app.axis_var.get(), app.axis_var.get()))
    finally:
        state['active'] = False


def mapping_summary(mapping, status):
    return " | ".join(channel_label(axis, mapping) for axis in AXES) + f" | Orientation: {display_name(status)}"


def metadata_rows(cfg):
    """Trace each processed channel back to its raw TXT column, including existing swaps."""
    mapping = validate_mapping(mapping_from_config(cfg), cfg.axis_direction_status)
    swaps = set(cfg.sensores_swap()) if cfg.corregir_orientacion_real else set()
    rows = []
    for sensor in range(1, int(cfg.num_sensors) + 1):
        raw_positions = (1, 3, 2) if sensor in swaps else (1, 2, 3)
        for axis, raw_position in zip(AXES, raw_positions):
            rows.append({
                "Sensor": f"S{sensor}", "Canal_aplicativo": axis,
                "Columna_numerica_TXT": raw_position,
                "Direccion_asignada": mapping[axis],
                "Estado_declarado": cfg.axis_direction_status,
                "Referencia_ejes_globales": "X longitudinal; Y transversal; Z vertical",
                "Base_asignacion": "Canales después de la corrección Y/Z configurada en OMA",
                "Intercambio_YZ_activo": sensor in swaps,
                "Signo": "Conservado; sentido positivo no verificado por esta configuración",
                "Operacion": "Interpretación y visualización; sin modificar señales, identificación ni MAC",
                "Nota_usuario": cfg.axis_direction_note,
            })
    return rows


def global_displacements(phi, mapping):
    """Permute ONLY a display copy into geometry XYZ: longitudinal/transverse/vertical."""
    import numpy as np
    validate_mapping(mapping)
    if set(mapping.values()) != set(GLOBAL_OFFSETS):
        raise ValueError("Assign all three physical directions to display the 3D mode shape. Channel results remain available.")
    vector = np.asarray(phi).reshape(-1)
    if len(vector) == 0 or len(vector) % 3:
        raise ValueError("The mode shape must contain three components per sensor.")
    if not np.all(np.isfinite(vector)):
        raise ValueError("A full physical 3D mode requires all three estimated components. Use the per-component shape tables for this analysis.")
    channels = vector.reshape(-1, 3)
    displayed = np.empty_like(channels)
    for offset, axis in enumerate(AXES):
        displayed[:, GLOBAL_OFFSETS[mapping[axis]]] = channels[:, offset]
    return displayed
