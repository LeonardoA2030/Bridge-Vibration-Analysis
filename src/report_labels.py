"""English display labels and column headers for exported summary tables."""
from __future__ import annotations

VALUES = {
    'VALIDACIÓN (1 PASO)': 'ONE-STEP VALIDATION',
    'PRONÓSTICO RECURSIVO': 'RECURSIVE FORECAST',
    'SIN DOMINANCIA AE': 'NO AE DOMINANCE',
    'EVIDENCIA INSUFICIENTE': 'INSUFFICIENT SSI EVIDENCE',
    'COINCIDENCIA LOCAL': 'LOCAL AGREEMENT',
    'SOLO AUTOENCODER': 'AUTOENCODER ONLY',
    'SOLO SSI-COV': 'SSI-COV ONLY',
    'SIN COINCIDENCIA ANÓMALA': 'NO ANOMALY AGREEMENT',
    'POSIBLE DAÑO / ANOMALÍA: revisar zona del sensor': 'Potential anomaly: review the sensor measurements',
    'No localizable con los datos SSI-COV disponibles': 'Local SSI evidence is unavailable',
    'Cambio global de frecuencia; falta forma modal local': 'Global frequency change; local modal shape is unavailable',
    'Faltan base suficiente, modo emparejado o formas modales XYZ': 'Insufficient reference data, unmatched mode or missing XYZ modal shapes',
    'AE anómalo y cambio local de forma modal SSI-COV': 'AE anomaly and local SSI-COV modal-shape change',
    'Anomalía AE; SSI-COV no corrobora cambio local': 'AE anomaly; SSI-COV does not corroborate a local change',
    'Cambio modal global': 'Global modal change',
    'Sin cambio local sobre el límite': 'No local change above the threshold',
    'Cambio modal local; revisar zona del sensor': 'Local modal change; review the sensor measurements',
    'Sin ventana AE anómala dominada por este sensor/eje': 'No anomalous AE window dominated by this sensor/axis',
    'Sin indicio conjunto con los límites actuales': 'No combined indicator with the current thresholds',
    'Evidencia disponible por debajo de los límites locales': 'Available evidence is below the local thresholds',
    'No conservados: vuelva a escanear la base de datos': 'Source metadata unavailable: scan the measurement folder again',
    'Base solicitada': 'Requested reference records',
    'Base disponible': 'Available reference records',
    'Interpretación': 'Interpretation',
    'Normalización': 'Normalization',
    'Límite frecuencia': 'Frequency threshold',
    'Emparejamiento': 'Mode matching',
    'Limitaciones': 'Limitations',
    'Incidencias': 'Issues',
    'Ninguna': 'None',
    'Indicadores para inspección; no diagnóstico. Cambios ambientales/operacionales pueden alterar frecuencias y formas.': 'Indicators for review. Environmental and operational changes can affect frequencies and mode shapes.',
    'Formas de norma unitaria, signo alineado; cambio local = diferencia absoluta de componentes XYZ': 'Unit-norm, sign-aligned shapes; local change is the absolute XYZ component difference',
    'Máximo entre límite configurado y 3 MAD escalada de la base': 'Maximum of the configured threshold and three scaled reference MADs',
    'Asignación única por frecuencia relativa y MAC; base excluye el propio registro': 'Unique assignment using relative frequency and MAC; the evaluated record is excluded from the reference',
    'Sin corrección ambiental, sin localización física más allá de la zona del sensor; AE sensor y eje son dominancias marginales': 'No environmental correction. Sensor/axis contributions describe reconstruction error, not physical localization.',
    'Último registro usado': 'Last record used',
    'Entrenamiento hasta': 'Training cutoff',
    'Validación reservada': 'Reserved validation records',
    'Longitud de secuencia': 'Sequence length',
    'Puntos futuros': 'Future points',
    'Predicción hasta': 'Forecast end record',
    'Validación': 'Validation',
    'Pronóstico': 'Forecast',
    'Fuente': 'Source',
    'Modelo anterior: reentrenar': 'Legacy model: retraining required',
    'Un paso con datos observados anteriores': 'One step using previous observations',
    'Recursivo; cada paso usa la predicción anterior': 'Recursive; each step uses the previous prediction',
    'Predicho - real; vacío cuando no existe f1 real': 'Predicted minus observed; blank when observed f1 is unavailable',
    '05_Modos de los Excel SSI-COV; primera frecuencia positiva identificada': 'SSI-COV modal-result workbooks; first identified positive frequency',
}

HEADERS = {
    'Registro': 'Record', 'Etapa': 'Stage', 'Eje': 'Axis', 'Parametro': 'Parameter', 'Valor': 'Value',
    'Estado_global_IA': 'Record level', 'Estado_global_IA_max': 'Point maximum level',
    'Indice_P95': 'P95 anomaly index', 'Indice_max': 'Maximum anomaly index', 'MSE_max': 'Maximum MSE',
    'Ventanas': 'Windows', 'Alert_peaks': 'Alert peaks', 'Critical_peaks': 'Critical peaks',
    'Dominant_Sensor_at_Max': 'Sensor at maximum', 'Dominant_Axis_at_Max': 'Axis at maximum',
    'Archivos_base_datos': 'Source files', 'Inicio_base_datos': 'Source start', 'Fin_base_datos': 'Source end',
    'Peak': 'Peak', 'Time_s': 'Time (s)', 'Anomaly_Index': 'Anomaly index', 'Level': 'Level',
    'Dominant_Sensor': 'Dominant sensor', 'Dominant_Axis': 'Dominant axis',
    'Dominant_Sensor_Contribution_%': 'Sensor contribution (%)', 'Dominant_Axis_Contribution_%': 'Axis contribution (%)',
    'Prominence': 'Prominence', 'Start_s': 'Start (s)', 'End_s': 'End (s)',
    'AE_nivel_evento': 'AE point level', 'AE_indice_max_local': 'AE local index', 'SSI_Modo': 'SSI mode',
    'SSI_Delta_f_%': 'SSI frequency change (%)', 'SSI_MAC_base': 'SSI reference MAC',
    'SSI_Cambio_local': 'SSI local change', 'SSI_Limite_local': 'SSI local threshold',
    'Registros_base': 'Reference records', 'Coincidencia': 'Agreement', 'Evidencia': 'Evidence',
    'Anomaly_indicator': 'Potential anomaly / indicator', 'Posible_daño_indicador': 'Potential anomaly / indicator',
    'AE_flag': 'AE indicator', 'SSI_local_flag': 'SSI local indicator', 'SSI_global_flag': 'SSI global change',
    'Real_f1_Hz': 'Observed f1 (Hz)', 'Predicho_f1_Hz': 'Predicted f1 (Hz)',
    'Error_Hz': 'Error (Hz)', 'Error_absoluto_Hz': 'Absolute error (Hz)', 'APE_%': 'APE (%)',
    'Pares_comparados': 'Compared pairs', 'MAE_Hz': 'MAE (Hz)', 'RMSE_Hz': 'RMSE (Hz)', 'MAPE_%': 'MAPE (%)',
    'Concepto': 'Concept', 'Interpretación': 'Interpretation',
}


def display_value(value):
    return VALUES.get(value, value) if isinstance(value, str) else value


def report_frame(frame):
    """Return a copy of ``frame`` with English display values and column headers."""
    return frame.map(display_value).rename(columns=HEADERS)
