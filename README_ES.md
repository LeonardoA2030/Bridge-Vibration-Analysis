# Bridge Vibration Analysis

Aplicativo de escritorio en Python para Análisis Modal Operacional (OMA) y monitoreo estructural basado en vibraciones en puentes instrumentados con redes de acelerómetros triaxiales (1 a *N* sensores).

## Capacidades principales

- Detección automática de carpetas por sensor (`SENSOR i - DATOS EN BRUTO`, `SENSOR i`, `S{i}`, `LARA i`, `NODO i`) y sincronización temporal sobre el intervalo común.
- Calibración de sensibilidad y asignación editable de direcciones físicas (longitudinal, transversal y vertical).
- Preprocesamiento configurable: eliminación de tendencia (Detrend), Wavelet, Savitzky-Golay, Kalman 1D, MCKF y Butterworth pasa banda de fase cero.
- Identificación modal operacional: densidad espectral de Welch, FDD-SVD, SSI-COV y SSI-DATA (output-only), con ejecución individual por componente (`C1`, `C2`, `C3`) y conjunta (`C1 + C2 + C3`).
- Diagramas de estabilización, agrupamiento por densidad (DBSCAN y HDBSCAN), matrices MAC, formas modales 3D y consolidación multirregistro.
- Módulos opcionales de aprendizaje profundo: autoencoder de reconstrucción para detección de desviaciones operacionales y red LSTM para pronóstico de la primera frecuencia modal.
- Exportación de libros de resultados en Excel y figuras en alta resolución (PNG 4K/8K, PDF y SVG).

## Instalación y ejecución (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-ml.txt
python src\main.py
```

También puede ejecutarse directamente mediante `run_windows.bat`.

## Prueba rápida con datos de ejemplo

La carpeta `example_data/` incluye dos extractos reales contiguos de 120 segundos del Puente Junín (5 sensores triaxiales LARA, ~20 MB en total) junto con sus coordenadas (`junin_bridge_geometry.csv`). Para ejecutar una verificación completa por consola (sincronización, filtrado, decimación 4×, FDD-SVD, SSI-COV y SSI-DATA):

```bat
python example_data\run_example.py
```

Los libros Excel y gráficos se guardan en `example_output/`. También puede cargarse `example_data\junin_bridge_sample` directamente desde la interfaz gráfica.

## Pruebas automatizadas

```bat
python -m unittest discover -s tests -v
```
