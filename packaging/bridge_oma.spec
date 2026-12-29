# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

root = Path(SPECPATH).parent
source = root / "src"

datas = [
    (str(source / "assets" / "bridge.ico"), "assets"),
    (str(source / "templates" / "sensor_geometry_template.csv"), "templates"),
    (str(source / "templates" / "sensor_sensitivity_template.csv"), "templates"),
    (str(source / "templates" / "ml_config_template.json"), "templates"),
    (str(root / "README.md"), "."),
    (str(source / "assets" / "licenses"), "licenses"),
]
datas += collect_data_files("tensorflow", include_py_files=False)
datas += collect_data_files("keras", include_py_files=False)

a = Analysis(
    [str(source / "main.py")],
    pathex=[str(source)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "sklearn.cluster",
        "sklearn.preprocessing",
        "scipy.linalg",
        "scipy.signal",
        "openpyxl",
        "PIL",
        "joblib",
        "pywt",
        "tensorflow",
        "keras",
        "report_labels",
    ],
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["Agg", "TkAgg", "svg", "pdf"]}},
    runtime_hooks=[],
    excludes=["torch", "torchvision", "torchaudio", "cv2", "jax", "jaxlib", "IPython", "notebook", "jupyter", "pytest"],
    noarchive=False,
)
a.datas = [
    item for item in a.datas
    if not item[0].replace("\\", "/").startswith("tensorflow/include/")
]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BridgeVibrationAnalysis",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(source / "assets" / "bridge.ico"),
    manifest=str(source / "assets" / "bridge.manifest"),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="BridgeVibrationAnalysis",
)
