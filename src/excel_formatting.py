"""Excel workbook styling and embedded summary charts for exported tables."""
from __future__ import annotations

from math import ceil, isfinite
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.pagebreak import Break
from openpyxl.formatting.rule import CellIsRule


def numeric_format(header, value):
    key = str(header).lower()
    if any(s in key for s in ("registro", "record", "ventanas", "windows", "polos", "peaks", "picos", "cluster", "orden", "order", "paso", "secuencia", "mode", "modo")) and not any(s in key for s in ("hz", "mse", "%", "pct", "mac", "ratio", "index", "indice", "índice")):
        return "#,##0"
    if "%" in key or "pct" in key or "ape" in key or "mape" in key:
        # These application columns already contain values on a 0..100 scale.
        return '0.00" %"'
    if abs(value) > 0 and (abs(value) < 0.0001 or abs(value) >= 100000):
        return "0.000E+00"
    if any(s in key for s in ("hz", "f1", "frecuencia", "frequency", "mse", "mae", "rmse", "error")):
        return "0.0000"
    if any(s in key for s in ("time", "tiempo", "start", "end", "inicio", "fin", "period", "segundos")):
        return "0.00"
    return "0.000"


def format_workbook(path, charts=False):
    """Apply table formatting, number formats, and print settings to an Excel workbook."""
    path = Path(path)
    wb = load_workbook(path)
    separator = Side(style="thin", color="DFE7EE")
    for ws in wb.worksheets:
        if ws.title in ("Gráficos", "Graphs") and ws._charts:
            for chart in ws._charts:
                chart.width, chart.height = 26, 11
            continue
        if ws.max_row < 1 or ws.max_column < 1:
            continue
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 90
        ws.sheet_properties.pageSetUpPr.fitToPage = ws.max_column <= 12
        ws.sheet_properties.tabColor = "173B58" if ws is wb.worksheets[0] else "6C91AD"
        ws.freeze_panes = "B2" if ws.max_column > 2 else "A2"
        ws.auto_filter.ref = ws.dimensions if ws.max_row > 1 else None
        ws.row_dimensions[1].height = 44
        headers = [str(c.value or "") for c in ws[1]]
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="173B58")
            cell.font = Font(name="Arial", size=11, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(right=Side(style="thin", color="FFFFFF"))
        for row in ws.iter_rows(min_row=2):
            wrapped_lines = 1
            for cell in row:
                if cell.value is None:
                    continue
                header = headers[cell.column - 1]
                cell.font = Font(name="Arial", size=11, color="243447")
                cell.border = Border(bottom=separator)
                cell.fill = PatternFill("solid", fgColor="F0F6FA" if cell.row % 2 == 0 else "FFFFFF")
                numeric = isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool)
                cell.alignment = Alignment(horizontal="right" if numeric else "left", vertical="center", wrap_text=not numeric)
                if numeric and isfinite(float(cell.value)):
                    cell.number_format = numeric_format(header, float(cell.value))
                elif isinstance(cell.value, str):
                    if header != 'Fuentes_JSON':
                        wrapped_lines = max(wrapped_lines, min(8, ceil(len(cell.value) / 38)))
            ws.row_dimensions[row[0].row].height = 20 + (wrapped_lines - 1) * 14
        for col, header in enumerate(headers, 1):
            cells = list(ws.iter_cols(min_col=col, max_col=col, min_row=2, max_row=min(ws.max_row, 120)))[0] if ws.max_row > 1 else []
            values = [len(str(c.value)) for c in cells if c.value is not None]
            width = max(13, min(38, max([min(len(header), 32), *values], default=13) + 3))
            if any(s in header.lower() for s in ("archivo", "file", "evidencia", "interpret", "nota", "parametro", "parámetro")):
                width = max(width, 30)
            ws.column_dimensions[ws.cell(1, col).column_letter].width = width
            if header == 'Fuentes_JSON':
                # Preserve machine-readable source paths without exposing JSON
                # in the human-facing report. Filenames remain visible.
                ws.column_dimensions[ws.cell(1, col).column_letter].hidden = True
            if ws.max_row > 1:
                status_range = f"{ws.cell(2, col).coordinate}:{ws.cell(ws.max_row, col).coordinate}"
                existing_ranges = {str(item.sqref) for item in ws.conditional_formatting}
                if any(s in header.lower() for s in ("estado", "state", "level", "nivel", "status")) and status_range not in existing_ranges:
                    for value, fill, text in (("NORMAL", "DFF4E8", "166842"), ("ALERT", "FFF0C9", "7E5100"), ("ALERTA", "FFF0C9", "7E5100"), ("CRITICAL", "FFE1E7", "AB233A"), ("CRÍTICO", "FFE1E7", "AB233A")):
                        ws.conditional_formatting.add(status_range, CellIsRule(operator="equal", formula=['"' + value + '"'], fill=PatternFill("solid", fgColor=fill), font=Font(name="Arial", size=11, bold=True, color=text)))
        ws.print_title_rows = "1:1"
        ws.print_options.horizontalCentered = True
        ws.page_setup.orientation = "landscape" if ws.max_column > 6 else "portrait"
        ws.page_setup.paperSize = ws.PAPERSIZE_A4
        ws.page_setup.fitToWidth = 1 if ws.max_column <= 12 else 0
        ws.page_setup.fitToHeight = 0
        if ws.max_column > 12:
            ws.page_setup.scale = 85
            # Wide raw-data sheets retain readable type across multiple pages.
            if not ws.col_breaks.brk:
                for col in range(12, ws.max_column, 12):
                    ws.col_breaks.append(Break(id=col))
        ws.page_margins.left = ws.page_margins.right = 0.25
        ws.page_margins.top = ws.page_margins.bottom = 0.4
        ws.print_area = ws.dimensions
        for chart in ws._charts:
            chart.width, chart.height = 26, 11
    if charts:
        add_result_charts(wb)
    wb.save(path)
    wb.close()
    return str(path)


def add_result_charts(wb):
    """Native Excel charts, linked to data, on a dedicated visual sheet."""
    if "Gráficos" in wb.sheetnames or "Graphs" in wb.sheetnames:
        return  # Idempotent formatting never duplicates a chart sheet.
    targets = []
    for ws in wb.worksheets:
        h = {str(c.value): c.column for c in ws[1]}
        record = next((c for c in ('Registro', 'Record') if c in h), None)
        predicted = next((c for c in ('Predicho_f1_Hz', 'Predicted f1 (Hz)') if c in h), None)
        p95 = next((c for c in ('Indice_P95', 'P95 anomaly index') if c in h), None)
        if record and predicted:
            targets.append((ws, h, [c for c in ('Real_f1_Hz', 'Observed f1 (Hz)', predicted) if c in h], 'LSTM · observed and predicted', 'Frequency f1 (Hz)', record))
        elif record and p95:
            targets.append((ws, h, [p95], 'Autoencoder · P95 per record', 'Anomaly index', record))
    if not targets:
        return
    display = wb.create_sheet("Graphs")
    display.sheet_view.showGridLines = False
    display.sheet_view.zoomScale = 90
    display.column_dimensions["A"].width = 3
    display["B1"] = "Result graphs"
    display["B1"].font = Font(name="Arial", size=15, color="173B58", bold=True)
    for idx, (source, headers, series, title, unit, record) in enumerate(targets):
        chart = LineChart()
        chart.title, chart.y_axis.title, chart.x_axis.title = title, unit, "Record"
        chart.style, chart.width, chart.height = 13, 26, 11
        for name in series:
            chart.add_data(Reference(source, min_col=headers[name], min_row=1, max_row=source.max_row), titles_from_data=True)
        chart.set_categories(Reference(source, min_col=headers[record], min_row=2, max_row=source.max_row))
        chart.display_blanks = "gap"
        for index, item in enumerate(chart.series):
            item.graphicalProperties.line.solidFill = ('168ABD', 'D18A00', '2C9B61')[index % 3]
            item.graphicalProperties.line.width = 24000
        display.add_chart(chart, f"B{3 + idx * 24}")
    display.page_setup.orientation = "landscape"
    display.page_setup.paperSize = display.PAPERSIZE_A4
    display.sheet_properties.pageSetUpPr.fitToPage = True
    display.page_setup.fitToWidth, display.page_setup.fitToHeight = 1, 0
    display.print_area = f"A1:N{len(targets)*24+2}"


def write_report(path, sheets, charts=True):
    """The application remains portable with its existing pandas/openpyxl stack."""
    import pandas as pd
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
    return format_workbook(path, charts=charts)
