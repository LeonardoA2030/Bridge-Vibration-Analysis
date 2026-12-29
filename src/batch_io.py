"""Atomic JSON checkpointing, error logging, and batch plan resumption."""
from pathlib import Path
from datetime import datetime
import json
import traceback
import os
import tempfile
import zipfile
import time
from tkinter import filedialog, messagebox
import component_selection as components
import results_panel


def retry_file_operation(operation, *args):
    """Retry file operations briefly on transient Windows file-locking errors."""
    delays = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
    for attempt in range(len(delays) + 1):
        try:
            return operation(*args)
        except OSError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def write_json_atomic(filename, value, backup=False):
    """Write a JSON file atomically via a temporary file and rename."""
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        try:
            old = json.loads(retry_file_operation(lambda: path.read_text(encoding='utf-8')))
        except (ValueError, UnicodeError):
            old = None
        if isinstance(old, dict):
            write_json_atomic(str(path) + '.bak', old)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        retry_file_operation(os.replace, temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            assert temporary.resolve().parent == path.resolve().parent
            retry_file_operation(temporary.unlink)


def read_history(filename):
    path = Path(filename)
    problems = []
    for candidate in (path, Path(str(path) + '.bak')):
        if not candidate.exists():
            continue
        try:
            records = json.loads(retry_file_operation(lambda: candidate.read_text(encoding='utf-8')))
            if not isinstance(records, dict) or any(not str(key).isdigit() or not isinstance(value, dict)
                                                     for key, value in records.items()):
                raise ValueError('Invalid completion-history structure')
            note = f'Completion history recovered from {candidate.name}.' if candidate != path else None
            return records, note
        except Exception as error:
            problems.append(f'{candidate.name}: {error}')
    note = ('Completion history could not be loaded. Saved workbooks remain available; '
            'unconfirmed records will be retried. ' + '; '.join(problems)) if problems else None
    return {}, note


def result_workbook_is_valid(filename):
    def validate():
        with zipfile.ZipFile(filename) as workbook:
            return {'[Content_Types].xml', 'xl/workbook.xml'} <= set(workbook.namelist()) and workbook.testzip() is None
    try:
        return retry_file_operation(validate)
    except Exception:
        return False


def safe_save_state(app, root, indices, current, state):
    """Save batch checkpoint state while logging I/O errors without aborting the queue."""
    try:
        save_state(root, indices, current, state)
        return True
    except Exception as error:
        app._append_processing_log(f'[WARNING] Checkpoint could not be saved: {error}')
        if hasattr(app, '_component_plan_errors'):
            app._component_plan_errors.append(('checkpoint', str(error)))
        try:
            save_error(root, 'checkpoint', error)
        except Exception:
            traceback.print_exc()
        return False


def save_error(directory, record, error):
    event = {'time': datetime.now().isoformat(timespec='seconds'), 'record': record,
             'type': type(error).__name__, 'message': str(error),
             'traceback': traceback.format_exc()}
    path = Path(directory) / 'PROCESSING_ERRORS.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + '\n')
    print(event['traceback'], flush=True)
    return path


def save_state(root, indices, current, state):
    path = Path(root) / 'COMPONENT_PLAN_STATE.json'
    content = {'updated': datetime.now().isoformat(timespec='seconds'),
               'records': list(indices), 'current_component': current, 'state': state,
               'components': {}}
    for selected in components.PLAN:
        manifest = Path(root) / components.folder(selected) / 'historial_procesamiento_v279.json'
        completed, note = read_history(manifest)
        content['components'][components.label(selected)] = {
            'completed_records': sorted(int(record) for record in completed),
            'pending_records': [record for record in indices if str(record) not in completed],
            'history_note': note}
    write_json_atomic(path, content)


def continue_plan(app):
    if app.processing_active or getattr(app, 'results_window_active', False) or app.scanning_active:
        messagebox.showinfo('Continue saved plan', 'Wait for the active job to finish.')
        return
    directory = filedialog.askdirectory(title='Select the component-analysis folder to continue')
    if not directory:
        return
    try:
        root = results_panel.resolve_root(directory)
        configs = [path for selected in components.PLAN
                   for path in (root / components.folder(selected)).glob('PROJECT_CONFIG_*.json')]
        if not configs:
            raise ValueError('The saved analysis folder has no project configuration.')
        if not app.load_project(str(configs[0]), notify=False, scan=False):
            return
        app._v('component_output_root', '').set(str(root))
        app.scan_data()

        def after_scan():
            if app.scanning_active:
                app.after(150, after_scan)
                return
            if not app.groups:
                messagebox.showerror('Continue saved plan', 'The saved project raw-input folder could not be scanned.')
                return
            cfg = app.build_config()
            cfg.usar_ssi_data = True
            cfg.normalizar()
            app._component_plan_cfg = cfg
            app._component_run_indices = list(range(1, len(app.groups) + 1))
            app._component_run_queue = list(components.PLAN)
            app._component_plan_errors = []
            app._component_resume = True
            app.component_output_info.set(str(root))
            app._launch_next_component_run()
        app.after(150, after_scan)
    except Exception as exc:
        messagebox.showerror('Continue saved plan', str(exc))
