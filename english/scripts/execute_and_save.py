# Run each notebook from a clean kernel and record the resulting outputs and verification details.
"""Execute course notebooks through a real Jupyter kernel and save visible outputs."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

from execution_inputs import GENERATED, can_resume, diagnostic_paths, execution_signature

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', required=True,
                        choices=['vision','pytorch','detection','ml','regression'])
    parser.add_argument('--resume', action='store_true',
                        help='Skip a completed notebook only if its inputs and run receipt still match.')
    parser.add_argument('--language', choices=['en', 'zh-CN'], default='en')
    parser.add_argument('--notebook', action='append',
                        help='Only execute notebooks whose filename matches this stem. Repeatable.')
    parser.add_argument('--cwd', choices=['root', 'notebook', 'module'], default='root',
                        help='Kernel working directory. Defaults to the selected language course root.')
    args = parser.parse_args()
    base = ROOT if args.language == 'en' else ROOT.parent
    groups = {
        'vision': sorted((base/'01-cv-image-classification/notebooks').rglob('*.ipynb')),
        'pytorch': sorted((base/'03-nlp-sentiment-analysis/notebooks').glob('*.ipynb')),
        'detection': sorted((base/'02-cv-object-detection/notebooks').glob('*.ipynb')),
        'ml': sorted((base/'00-ml-classification/notebooks').glob('*.ipynb')),
        'regression': sorted((base/'00-ml-regression/notebooks').glob('*.ipynb')),
    }
    groups = {key: [p for p in paths if '.ipynb_checkpoints' not in p.parts]
              for key, paths in groups.items()}
    smoke = os.environ.setdefault('COURSE_SMOKE', '0') == '1'
    suffix = '' if args.language == 'en' else '-zh-CN'
    report_file = ((base/'outputs/notebook-smoke') if smoke else ROOT/'reports')/f'{args.group}{suffix}-executed.json'
    report_file.parent.mkdir(parents=True, exist_ok=True)
    # Reports accumulate: a targeted --notebook run must not drop the rows of other notebooks.
    results = []
    report_extra = {}
    if report_file.exists():
        try:
            previous = json.loads(report_file.read_text(encoding='utf-8'))
            results = previous.get('results', [])
            report_extra = {key: value for key, value in previous.items()
                            if key not in {'group', 'language', 'python', 'executable', 'results'}}
        except (json.JSONDecodeError, OSError):
            results = []
    epochs_override = os.environ.get('COURSE_EPOCHS')
    default_mode = ('Small-sample smoke check; separate artifacts' if smoke else
                    f'{epochs_override}-epoch pipeline check via COURSE_EPOCHS'
                    if epochs_override else 'Default classroom training parameters')
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    # Matplotlib inline produces display_data PNGs in the saved notebook.
    os.environ.pop('MPLBACKEND', None)
    if args.notebook:
        wanted = set(args.notebook)
        groups[args.group] = [path for path in groups[args.group]
                              if path.stem in wanted
                              or any(match in Path(os.path.relpath(path, ROOT)).as_posix() for match in wanted)]
        if not groups[args.group]:
            parser.error(f'No notebook matched {args.notebook} in group {args.group}.')
    executed = set()
    for path in groups[args.group]:
        relative = Path(os.path.relpath(path, ROOT)).as_posix()
        reported_epochs = epochs_override
        detection_label = {}
        run_mode = default_mode
        if args.group == 'detection' and path.stem == '01-yolo11-rock-paper-scissors':
            run_mode = 'Display the saved Ultralytics YOLO11n training and evaluation evidence'
            detection_label = {'kind': 'ultralytics_yolo11_display'}
        if args.group == 'detection' and path.stem == '02-yolo26-vehicle-counting':
            if os.environ.get('VEHICLE_CHECKPOINT'):
                run_mode = 'Reused trained vehicle checkpoint; fresh test and video acceptance'
                detection_label = {'kind': 'vehicle_replay'}
            elif os.environ['COURSE_SMOKE'] == '1':
                run_mode = 'COCO8 diagnostic only; no vehicle test or traffic counts'
                detection_label = {'kind': 'vehicle_smoke'}
        module = base/path.relative_to(base).parts[0]
        cwd = path.parent if args.cwd == 'notebook' else module if args.cwd == 'module' else base
        destination, _ = diagnostic_paths(path, base, args.group, args.language) if smoke else (path, report_file)
        destination.parent.mkdir(parents=True, exist_ok=True)
        nb = nbformat.read(path, as_version=4)
        check_dirs = {module/'data'}
        if args.group == 'detection':
            check_dirs.add(ROOT/'02-cv-object-detection/data')
        helpers = [ROOT.parent/'uv.lock', Path(__file__), ROOT/'scripts/execution_inputs.py']
        for folder in (ROOT/'common', ROOT.parent/'common', ROOT/'scripts', module/'scripts'):
            helpers.extend(folder.glob('*.py'))
        signature = execution_signature(nb, config={'language':args.language,'group':args.group,
                         'cwd':str(cwd),'python':sys.version,'mode':run_mode},
                         helper_files=helpers,data_dirs=check_dirs,env=os.environ,cwd=cwd)
        prior = nb if destination == path else (
            nbformat.read(destination, as_version=4) if destination.is_file() else {})
        if args.resume and can_resume(prior, results, relative, run_mode, signature):
            print(f'Reusing matching run: {relative}', flush=True)
            continue
        print(f'Executing and saving: {relative} -> {destination}', flush=True)
        executed.add(relative)
        omit = GENERATED if smoke else {'course-runtime-info'}
        nb.cells = [cell for cell in nb.cells
                    if not omit.intersection(cell.get('metadata', {}).get('tags', []))]
        if args.group in ('ml', 'regression'):
            package, expected = 'scikit-learn', '1.7.2'
        else:
            package, expected = 'torch', '2.14.1'
        if args.language == 'zh-CN':
            sys.path.insert(0, str(ROOT.parent / "common"))
            from runtime_zh import SMOKE_RUN_LABEL, detection_run_label, runtime_cell
            label_zh = (detection_run_label(**detection_label) if detection_label
                        else SMOKE_RUN_LABEL if smoke else None)
            runtime_source = runtime_cell(package, expected, reported_epochs, label=label_zh)
        else:
            runtime_source = (
                'import sys\nfrom importlib.metadata import version\n'
                'from IPython import get_ipython\n'
                'get_ipython().run_line_magic("matplotlib", "inline")\n'
                'assert sys.version_info[:2] == (3, 12), "Select the Python 3.12 project kernel."\n'
                f'assert version({package!r}).split("+")[0] == {expected!r}, "Select the locked project environment."\n'
                'print("Python:", sys.version.split()[0])\n'
                f'print({package!r} + ":", version({package!r}))\n'
                f'print("Run mode:", {run_mode!r})')
        runtime = nbformat.v4.new_code_cell(
            runtime_source, metadata={'tags':['course-runtime-info']})
        nb.cells.insert(1, runtime)
        for cell in nb.cells:
            if cell.cell_type=='code':
                cell.outputs = []
                cell.execution_count = None
        nb.metadata['execution_environment'] = {
            'python':sys.version.split()[0], 'executable':sys.executable,
            'mode': run_mode,
            'language': args.language,
            'manager':'uv', 'completed':False, 'input_signature':signature}
        start = time.time()
        error = None
        try:
            def cell_saved(cell, cell_index, **kwargs):
                nbformat.write(nb, destination)
                print(f'  Saved cell {cell_index}: {path.name}', flush=True)

            client = NotebookClient(nb, timeout=5400, kernel_name='python3',
                                    resources={'metadata': {'path': str(cwd)}},
                                    allow_errors=False, record_timing=True,
                                    on_cell_executed=cell_saved)
            client.execute()
            status = 'passed'
            nb.metadata.execution_environment.completed = True
        except Exception as exc:
            status = 'failed'
            error = f'{type(exc).__name__}: {str(exc)[-3000:]}'
        finally:
            nbformat.write(nb, destination)
        row = {'notebook':relative,'status':status,'run_mode':run_mode,'seconds':round(time.time()-start,2),
               'input_signature':signature,'saved_notebook':Path(os.path.relpath(destination, ROOT)).as_posix(),
               'code_cells':sum(c.cell_type=='code' for c in nb.cells),
               'output_items':sum(len(c.get('outputs',[])) for c in nb.cells),
               'png_outputs':sum('image/png' in out.get('data',{}) for c in nb.cells for out in c.get('outputs',[]))}
        if error:
            row['error'] = error
        results = sorted([item for item in results if item['notebook']!=relative] + [row],
                         key=lambda item: item['notebook'])
        report = {'group':args.group,'language':args.language,'python':sys.version.split()[0],
                  'executable':sys.executable}
        report.update({key: value for key, value in report_extra.items() if key not in report})
        report['results'] = results
        report_file.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(row),flush=True)
    if any(row['status']!='passed' for row in results if row['notebook'] in executed):
        raise SystemExit(1)


if __name__=='__main__':
    main()
