# Check the English course for readable links, valid code cells and consistent language before release.
"""Static checks for the English teaching edition; no training or downloads.

Language rule (one-way, see AGENTS.md): the English edition must be pure English everywhere
a learner reads or types - code cells, Markdown prose, and the saved outputs shipped as
evidence. This scanner reads whole .ipynb files, so cell outputs are covered too. Chinese
masters may mix English freely; `scripts/check_parity.py` only counts those fragments.
"""
from pathlib import Path
import ast
import json
import os
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CJK = re.compile(r'[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]')
TEXT_FILES = {'.py', '.md', '.ipynb', '.json', '.jsonl', '.toml', '.txt',
              '.csv', '.tsv', '.xml', '.yaml', '.yml', '.ps1', '.html', '.log', '.names'}


def main():
    problems, checked, notebooks = [], 0, 0
    paths = []
    for directory, folders, files in os.walk(ROOT):
        folders[:] = [name for name in folders if not name.startswith('.venv')
                      and name != '__pycache__']
        paths.extend(Path(directory) / name for name in files)
    for path in paths:
        relative = path.relative_to(ROOT)
        if any(part.startswith('.venv') or part == '__pycache__'
               for part in relative.parts):
            continue
        if not path.is_file() or path.suffix not in TEXT_FILES:
            continue
        if not relative.as_posix().isascii():
            problems.append(f'Non-ASCII filename: {relative}')
        text = path.read_text(encoding='utf-8')
        if path.suffix in {'.json', '.jsonl', '.ipynb'} and '\\u' in text:
            text_for_scan = re.sub(r'\\u([0-9a-fA-F]{4})', lambda m: chr(int(m[1], 16)), text)
        else:
            text_for_scan = text
        if CJK.search(text_for_scan):
            problems.append(f'CJK text in course source: {relative}')
        if '.ipynb_checkpoints' in relative.parts:
            continue
        checked += 1
        markdown = []
        if path.suffix == '.ipynb':
            notebooks += 1
            nb = json.loads(text)
            try:
                import nbformat
                nbformat.validate(nb)
            except ImportError:
                pass
            for index, cell in enumerate(nb['cells']):
                source = ''.join(cell['source'])
                if cell['cell_type'] == 'code':
                    try:
                        ast.parse(source)
                    except SyntaxError as exc:
                        problems.append(f'{relative}, cell {index}: {exc}')
                    if any(out.get('output_type') == 'error' for out in cell.get('outputs', [])):
                        problems.append(f'Saved execution error: {relative}, cell {index}')
                else:
                    markdown.append(source)
        elif path.suffix=='.py':
            ast.parse(text)
        elif path.suffix=='.md':
            markdown.append(text)
        for source in markdown:
            source = re.sub(r'```[\s\S]*?```','',source)
            for link in re.findall(r'\]\(([^)]+)\)',source):
                if re.match(r'\w+://|#',link):
                    continue
                if not (path.parent/link.split('#')[0]).exists():
                    problems.append(f'Broken local link: {relative}: {link}')
    report = {'source_files_checked':checked,'notebooks':notebooks,'problems':problems,
              'scope':'English sources, notebooks, prepared datasets, annotations and generated text outputs. Images and binary artifacts excluded.'}
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports/static-checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
    if problems:
        raise SystemExit(1)


if __name__=='__main__':
    main()
