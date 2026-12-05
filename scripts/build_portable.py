"""Build Windows x64 folder using official embedded Python and installed pinned packages."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]


def requirements(path):
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if line.startswith('-r '):
            yield from requirements(path.parent/line[3:])
        elif line:
            yield Requirement(line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python-zip', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--conf', type=float, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--zip', action='store_true')
    args = p.parse_args()
    if not 0 < args.conf < 1 or sys.version_info[:2] != (3, 12):
        p.error('Build using Python 3.12 and confidence between 0 and 1')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    for name in filter(None, files):
        source = ROOT/name
        if source.is_file():
            target = output/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    runtime = output/'runtime'
    with zipfile.ZipFile(args.python_zip) as archive:
        archive.extractall(runtime)
    (runtime/'python312._pth').write_text('python312.zip\n.\nLib/site-packages\nimport site\n', encoding='utf-8')
    # App-local Microsoft C++ runtime for the native PyTorch extensions.
    system = Path(os.environ['SystemRoot'])/'System32'
    for name in ('msvcp140.dll', 'msvcp140_1.dll', 'msvcp140_2.dll', 'msvcp140_atomic_wait.dll',
                 'msvcp140_codecvt_ids.dll', 'concrt140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        source = system/name
        if source.is_file():
            shutil.copy2(source, runtime/name)
    site = runtime/'Lib/site-packages'
    versions, queue = {}, list(requirements(ROOT/'requirements-ml.txt'))
    while queue:
        req = queue.pop()
        if req.marker and not req.marker.evaluate({'extra': ''}):
            continue
        key = canonicalize_name(req.name)
        if key in versions:
            if req.specifier and not req.specifier.contains(versions[key]):
                raise ValueError(f'Installed package does not match {req}')
            continue
        dist = metadata.distribution(req.name)
        if req.specifier and not req.specifier.contains(dist.version):
            raise ValueError(f'Installed package does not match {req}')
        versions[key] = dist.version
        base = Path(dist.locate_file('')).resolve()
        for item in dist.files or []:
            source = Path(dist.locate_file(item)).resolve()
            if not source.is_file() or not source.is_relative_to(base) or '__pycache__' in source.parts:
                continue
            relative = source.relative_to(base)
            if relative.parts[:2] == ('torch', 'include') or source.suffix.lower() in {'.lib', '.pdb'}:
                continue  # Native build-time files are not needed for CPU inference.
            target = site/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        queue.extend(Requirement(value) for value in dist.requires or [])
    (output/'weights').mkdir(exist_ok=True)
    shutil.copy2(args.weights, output/'weights/best.pt')
    (output/'app/inference_defaults.json').write_text(json.dumps({'conf': args.conf})+'\n', encoding='utf-8')
    manifest = {'weights_sha256': hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                'conf': args.conf, 'packages': versions,
                'python_source': 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip',
                'python_archive_sha256': hashlib.sha256(args.python_zip.read_bytes()).hexdigest(),
                'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    (output/'portable.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    (output/'START_HERE.txt').write_text('FruitLens — Windows x64\n\n1. Распакуйте всю папку.\n2. Запустите START_WINDOWS.cmd.\n3. Приложение откроется в браузере.\n\nPython, библиотеки и модель уже включены. Интернет и видеокарта Intel не нужны.\nДля переноса истории закройте приложение и перенесите всю папку вместе с data.\nНе запускайте приложение внутри ZIP.\n', encoding='utf-8-sig')
    if args.zip:
        shutil.make_archive(str(output), 'zip', output.parent, output.name)
    print(f'Portable folder: {output}; distributions: {len(versions)}')


if __name__ == '__main__':
    main()
