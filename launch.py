"""Launch the portable CPU application with its bundled weights and settings."""
from pathlib import Path
import hashlib
import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    os.chdir(ROOT)
    weights = ROOT/'weights/best.pt'
    manifest = json.loads((ROOT/'portable.json').read_text(encoding='utf-8'))
    if hashlib.sha256(weights.read_bytes()).hexdigest() != manifest['weights_sha256']:
        raise ValueError('Model file differs from the packaged checkpoint; extract the archive again')
    defaults = json.loads((ROOT/'app/inference_defaults.json').read_text(encoding='utf-8'))
    if defaults['conf'] != manifest['conf']:
        raise ValueError('Model threshold differs from the packaged settings')
    os.environ.update(FRUIT_WEIGHTS=str(weights), FRUIT_DATA_DIR=str(ROOT/'data'),
                      FRUIT_DEVICE='cpu', YOLO_CONFIG_DIR=str(ROOT/'data/.ultralytics'))
    os.environ.pop('FRUIT_CONF', None)
    if '--check' in sys.argv:
        from PIL import Image
        from ml.common import make_detector, runtime_versions
        from app.main import app
        detector = make_detector(weights)
        detector.detect(Image.new('RGB', (80, 60), 'white'))
        assert app.title == 'FruitLens'
        print(json.dumps({'portable_check': 'PASS', 'python': sys.version.split()[0],
                          'device': 'cpu', 'classes': detector.model_names,
                          'conf': detector.settings.conf_threshold, 'versions': runtime_versions()}, ensure_ascii=False))
        return
    import uvicorn
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(('127.0.0.1', 8000))
    except OSError:
        listener.bind(('127.0.0.1', 0))
    url = f'http://127.0.0.1:{listener.getsockname()[1]}'

    def open_when_ready():
        for _ in range(120):
            try:
                with urllib.request.urlopen(url+'/health', timeout=1) as response:
                    if response.status == 200:
                        webbrowser.open(url)
                        return
            except OSError:
                time.sleep(.5)

    if '--no-browser' not in sys.argv:
        threading.Thread(target=open_when_ready, daemon=True).start()
    print(f'FruitLens: {url}\nClose this window to stop. History is stored in the data folder.', flush=True)
    try:
        uvicorn.Server(uvicorn.Config('app.main:app', log_level='warning')).run(sockets=[listener])
    finally:
        listener.close()


if __name__ == '__main__':
    main()
