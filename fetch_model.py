"""Vercel runs this before each deploy: it downloads the trained model and its test results from Kaggle."""
import hashlib
import io
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BASE = 'https://www.kaggle.com/api/v1/datasets/download/mdnafisiqbalneloy/garbage-classification-efficientnet-b6-model/'
FILES = {
    'garbage.onnx': Path('model/garbage.onnx'),
    'website-files/results.json': Path('site/results.json'),
}

for name, target in FILES.items():
    url = BASE + urllib.parse.quote(name, safe='') + '?datasetVersionNumber=1'
    request = urllib.request.Request(url, headers={'User-Agent': 'garbage-classification-build'})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    if data[:4] == b'PK\x03\x04':  # Kaggle sends some files zipped.
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            data = z.read(z.namelist()[0])
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(data)
    print(target, len(data), hashlib.sha256(data).hexdigest())
