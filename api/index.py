"""POST a photo as the request body, get back how sure the model is about each kind of waste."""
import io
import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

# Alphabetical, the order the model was trained with.
CLASSES = ['battery', 'biological', 'cardboard', 'clothes', 'glass',
           'metal', 'paper', 'plastic', 'shoes', 'trash']
MODEL = Path(__file__).resolve().parent.parent / 'model' / 'garbage.onnx'
MAX_BYTES = 4_000_000
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
Image.MAX_IMAGE_PIXELS = 40_000_000

_session = None


def session():
    global _session
    if _session is None:
        _session = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
    return _session


def classify(data):
    """The same steps as in training: RGB, 224 x 224, ImageNet normalisation."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    x = ((np.asarray(image, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
    scores = session().run(None, {'image': x})[0][0]
    p = np.exp(scores - scores.max())
    return {name: round(float(v), 4) for name, v in zip(CLASSES, p / p.sum())}


class handler(BaseHTTPRequestHandler):
    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        # The page calls this once on load, so the model is ready before the first photo.
        session()
        self.reply(200, {'ready': True})

    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', 0))
        except ValueError:
            size = 0
        if size <= 0:
            return self.reply(400, {'error': 'No photo was sent.'})
        if size > MAX_BYTES:
            return self.reply(413, {'error': 'That photo is over 4 MB. Send a smaller one.'})
        try:
            result = classify(self.rfile.read(size))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            return self.reply(415, {'error': 'That file could not be read as a photo. Use a JPG, PNG or WebP.'})
        self.reply(200, {'scores': result})
