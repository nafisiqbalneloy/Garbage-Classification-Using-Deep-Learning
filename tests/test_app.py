"""Checks that the website's code still works. Run with: python -m pytest"""
import http.client
import io
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from api.index import CLASSES, MAX_BYTES, classify, handler

SAMPLES = Path(__file__).parent.parent / 'site' / 'samples'


@pytest.fixture(scope='module')
def send():
    """Starts the real server on this computer and gives the tests a way to send it things."""
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(body, headers={}):
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=20)
        connection.request('POST', '/api/index', body, headers)
        answer = connection.getresponse()
        return answer.status, json.loads(answer.read())

    yield post
    server.shutdown()


def test_shoes_are_shoes():
    scores = classify((SAMPLES / 'shoes.jpg').read_bytes())
    assert max(scores, key=scores.get) == 'shoes'


def test_ten_bins_add_up_to_100_percent(send):
    # A plain grey picture leaves the model unsure, so its score is spread over many bins.
    photo = io.BytesIO()
    Image.new('RGB', (300, 300), 'grey').save(photo, 'PNG')
    status, answer = send(photo.getvalue())
    assert status == 200
    assert list(answer['scores']) == CLASSES
    assert sum(answer['scores'].values()) == pytest.approx(1, abs=0.001)


def test_a_file_that_is_not_a_photo_gets_an_error(send):
    status, answer = send(b'hello, I am a text file')
    assert status == 415
    assert 'could not be read' in answer['error']


def test_a_photo_that_is_too_big_is_refused(send):
    # Only says how big the photo is, so the test doesn't have to send 4 MB.
    status, answer = send(None, {'Content-Length': str(MAX_BYTES + 1)})
    assert status == 413
    assert 'over 4 MB' in answer['error']
