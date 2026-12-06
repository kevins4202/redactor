"""Exercise the upload -> worker -> output path without loading model weights."""
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from redactor import studio


@pytest.fixture
def client(tmp_path, monkeypatch):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    (scripts / 'remove_object.py').write_text('''
import argparse, json, shutil, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('input');p.add_argument('--text');p.add_argument('-o')
a=p.parse_args()
print('selecting target from text', flush=True)
time.sleep(.25)
if a.text=='fail':
    raise ValueError('No object matched your description.')
print('tracking SAM 2', flush=True)
shutil.copyfile(a.input,a.o)
Path(a.o).with_suffix('.json').write_text(json.dumps({'text':a.text}))
print('reconstructed 2 / 3', flush=True)
''')
    (tmp_path / 'examples').mkdir()
    (tmp_path / 'examples/occlusion.mp4').write_bytes(b'example video')
    monkeypatch.setattr(studio, 'ROOT', tmp_path)
    with TestClient(studio.create_app(tmp_path / 'storage')) as browser:
        yield browser, tmp_path / 'storage'


def wait(browser, job):
    for _ in range(100):
        state = browser.get('/jobs/' + job).json()
        if state['status'] != 'processing':
            return state
        time.sleep(.03)
    pytest.fail('Worker did not finish')


def test_upload_worker_and_seekable_output(client):
    browser, storage = client
    text = 'woman in white; $(touch forbidden)'
    payload = b'0123456789' * 20
    response = browser.post('/jobs', data={'text': text}, files={'video': ('../../escape.mp4', payload, 'video/mp4')})
    assert response.status_code == 202
    job = response.json()['id']
    assert browser.get('/jobs/' + job + '/output').status_code == 409
    assert browser.post('/jobs', data={'text': 'dog'}, files={'video': ('dog.mp4', b'x')}).status_code == 409
    assert wait(browser, job)['status'] == 'complete'
    result = browser.get('/jobs/' + job + '/output', headers={'Range': 'bytes=10-19'})
    assert result.status_code == 206 and result.content == payload[10:20]
    assert (storage / job / 'input').read_bytes() == payload
    assert json.loads((storage / job / 'output.json').read_text())['text'] == text
    assert not (storage.parent / 'escape.mp4').exists()
    assert browser.get('/jobs/not-a-job/output').status_code == 404


def test_failure_releases_worker_and_does_not_publish_output(client):
    browser, _ = client
    job = browser.post('/jobs', data={'text': 'fail'}, files={'video': ('v.mp4', b'x')}).json()['id']
    state = wait(browser, job)
    assert state['status'] == 'failed' and 'No object matched' in state['message']
    assert browser.get('/jobs/' + job + '/output').status_code == 409
    next_job = browser.post('/jobs', data={'text': 'dog'}, files={'video': ('v.mp4', b'x')})
    assert next_job.status_code == 202
    assert wait(browser, next_job.json()['id'])['status'] == 'complete'


def test_validation_and_local_request_boundary(client, monkeypatch):
    browser, storage = client
    assert browser.get('/').status_code == 200
    example = browser.get('/example')
    assert example.content == b'example video'
    assert example.headers['cache-control'] == 'no-store'
    assert browser.post('/jobs', data={'text': '   '}, files={'video': ('v.mp4', b'x')}).status_code == 400
    assert browser.post('/jobs', data={'text': 'dog'}, files={'video': ('v.mp4', b'')}).status_code == 400
    monkeypatch.setattr(studio, 'MAX_UPLOAD', 3)
    assert browser.post('/jobs', data={'text': 'dog'}, files={'video': ('v.mp4', b'1234')}).status_code == 413
    assert not list(storage.iterdir())
    assert browser.post('/jobs', headers={'Origin': 'https://unrelated.example'}, data={'text': 'dog'}, files={'video': ('v.mp4', b'x')}).status_code == 403


def test_legacy_dog_codec_is_converted_for_browser_preview(client, tmp_path):
    import hashlib
    import shutil
    import subprocess
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg required')
    browser, storage = client
    source = Path(__file__).resolve().parents[1] / 'examples/dog.mp4'
    payload = source.read_bytes()
    before = hashlib.sha256(payload).hexdigest()
    response = browser.post('/preview', files={'video': ('dog.mp4', payload, 'video/mp4')})
    assert response.status_code == 200 and response.headers['content-type'] == 'video/mp4'
    assert not list(storage.iterdir()), 'Disposable previews must be cleaned after streaming'
    preview = tmp_path / 'preview.mp4'
    preview.write_bytes(response.content)
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                            '-show_entries', 'stream=codec_name,pix_fmt,nb_frames',
                            '-of', 'json', str(preview)], capture_output=True, text=True, check=True)
    video = json.loads(probe.stdout)['streams'][0]
    assert video['codec_name'] == 'h264' and video['pix_fmt'] == 'yuv420p'
    assert int(video['nb_frames']) == 37
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_bad_preview_upload_is_rejected_and_cleaned(client, monkeypatch):
    browser, storage = client
    monkeypatch.setattr(studio, 'MAX_UPLOAD', 3)
    assert browser.post('/preview', files={'video': ('v.mp4', b'1234')}).status_code == 413
    assert browser.post('/preview', files={'video': ('v.mp4', b'')}).status_code == 400
    assert not list(storage.iterdir())


def test_preview_decoder_failure_is_cleaned(client):
    import shutil
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg required')
    browser, storage = client
    assert browser.post('/preview', files={'video': ('v.mp4', b'not a video')}).status_code == 400
    assert not list(storage.iterdir())
