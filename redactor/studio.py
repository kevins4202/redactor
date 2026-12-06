"""One local removal job at a time, using the existing command-line pipeline."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD = 256 * 1024 * 1024


async def save_upload(video, destination):
    size = 0
    try:
        with destination.open('wb') as output:
            while chunk := await video.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD:
                    raise HTTPException(413, 'Choose a video smaller than 256 MB.')
                output.write(chunk)
        if not size:
            raise HTTPException(400, 'Choose a video first.')
    finally:
        await video.close()


def convert_preview(source, output):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise HTTPException(503, 'FFmpeg is needed to prepare a video preview.')
    command = [ffmpeg, '-v', 'error', '-nostdin', '-y', '-i', str(source),
               '-map', '0:v:0', '-map', '0:a?',
               '-vf', "scale=w='trunc(min(640,iw)/2)*2':h=-2",
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
               '-pix_fmt', 'yuv420p', '-threads', '2', '-c:a', 'aac',
               '-movflags', '+faststart', str(output)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired as error:
        raise HTTPException(400, 'Preview preparation took too long. Try a shorter clip.') from error
    if result.returncode or not output.is_file():
        raise HTTPException(400, 'Could not preview this file. Choose a readable video.')


class RemovalJobs:
    def __init__(self, storage):
        self.storage = Path(storage).resolve()
        self.storage.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.slot = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.process = None
        self.stopping = threading.Event()

    def run(self, job_id, text):
        job = self.jobs[job_id]
        directory = self.storage / job_id
        tail = []
        try:
            command = [sys.executable, '-u', str(ROOT / 'scripts/remove_object.py'),
                       str(directory / 'input'), '--text', text, '-o', str(directory / 'output.mp4')]
            with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                self.process = process
                if self.stopping.is_set():
                    process.terminate()
                with (directory / 'processing.log').open('w') as log:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        tail = (tail + [line.strip()])[-12:]
                        if line.startswith('decoding'):
                            job['message'] = 'Reading your video…'
                        elif line.startswith('selecting target'):
                            job['message'] = 'Finding the object from your description…'
                        elif line.startswith('tracking'):
                            job['message'] = 'Tracking the object through the video…'
                        elif line.startswith('recovered target'):
                            job['message'] = 'Found the target again; continuing tracking…'
                        elif line.startswith('reconstructing'):
                            job['message'] = 'Rebuilding the background…'
                        elif match := re.match(r'reconstructed (\d+) / (\d+)', line):
                            job['message'] = f'Rebuilding the background: frame {int(match[1])+1} of {match[2]}…'
                    code = process.wait()
            if code or not (directory / 'output.mp4').is_file():
                detail = next((line for line in reversed(tail) if re.match(r'\w*(Error|Exception):', line)), '')
                raise RuntimeError(detail or 'Processing failed. Try a short, single-shot video with the object visible at the start.')
            job.update(status='complete', message='Your video is ready.')
        except Exception as error:
            job.update(status='failed', message=str(error))
        finally:
            self.process = None
            self.slot.release()

    def close(self):
        self.stopping.set()
        process = self.process
        if process and process.poll() is None:
            process.terminate()
        self.executor.shutdown(wait=True, cancel_futures=True)


def create_app(storage=None, example_video=None):
    jobs = RemovalJobs(storage or ROOT / 'output/studio')

    @asynccontextmanager
    async def lifespan(app):
        yield
        jobs.close()

    app = FastAPI(title='Video removal', lifespan=lifespan)
    app.state.removal_jobs = jobs
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', 'testserver'])

    @app.middleware('http')
    async def local_requests(request: Request, call_next):
        origin = request.headers.get('origin')
        if request.method == 'POST' and origin and urlsplit(origin).netloc != request.headers.get('host'):
            from fastapi.responses import JSONResponse
            return JSONResponse({'detail': 'Open this page directly on localhost.'}, status_code=403)
        return await call_next(request)

    @app.get('/')
    def home():
        return FileResponse(Path(__file__).with_name('studio.html'), headers={'Cache-Control': 'no-store'})

    @app.get('/example')
    def example():
        return FileResponse(example_video or ROOT / 'examples/occlusion.mp4', media_type='video/mp4', headers={'Cache-Control': 'no-store'})

    @app.post('/preview')
    async def preview(video: UploadFile = File(...)):
        # A disposable copy for the browser; removal still receives the original upload.
        directory = Path(tempfile.mkdtemp(prefix='.preview-', dir=jobs.storage))
        try:
            await save_upload(video, directory / 'input')
            await run_in_threadpool(convert_preview, directory / 'input', directory / 'preview.mp4')
            return FileResponse(directory / 'preview.mp4', media_type='video/mp4',
                                headers={'Cache-Control': 'no-store'},
                                background=BackgroundTask(shutil.rmtree, directory, ignore_errors=True))
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    @app.post('/jobs', status_code=202)
    async def start(video: UploadFile = File(...), text: str = Form(...)):
        text = text.strip()
        if not text or len(text) > 300:
            await video.close()
            raise HTTPException(400, 'Describe one object to remove (up to 300 characters).')
        if not jobs.slot.acquire(blocking=False):
            await video.close()
            raise HTTPException(409, 'A video is already processing. Wait for it to finish.')
        job_id = uuid4().hex
        directory = jobs.storage / job_id
        try:
            directory.mkdir()
            await save_upload(video, directory / 'input')
            jobs.jobs[job_id] = {'status': 'processing', 'message': 'Starting…'}
            jobs.executor.submit(jobs.run, job_id, text)
        except Exception:
            jobs.jobs.pop(job_id, None)
            shutil.rmtree(directory, ignore_errors=True)
            jobs.slot.release()
            raise
        finally:
            await video.close()
        return {'id': job_id}

    def entry(job_id):
        if job_id not in jobs.jobs:
            raise HTTPException(404, 'Video not found. Upload it again if the app restarted.')
        return jobs.jobs[job_id]

    @app.get('/jobs/{job_id}')
    def status(job_id: str):
        return entry(job_id).copy()

    @app.get('/jobs/{job_id}/output')
    def output(job_id: str):
        if entry(job_id)['status'] != 'complete':
            raise HTTPException(409, 'The output is not ready yet.')
        return FileResponse(jobs.storage / job_id / 'output.mp4', media_type='video/mp4')

    return app


def main():
    import uvicorn
    print('Open http://127.0.0.1:8766. Videos stay on this computer.', flush=True)
    uvicorn.run(create_app(), host='127.0.0.1', port=8766)
