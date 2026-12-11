"""One local removal job at a time, using the existing command-line pipeline."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import re
import json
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
                       str(directory / 'input'), '-o', str(directory / 'output.mp4')]
            if (directory / 'targets.json').is_file():
                command += ['--targets',str(directory / 'targets.json')]
            else:
                command += ['--text',text]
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
            report_path = directory / 'output.json'
            report = json.loads(report_path.read_text()) if report_path.is_file() else {}
            job.update(status='complete',message='Your video is ready.',review=report.get('review',[]),
                       fps=report.get('fps',30),frames=report.get('frames',0))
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

    @app.post('/selection-frame')
    async def selection_frame(video: UploadFile = File(...)):
        from .selection import first_frame, image_url
        def decode(path):
            frame,_ = first_frame(path)
            return {'image':image_url(frame),'width':frame.shape[1],'height':frame.shape[0]}
        try:
            with tempfile.TemporaryDirectory(prefix='.frame-',dir=jobs.storage) as directory:
                path = Path(directory)/'input'
                await save_upload(video,path)
                return await run_in_threadpool(decode,path)
        except (ValueError, RuntimeError) as error:
            raise HTTPException(400,str(error)) from error

    @app.post('/selection-preview')
    async def selection_preview(video: UploadFile = File(...), text: str = Form(''), targets: str = Form('')):
        from .selection import preview_selection, target_spec
        try:
            spec = target_spec(targets) if targets else None
            if len(text)>300:
                raise ValueError('Descriptions must be at most 300 characters')
            if spec is None and not text.strip():
                raise ValueError('Describe an object or draw a box')
        except ValueError as error:
            await video.close()
            raise HTTPException(400,str(error)) from error
        if not jobs.slot.acquire(blocking=False):
            await video.close()
            raise HTTPException(409,'Wait for the current preview or video to finish.')
        try:
            with tempfile.TemporaryDirectory(prefix='.selection-',dir=jobs.storage) as directory:
                path = Path(directory)/'input'
                await save_upload(video,path)
                return await run_in_threadpool(preview_selection,path,spec,text)
        except (ValueError, RuntimeError) as error:
            raise HTTPException(400,str(error)) from error
        finally:
            jobs.slot.release()

    @app.post('/jobs', status_code=202)
    async def start(video: UploadFile = File(...), text: str = Form(''), targets: str = Form('')):
        text = text.strip()
        from .selection import target_spec
        spec = None
        try:
            if targets:
                spec = target_spec(targets)
            elif not text or len(text)>300:
                raise ValueError('Describe an object or draw selection boxes (text up to 300 characters).')
        except ValueError as error:
            await video.close()
            raise HTTPException(400,str(error)) from error
        if not jobs.slot.acquire(blocking=False):
            await video.close()
            raise HTTPException(409, 'A video is already processing. Wait for it to finish.')
        job_id = uuid4().hex
        directory = jobs.storage / job_id
        try:
            directory.mkdir()
            await save_upload(video, directory / 'input')
            if spec is not None:
                (directory/'targets.json').write_text(json.dumps(spec))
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

    @app.get('/jobs/{job_id}/review/{frame}.jpg')
    def thumbnail(job_id: str, frame: int):
        job = entry(job_id)
        if job['status']!='complete' or frame not in {item['start_frame'] for item in job.get('review',[])}:
            raise HTTPException(404,'Review frame not found')
        directory = jobs.storage/job_id
        path = directory/f'review-{frame}.jpg'
        if not path.is_file():
            import cv2
            import numpy as np
            capture = cv2.VideoCapture(str(directory/'input'))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES,frame)
                ok,image = capture.read()
                if not ok:
                    raise HTTPException(400,'Could not read this review frame')
            finally:
                capture.release()
            with np.load(directory/'output-assets/masks.npz') as saved:
                width = int(saved['width'])
                mask = np.unpackbits(saved['packed'][frame],axis=-1)[:,:width]>0
            image = cv2.resize(image,(width,mask.shape[0]))
            image[mask] = (.6*image[mask]+.4*np.array([70,180,240])).astype(np.uint8)
            cv2.imwrite(str(path),image)
        return FileResponse(path,media_type='image/jpeg')

    return app


def main():
    import uvicorn
    print('Open http://127.0.0.1:8766. Videos stay on this computer.', flush=True)
    uvicorn.run(create_app(), host='127.0.0.1', port=8766)
