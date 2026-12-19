"""Loopback-only single-worker LYNX service."""

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from lynx.engine import ROOT, Models, sound, vision
from lynx.motion import timeline
from lynx.movie import encode
from lynx.sequences import summarize

WITH_FACE = os.environ.get("LYNX_FACE") == "1"
WITH_VOTING = os.environ.get("LYNX_VOTING") == "1"
FACE_METHOD = "CatFLW enabled" if WITH_FACE else "facial landmarks disabled"
METHOD = f"YOLOX tiny, ViTPose-S APT36K, DeepLab, YAMNet, {FACE_METHOD}. Approximate measurements. Ear sides are screen-relative. hz = dominant band component, pitch = periodicity estimate. Early and late medians must differ by at least 1 semitone for a directional contour. Require 45% pitch coverage and two usable windows in every third. A possible contact call requires one cat, sound and at least two frontal open-mouth samples. Sequences group candidates under 6s apart. Gaps run from end to onset. Facing and apparent growth support tentative social readings. Tail direction comes from the ViTPose base and DeepLab silhouette in 2D. recovered identifies rotated detections, weaker adjacent proposals or bracketed search boxes. faceTurn counts counterclockwise quarter-turns used for facial inference. Forward-backward optical flow, local colour and relative joint motion support temporal tracking. Two clear jaw samples are required for an audio match. acoustics gives YAMNet scores and band contrast in dB relative to the lower quartile. These are not intent probabilities. trackedJoints and tailTracked are short predictions. faceSupported uses newly regressed landmarks checked against motion. poseNodes adds display-only torso geometry and short gap estimates. inferredJoints lists filled indices among the first 17. Green crossbars indicate torso width, not limb joints. legRegions gives paired front and rear upper-leg areas in image coordinates, not paws. limbEstimates identifies recovered joints. tailEstimate is a tentative projected segment supported by appearance, geometry and nearby frames. tailHint is its image direction. These fields are display-only and do not count as behavioral evidence. Camera motion can mimic approach. Dialogue is illustrative, not decoded intent."
LIMIT = 1024**3
SECONDS = 600
MODELS = Models(with_face=WITH_FACE)
VOTERS = None
if WITH_VOTING:
    from lynx.voters import Voters

    VOTERS = Voters(ROOT / "models")
    METHOD += (
        " Experimental CatMeows voting uses YAMNet, Perch v2 and acoustic features."
        " Context labels describe recording similarity only. Visual cues gate possible"
        " contact. Vote counts are not probabilities."
    )
jobs = {}
lock = threading.Lock()
executor = ThreadPoolExecutor(1)
encoder = ThreadPoolExecutor(1)
temp = tempfile.TemporaryDirectory(prefix="lynx-")
cache = Path(temp.name)
allowed = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts,flv,asf,ogg"
restrict = ["-protocol_whitelist", "file", "-format_whitelist", allowed]


def analyze(key):
    with lock:
        if key not in jobs:
            return
        job = jobs[key]
    folder = cache / key
    video = folder / "clip.mp4"
    src = folder / "source"

    def progress(p):
        if job.get("cancel"):
            raise InterruptedError
        job.update(progress=p, status="processing")

    try:
        progress(1)
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                *restrict,
                "-show_entries",
                "format=duration:stream=codec_type,width,height",
                "-of",
                "json",
                str(src),
            ],
            timeout=20,
        )
        info = json.loads(raw)
        tracks = info.get("streams", [])
        vis = next((x for x in tracks if x["codec_type"] == "video"), None)
        if not vis:
            raise ValueError("decode")
        if (
            vis["width"] * vis["height"] > 34000000
            or float(info["format"].get("duration", 0)) > SECONDS + 0.1
        ):
            raise ValueError("limit")
        audio = any(x["codec_type"] == "audio" for x in tracks)
        progress(4)
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "4",
            *restrict,
            "-i",
            str(src),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-map_metadata",
            "-1",
            "-t",
            str(SECONDS + 1),
            "-vf",
            "scale=w='min(iw,1280)':h='min(ih,1280)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1,fps=30",
            "-c:v",
            "libx264",
            "-threads",
            "5",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-ac",
            "1",
            "-c:a",
            "aac",
            "-b:a",
            "80k",
            "-movflags",
            "+faststart",
            str(video),
        ]
        with subprocess.Popen(cmd) as proc:
            try:
                for _ in range(2400):
                    if proc.poll() is not None:
                        break
                    time.sleep(0.15)
                    progress(6)
                else:
                    raise ValueError("decode")
            finally:
                if proc.poll() is None:
                    proc.kill()
            if proc.returncode:
                raise ValueError("decode")
        src.unlink(missing_ok=True)
        meta = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=duration,width,height,codec_type",
                    "-of",
                    "json",
                    str(video),
                ],
                timeout=20,
            )
        )["streams"]
        duration = float(meta[0]["duration"])
        if duration > SECONDS + 0.1:
            raise ValueError("limit")
        audio = audio and len(meta) > 1
        records, dt = vision(MODELS, video, progress)
        events = []
        wave = []
        if audio:
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(video),
                    "-t",
                    str(duration),
                    "-vn",
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-f",
                    "f32le",
                    "-",
                ],
                timeout=60,
            )
            samples = np.frombuffer(raw, "f")
            n = round(duration * 16000)
            if len(samples):
                events, wave = sound(
                    MODELS,
                    np.pad(samples[:n], (0, max(0, n - len(samples)))),
                    records,
                    dt,
                    folder,
                    progress,
                    voters=VOTERS,
                )
        report = {
            "width": meta[0]["width"],
            "height": meta[0]["height"],
            "duration": duration,
            "interval": dt,
            "frames": records,
            "events": events,
            "sequences": summarize(events, records),
            "votingEnabled": WITH_VOTING,
            "wave": wave,
            "method": METHOD,
        }
        (folder / "report.json").write_text(json.dumps(report, allow_nan=False))
        (folder / "motion.json").write_text(
            json.dumps(timeline(report), separators=(",", ":"))
        )
        job.update(status="ready", progress=100, updated=time.time())
    except InterruptedError:
        pass
    except Exception as e:  # noqa: BLE001 - mark a failed background job and preserve its traceback
        traceback.print_exc()
        job.update(
            status="error",
            error="limit"
            if str(e) == "limit"
            else "decode"
            if isinstance(e, (ValueError, subprocess.SubprocessError))
            else "internal",
            updated=time.time(),
        )
    finally:
        src.unlink(missing_ok=True)
        if job.get("cancel") or job["status"] == "error":
            shutil.rmtree(folder, ignore_errors=True)


def discard(key):
    job = jobs.pop(key, None)
    if not job:
        return
    job["cancel"] = True
    if job["status"] != "processing" and not job.get("exporting"):
        shutil.rmtree(cache / key, ignore_errors=True)


async def sweep():
    while True:
        await asyncio.sleep(60)
        with lock:
            for k, j in list(jobs.items()):
                if (
                    j["status"] in ["ready", "error"]
                    and not j.get("exporting")
                    and time.time() - j["updated"] > 7200
                ):
                    discard(k)


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(sweep())
    yield
    task.cancel()
    for k in list(jobs):
        discard(k)
    executor.shutdown(wait=True, cancel_futures=True)
    encoder.shutdown(wait=True, cancel_futures=True)
    temp.cleanup()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def guard(req: Request, call_next):
    if req.headers.get("sec-fetch-site", "none") not in ["same-origin", "none"] or (
        req.method in ["POST", "DELETE"] and req.headers.get("x-lynx") != "1"
    ):
        return Response(status_code=403)
    res = await call_next(req)
    res.headers["Cache-Control"] = "no-store"
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'"
    )
    return res


@app.get("/capabilities")
def capabilities():
    return {"face": WITH_FACE, "voting": WITH_VOTING}


@app.post("/jobs")
async def upload(req: Request):
    key = uuid.uuid4().hex
    length = int(req.headers.get("content-length", "0"))
    if length > LIMIT:
        raise HTTPException(413)
    with lock:
        if (
            len(jobs) >= 10
            or sum(j["status"] not in ["ready", "error"] for j in jobs.values()) >= 3
        ):
            raise HTTPException(429)
        jobs[key] = {"status": "uploading", "progress": 0, "updated": time.time()}
    folder = cache / key
    try:
        folder.mkdir()
        size = 0
        with (folder / "source").open("wb") as f:
            async for chunk in req.stream():
                size += len(chunk)
                if size > LIMIT:
                    raise HTTPException(413)
                f.write(chunk)
        if not size:
            raise HTTPException(400)
        jobs[key].update(status="queued")
        executor.submit(analyze, key)
        return {"id": key}
    except BaseException:
        discard(key)
        raise


@app.get("/jobs/{key}")
def status(key: str):
    with lock:
        if key not in jobs:
            raise HTTPException(404)
        return jobs[key].copy()


@app.delete("/jobs/{key}")
def delete(key: str):
    with lock:
        discard(key)
    return {"ok": True}


def render_export(key, job, lang):
    directory = cache / key
    partial = directory / f"incomplete-{lang}.mp4"

    def progress(p):
        if job.get("cancel") or job.get("stop_export"):
            raise InterruptedError
        job["render"] = p

    try:
        progress(0)
        encode(directory, lang, partial, progress)
        progress(99)
        partial.replace(directory / f"LYNX-{lang}.mp4")
        job["render"] = 100
    except InterruptedError:
        job["render"] = -2
    except Exception:  # noqa: BLE001 - catch failed media jobs at the worker boundary
        traceback.print_exc()
        job["render"] = -1
    finally:
        partial.unlink(missing_ok=True)
        with lock:
            job.update(exporting=None, updated=time.time())
            if job.get("cancel"):
                shutil.rmtree(directory, ignore_errors=True)


@app.post("/jobs/{key}/export/{lang}")
def start_export(key: str, lang: str):
    if lang not in ("en", "ar"):
        raise HTTPException(400)
    with lock:
        job = jobs.get(key)
        if not job or job["status"] != "ready":
            raise HTTPException(404)
        if (cache / key / f"LYNX-{lang}.mp4").is_file():
            return {"ready": True}
        if job.get("exporting") and job["exporting"] != lang:
            raise HTTPException(409)
        if not job.get("exporting"):
            job.update(exporting=lang, render=0, stop_export=False)
            encoder.submit(render_export, key, job, lang)
        return {"ready": False}


@app.delete("/jobs/{key}/export/{lang}")
def stop_export(key: str, lang: str):
    with lock:
        task = jobs.get(key, {})
        if task.get("exporting") == lang:
            task["stop_export"] = True
    return {"ok": True}


@app.get("/jobs/{key}/{asset}")
def asset(key: str, asset: str):
    if (
        asset
        not in [
            "clip.mp4",
            "report.json",
            "spectrum.png",
            "motion.json",
            "LYNX-ar.mp4",
            "LYNX-en.mp4",
        ]
        or jobs.get(key, {}).get("status") != "ready"
    ):
        raise HTTPException(404)
    path = cache / key / asset
    if not path.exists():
        raise HTTPException(404)
    return FileResponse(path, filename=asset if asset.startswith("LYNX-") else None)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.environ.get("LYNX_PORT", "8765")),
        access_log=False,
    )
