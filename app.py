import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from time import perf_counter, process_time
from typing import Literal
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from compute import verify_result
from gpu import detect_gpu
from scheduler import CPU_WORKERS, add_in_parallel

try:
    import psutil
except ImportError:
    psutil = None


WEB = Path(__file__).with_name("web")
MAX_BLOCKS = 250_000
logger = logging.getLogger(__name__)


class JobRequest(BaseModel):
    size: int = Field(strict=True, gt=0, le=5_000_000)
    chunk_size: int = Field(strict=True, gt=0, le=5_000_000)
    repeats: int = Field(default=1, strict=True, gt=0, le=200)
    mode: Literal["auto", "cpu", "gpu"] = "auto"


@dataclass
class Job:
    job_id: str
    total_blocks: int
    counts: dict[str, int]
    status: str = "running"
    counts_lock: Lock = field(default_factory=Lock)
    elapsed_ms: float = 0
    cpu_time_ms: float = 0
    cpu_percent: float | None = None
    rss_mib: float | None = None
    peak_rss_mib: float | None = None
    result_preview: list[int] | None = None
    verified: bool | None = None
    error: str | None = None

    def block_done(self, name):
        with self.counts_lock:
            self.counts[name] += 1

    def snapshot(self):
        with self.counts_lock:
            counts = self.counts.copy()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "total_blocks": self.total_blocks,
            "processed_blocks": sum(counts.values()),
            "counts": counts,
            "elapsed_ms": self.elapsed_ms,
            "cpu_time_ms": self.cpu_time_ms,
            "cpu_percent": self.cpu_percent,
            "rss_mib": self.rss_mib,
            "peak_rss_mib": self.peak_rss_mib,
            "result_preview": self.result_preview,
            "verified": self.verified,
            "error": self.error,
        }


def read_rss_mib():
    """Читает физическую память процесса через psutil или Linux /proc."""
    if psutil is not None:
        try:
            return psutil.Process().memory_info().rss / (1024 ** 2)
        except psutil.Error:
            pass
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def calculate(request, job, workers):
    a = np.arange(request.size, dtype=np.int32)
    b = a * 10
    for _ in range(request.repeats):
        result, _ = add_in_parallel(a, b, request.chunk_size, workers=workers, on_block_done=job.block_done)
    return result[:10].tolist(), verify_result(a, b, result)


async def run_job(request, job, workers):
    started = previous_time = perf_counter()
    initial_cpu = previous_cpu = process_time()
    job.rss_mib = job.peak_rss_mib = read_rss_mib()
    calculation = asyncio.create_task(asyncio.to_thread(calculate, request, job, workers))

    while True:
        done, _ = await asyncio.wait({calculation}, timeout=0.25)
        now = perf_counter()
        cpu = process_time()
        job.elapsed_ms = round((now - started) * 1000, 2)
        job.cpu_time_ms = round((cpu - initial_cpu) * 1000, 2)
        job.cpu_percent = round(100 * (cpu - previous_cpu) / (now - previous_time), 1)
        job.rss_mib = read_rss_mib()
        if job.rss_mib is not None:
            job.peak_rss_mib = max(job.peak_rss_mib or 0, job.rss_mib)
        previous_time, previous_cpu = now, cpu
        if done:
            break

    try:
        job.result_preview, job.verified = calculation.result()
    except Exception:
        logger.exception("Ошибка вычисления задания %s", job.job_id)
        job.error = "Ошибка при выполнении расчёта."
        job.status = "failed"
    else:
        job.status = "done"


@asynccontextmanager
async def lifespan(application):
    application.state.jobs = {}
    application.state.job_task = None
    application.state.gpu, application.state.gpu_reason = detect_gpu()
    yield
    if application.state.job_task is not None:
        await application.state.job_task


app = FastAPI(title="Платформа вычислений", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/devices")
async def get_devices():
    gpu = app.state.gpu
    return {"gpu": gpu.name if gpu is not None else None, "gpu_reason": app.state.gpu_reason}


@app.post("/jobs", status_code=202)
async def create_job(request: JobRequest, response: Response):
    total = ((request.size + request.chunk_size - 1) // request.chunk_size) * request.repeats
    if total > MAX_BLOCKS:
        raise HTTPException(422, "Слишком много блоков. Увеличь размер блока или уменьши число повторов.")

    jobs = app.state.jobs
    if any(job.status == "running" for job in jobs.values()):
        raise HTTPException(409, "Дождись завершения текущего расчёта.")

    gpu = app.state.gpu
    if request.mode == "gpu" and gpu is None:
        raise HTTPException(503, app.state.gpu_reason)
    workers = {} if request.mode == "gpu" else CPU_WORKERS.copy()
    if request.mode != "cpu" and gpu is not None:
        workers["GPU"] = gpu.add

    if len(jobs) >= 20:
        del jobs[next(iter(jobs))]

    job = Job(uuid4().hex, total, dict.fromkeys(workers, 0))
    jobs[job.job_id] = job
    app.state.job_task = asyncio.create_task(run_job(request, job, workers))
    response.headers["Location"] = f"/jobs/{job.job_id}"
    return job.snapshot()


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Задание не найдено.")
    return job.snapshot()
