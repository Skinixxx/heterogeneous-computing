import asyncio
import logging
import os
import platform
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hmac import compare_digest
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter, process_time
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from compute import verify_result
from fpga import detect_fpga_simulator
from gpu import detect_gpu
from machines import REMOTE_BLOCK_LIMIT, BlockResult, DistributedRun, Heartbeat, Machine
from scheduler import CPU_WORKERS, add_in_parallel

try:
    import psutil
except ImportError:
    psutil = None


WEB = Path(__file__).with_name("web")
MAX_BLOCKS = 250_000
MAX_ACTIVE_JOBS = 8
MAX_SAVED_JOBS = 20
logger = logging.getLogger(__name__)


class JobRequest(BaseModel):
    size: int = Field(strict=True, gt=0, le=5_000_000)
    chunk_size: int = Field(strict=True, gt=0, le=5_000_000)
    repeats: int = Field(default=1, strict=True, gt=0, le=200)
    mode: Literal["auto", "cpu", "gpu", "fpga", "distributed"] = "auto"


@dataclass
class Job:
    job_id: str
    total_blocks: int
    counts: dict[str, int]
    status: str = "queued"
    counts_lock: Lock = field(default_factory=Lock)
    worker_labels: dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0
    cpu_time_ms: float = 0
    cpu_percent: float | None = None
    rss_mib: float | None = None
    peak_rss_mib: float | None = None
    result_preview: list[int] | None = None
    verified: bool | None = None
    error: str | None = None

    def block_done(self, name, label=None):
        with self.counts_lock:
            self.counts[name] = self.counts.get(name, 0) + 1
            if label is not None:
                self.worker_labels[name] = label

    def snapshot(self, queue_position=None):
        with self.counts_lock:
            counts = self.counts.copy()
            worker_labels = self.worker_labels.copy()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "queue_position": queue_position,
            "total_blocks": self.total_blocks,
            "processed_blocks": sum(counts.values()),
            "counts": counts,
            "worker_labels": worker_labels,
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
    job.status = "running"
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


async def run_distributed_job(request, job):
    run = DistributedRun(job, request.size, request.chunk_size)
    app.state.distributed_run = run
    job.status = "running"
    started = monotonic()
    try:
        while run.finished < job.total_blocks:
            await asyncio.sleep(.2)
            now = monotonic()
            job.elapsed_ms = round((now - started) * 1000, 2)
            if now - run.last_progress > 30:
                job.error = "За 30 секунд не получено ни одного блока. Проверь связь с агентами."
                job.status = "failed"
                return
        job.result_preview = run.preview.tolist()
        job.verified = True  # Каждый возвращённый блок уже проверен на сервере.
        job.status = "done"
    finally:
        app.state.distributed_run = None


async def process_jobs(queue):
    # Один расчёт за раз: задания используют общий GPU и общие метрики процесса.
    while True:
        entry = await queue.get()
        try:
            if entry is None:
                return
            request, job, workers = entry
            if request.mode == "distributed":
                await run_distributed_job(request, job)
            else:
                await run_job(request, job, workers)
        finally:
            queue.task_done()


@asynccontextmanager
async def lifespan(application):
    queue = asyncio.Queue()
    application.state.jobs = {}
    application.state.job_queue = queue
    application.state.gpu, application.state.gpu_reason = detect_gpu()
    application.state.fpga = detect_fpga_simulator()
    application.state.machines = {}
    application.state.distributed_run = None
    application.state.agent_token = os.environ.get("HETERO_AGENT_TOKEN")
    runner = asyncio.create_task(process_jobs(queue))
    try:
        yield
    finally:
        queue.put_nowait(None)
        await runner


app = FastAPI(title="Платформа вычислений", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(WEB / "index.html")


@app.get("/devices")
async def get_devices():
    gpu = app.state.gpu
    fpga = app.state.fpga
    return {
        "gpu": gpu.name if gpu is not None else None,
        "gpu_reason": app.state.gpu_reason,
        "fpga_simulator": fpga.name if fpga is not None else None,
    }


@app.get("/machines")
async def get_machines():
    now = monotonic()
    gpu = app.state.gpu
    local = {
        "id": "local", "nickname": platform.node(), "os": platform.system(),
        "ip": None, "online": True, "backend": "local",
        "gpu": gpu.name if gpu is not None else None,
        "cpu_percent": psutil.cpu_percent() if psutil is not None else None,
        "ram_percent": psutil.virtual_memory().percent if psutil is not None else None,
        "last_seen_seconds": 0,
    }
    machines = [
        {
            "id": machine_id, **machine.data.model_dump(), "ip": machine.ip,
            "online": machine.online(now), "last_seen_seconds": int(now - machine.seen_at),
        }
        for machine_id, machine in app.state.machines.items()
    ]
    return {"machines": [local, *machines], "agents_enabled": bool(app.state.agent_token)}


def authorize_agent(authorization: str = Header(default="")):
    token = app.state.agent_token
    if not token:
        raise HTTPException(503, "На сервере не настроен HETERO_AGENT_TOKEN.")
    if not compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "Неверный ключ агента.")


@app.put("/agents/{machine_id}/heartbeat", status_code=204, dependencies=[Depends(authorize_agent)])
async def heartbeat(machine_id: UUID, data: Heartbeat, request: Request):
    machines = app.state.machines
    now = monotonic()
    if machine_id not in machines and len(machines) >= 64:
        offline = next((key for key, machine in machines.items() if not machine.online(now)), None)
        if offline is None:
            raise HTTPException(429, "Достигнут предел зарегистрированных агентов.")
        del machines[offline]
    machines[machine_id] = Machine(data, request.client.host if request.client else None, now)


@app.post("/agents/{machine_id}/claim", dependencies=[Depends(authorize_agent)])
async def claim_block(machine_id: UUID):
    now = monotonic()
    machine = app.state.machines.get(machine_id)
    if machine is None or not machine.online(now):
        raise HTTPException(409, "Сначала отправь heartbeat.")
    run = app.state.distributed_run
    return run.claim(machine_id, now) if run is not None else None


@app.post("/agents/{machine_id}/result", status_code=204, dependencies=[Depends(authorize_agent)])
async def complete_block(machine_id: UUID, result: BlockResult):
    run = app.state.distributed_run
    machine = app.state.machines.get(machine_id)
    try:
        accepted = run and machine and run.complete(machine_id, machine.data.nickname, result, monotonic())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not accepted:
        raise HTTPException(409, "Блок уже завершён или срок аренды истёк.")


@app.post("/jobs", status_code=202)
async def create_job(request: JobRequest, response: Response):
    total = ((request.size + request.chunk_size - 1) // request.chunk_size) * request.repeats
    if total > MAX_BLOCKS:
        raise HTTPException(422, "Слишком много блоков. Увеличь размер блока или уменьши число повторов.")
    if request.mode == "distributed":
        if request.chunk_size > REMOTE_BLOCK_LIMIT:
            raise HTTPException(422, f"Размер удалённого блока ограничен {REMOTE_BLOCK_LIMIT} элементами.")
        if not any(machine.online(monotonic()) for machine in app.state.machines.values()):
            raise HTTPException(503, "Сначала подключи агента во вкладке «Машины».")
    if request.mode == "fpga" and (request.size * request.repeats > 100_000 or total > 100):
        raise HTTPException(422, "Для симуляции FPGA допустимо до 100 блоков и 100 000 элементов за запуск.")

    jobs = app.state.jobs
    gpu = app.state.gpu
    if request.mode == "gpu" and gpu is None:
        raise HTTPException(503, app.state.gpu_reason)
    workers = CPU_WORKERS.copy() if request.mode in ("auto", "cpu") else {}
    if request.mode in ("auto", "gpu") and gpu is not None:
        workers["GPU"] = gpu.add
    if request.mode == "fpga":
        if app.state.fpga is None:
            raise HTTPException(503, "Для симуляции FPGA установи Icarus Verilog.")
        workers["FPGA · симуляция"] = app.state.fpga.add

    waiting = sum(job.status == "queued" for job in jobs.values())
    running = any(job.status == "running" for job in jobs.values())
    if waiting + running >= MAX_ACTIVE_JOBS:
        raise HTTPException(429, "Очередь заполнена. Попробуй снова после завершения одного из заданий.")

    if len(jobs) >= MAX_SAVED_JOBS:
        finished_id = next(job_id for job_id, job in jobs.items() if job.status in ("done", "failed"))
        del jobs[finished_id]

    job = Job(uuid4().hex, total, dict.fromkeys(workers, 0))
    jobs[job.job_id] = job
    app.state.job_queue.put_nowait((request, job, workers))
    response.headers["Location"] = f"/jobs/{job.job_id}"
    return job.snapshot(queue_position=waiting + 1)


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    jobs = app.state.jobs
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Задание не найдено.")
    if job.status == "queued":
        position = 1
        for previous in jobs.values():
            if previous is job:
                break
            if previous.status == "queued":
                position += 1
        return job.snapshot(queue_position=position)
    return job.snapshot()
