import asyncio
import hashlib
import json
import logging
import os
import platform
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from hmac import compare_digest
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter, process_time
from typing import Annotated, Literal
from uuid import UUID, uuid4

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from access import Access, LOCAL_ADMIN, Name, Principal, UserProfile, require_admin, require_session, router as access_router
from compute import matrix_inputs, multiply_cpu, verify_result
from fpga import detect_fpga_simulator
from gpu import detect_gpu
from machines import REMOTE_BLOCK_LIMIT, BlockResult, DistributedRun, Heartbeat, Machine
from scheduler import CPU_WORKERS, add_in_parallel
from storage import Store

try:
    import psutil
except ImportError:
    psutil = None


WEB = Path(__file__).with_name("web")
MAX_BLOCKS = 250_000
MAX_ACTIVE_JOBS = 8
MAX_SAVED_JOBS = 20
DEFAULT_USER = "local"
logger = logging.getLogger(__name__)

Browser = Annotated[Principal, Depends(require_session)]


class MachineName(BaseModel):
    nickname: Name


class MachineCreate(MachineName):
    id: UUID


class JobRequest(BaseModel):
    size: int = Field(strict=True, gt=0, le=5_000_000)
    chunk_size: int = Field(strict=True, gt=0, le=5_000_000)
    repeats: int = Field(default=1, strict=True, gt=0, le=200)
    mode: Literal["auto", "cpu", "gpu", "fpga", "distributed"] = "auto"
    user_id: str = DEFAULT_USER
    operation: Literal["add", "matmul"] = "add"


@dataclass
class Job:
    job_id: str
    total_blocks: int
    counts: dict[str, int]
    status: str = "queued"
    request: JobRequest | None = None
    workers: dict = field(default_factory=dict)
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
    preparation_ms: float = 0
    compute_ms: float = 0
    verification_ms: float = 0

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
            "parameters": self.request,
            "preparation_ms": self.preparation_ms,
            "compute_ms": self.compute_ms,
            "verification_ms": self.verification_ms,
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
    started = perf_counter()
    if request.operation == "matmul":
        a, b = matrix_inputs(request.size)
    else:
        a = np.arange(request.size, dtype=np.int32)
        b = a * 10
    job.preparation_ms = round((perf_counter() - started) * 1000, 3)
    started = perf_counter()
    for _ in range(request.repeats):
        result, _ = add_in_parallel(
            a, b, request.chunk_size, workers=workers,
            on_block_done=job.block_done, operation=request.operation,
        )
    job.compute_ms = round((perf_counter() - started) * 1000, 3)
    started = perf_counter()
    verified = np.array_equal(a @ b, result) if request.operation == "matmul" else verify_result(a, b, result)
    job.verification_ms = round((perf_counter() - started) * 1000, 3)
    return result.ravel()[:10].tolist(), verified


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
        job = await queue.get()
        try:
            if job is None:
                return
            if job.status == "cancelled":
                continue
            if job.request.mode == "distributed":
                await run_distributed_job(job.request, job)
            else:
                await run_job(job.request, job, job.workers)
        finally:
            if job is not None and job.status != "cancelled":
                app.state.store.save_job(job)
            queue.task_done()


@asynccontextmanager
async def lifespan(application):
    queue = asyncio.Queue(maxsize=MAX_SAVED_JOBS)
    store = Store(os.environ.get("HETERO_DB_PATH", str(Path(__file__).with_name("data") / "platform.sqlite3")))
    application.state.store = store
    store.execute("INSERT OR IGNORE INTO users(id, name) VALUES (?, ?)", (DEFAULT_USER, "Локальный пользователь"))
    application.state.users = {row["id"]: UserProfile(name=row["name"]) for row in store.rows("SELECT id, name FROM users")}
    application.state.access = Access(store)
    # Адреса сборки меняются вместе с содержимым, чтобы HTML не запускал старый JS из кэша.
    application.state.asset_versions = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        for name in ("dashboard.js", "dashboard.css", "vue.esm-browser.prod.js")
        if (path := WEB / "assets" / name).is_file()
    }
    # Прерванные задания не запускаем повторно: агент или GPU могли уже выполнить часть работы.
    for row in store.rows("SELECT id, snapshot FROM jobs WHERE json_extract(snapshot, '$.status') IN ('queued', 'running')"):
        snapshot = json.loads(row["snapshot"])
        snapshot.update(status="failed", error="Выполнение прервано перезапуском сервера.", queue_position=None)
        store.execute("UPDATE jobs SET snapshot=? WHERE id=?", (json.dumps(snapshot), row["id"]))
    application.state.jobs = {row["job_id"]: restore_job(row) for row in reversed(store.history(limit=MAX_SAVED_JOBS))}
    application.state.job_queue = queue
    application.state.gpu, application.state.gpu_reason = detect_gpu()
    application.state.fpga = detect_fpga_simulator()
    application.state.machines = {}
    application.state.removed_machines = set()
    application.state.local_nickname = platform.node() or "Локальный сервер"
    application.state.distributed_run = None
    application.state.agent_token = os.environ.get("HETERO_AGENT_TOKEN")
    runner = asyncio.create_task(process_jobs(queue))
    try:
        yield
    finally:
        await queue.put(None)
        await runner
        store.close()


app = FastAPI(title="Платформа вычислений", lifespan=lifespan)
app.include_router(access_router)
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/", include_in_schema=False)
async def index():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for name, version in app.state.asset_versions.items():
        html = html.replace(f'"/assets/{name}"', f'"/assets/{name}?v={version}"')
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/devices", dependencies=[Depends(require_session)])
async def get_devices():
    gpu = app.state.gpu
    fpga = app.state.fpga
    return {
        "gpu": gpu.name if gpu is not None else None,
        "gpu_reason": app.state.gpu_reason,
        "fpga_simulator": fpga.name if fpga is not None else None,
    }


@app.get("/machines", dependencies=[Depends(require_session)])
async def get_machines():
    now = monotonic()
    gpu = app.state.gpu
    local = {
        "id": "local", "nickname": app.state.local_nickname, "os": platform.system(),
        "ip": None, "online": True, "backend": "local",
        "gpu": gpu.name if gpu is not None else None,
        "cpu_percent": psutil.cpu_percent() if psutil is not None else None,
        "ram_percent": psutil.virtual_memory().percent if psutil is not None else None,
        "last_seen_seconds": 0,
    }
    machines = [
        {
            "id": machine_id,
            "os": None if machine.data is None else machine.data.os,
            "backend": None if machine.data is None else machine.data.backend,
            "gpu": None if machine.data is None else machine.data.gpu,
            "cpu_percent": None if machine.data is None else machine.data.cpu_percent,
            "ram_percent": None if machine.data is None else machine.data.ram_percent,
            "nickname": machine.nickname, "ip": machine.ip,
            "online": machine.online(now),
            "last_seen_seconds": None if machine.seen_at is None else int(now - machine.seen_at),
        }
        for machine_id, machine in app.state.machines.items()
    ]
    return {"machines": [local, *machines], "agents_enabled": bool(app.state.agent_token)}


@app.post("/machines", status_code=201, dependencies=[Depends(require_admin)])
async def add_machine(machine: MachineCreate):
    machines = app.state.machines
    if machine.id in machines:
        raise HTTPException(409, "Машина с таким UUID уже есть.")
    if len(machines) >= 64:
        raise HTTPException(429, "Достигнут предел зарегистрированных агентов.")
    machines[machine.id] = Machine(alias=machine.nickname)
    app.state.removed_machines.discard(machine.id)
    return {"id": machine.id, "nickname": machine.nickname}


@app.get("/machines/{machine_id}", dependencies=[Depends(require_session)])
async def get_machine(machine_id: UUID | Literal["local"]):
    machines = (await get_machines())["machines"]
    machine = next((row for row in machines if row["id"] == machine_id), None)
    if machine is None:
        raise HTTPException(404, "Машина не найдена.")
    return machine


@app.patch("/machines/{machine_id}", dependencies=[Depends(require_admin)])
async def rename_machine(machine_id: UUID | Literal["local"], name: MachineName):
    if machine_id == "local":
        app.state.local_nickname = name.nickname
    else:
        machine = app.state.machines.get(machine_id)
        if machine is None:
            raise HTTPException(404, "Машина не найдена.")
        machine.alias = name.nickname
    return {"id": machine_id, "nickname": name.nickname}


@app.delete("/machines/{machine_id}", status_code=204, dependencies=[Depends(require_admin)])
async def delete_machine(machine_id: UUID):
    if machine_id not in app.state.machines:
        raise HTTPException(404, "Машина не найдена.")
    del app.state.machines[machine_id]
    app.state.removed_machines.add(machine_id)


def user_info(user_id):
    profile = app.state.users.get(user_id)
    if profile is None:
        raise HTTPException(404, "Пользователь не найден.")
    account = app.state.store.rows("SELECT login, role FROM users WHERE id=?", (user_id,))[0]
    jobs = [job for job in app.state.jobs.values() if job.request.user_id == user_id]
    return {
        "id": user_id, "name": profile.name,
        "login": account["login"], "role": account["role"],
        "jobs": app.state.store.rows("SELECT COUNT(*) AS n FROM jobs WHERE user_id=?", (user_id,))[0]["n"],
        "active_jobs": sum(job.status in ("queued", "running") for job in jobs),
    }


@app.get("/users")
async def get_users(actor: Browser = LOCAL_ADMIN):
    if actor.role != "admin":
        return [user_info(actor.user_id)]
    return [user_info(user_id) for user_id in app.state.users]


@app.post("/users", status_code=201, dependencies=[Depends(require_admin)])
async def add_user(profile: UserProfile):
    user_id = uuid4().hex
    app.state.store.execute("INSERT INTO users(id, name) VALUES (?, ?)", (user_id, profile.name))
    app.state.users[user_id] = profile
    return user_info(user_id)


@app.get("/users/{user_id}")
async def get_user(user_id: str, actor: Browser = LOCAL_ADMIN):
    if actor.role != "admin" and actor.user_id != user_id:
        raise HTTPException(404, "Пользователь не найден.")
    return user_info(user_id)


@app.patch("/users/{user_id}", dependencies=[Depends(require_admin)])
async def rename_user(user_id: str, profile: UserProfile):
    user_info(user_id)
    app.state.store.execute("UPDATE users SET name=? WHERE id=?", (profile.name, user_id))
    app.state.users[user_id] = profile
    return user_info(user_id)


@app.delete("/users/{user_id}", status_code=204, dependencies=[Depends(require_admin)])
async def delete_user(user_id: str):
    profile = user_info(user_id)
    if user_id == DEFAULT_USER:
        raise HTTPException(409, "Системный профиль можно переименовать.")
    if profile["role"] == "admin":
        raise HTTPException(409, "Аккаунт администратора удалить нельзя.")
    if profile["jobs"]:
        raise HTTPException(409, "Сначала удали задания этого пользователя.")
    app.state.store.execute("DELETE FROM users WHERE id=?", (user_id,))
    del app.state.users[user_id]


def authorize_agent(authorization: str = Header(default="")):
    token = app.state.agent_token
    if not token:
        raise HTTPException(503, "На сервере не настроен HETERO_AGENT_TOKEN.")
    if not compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401, "Неверный ключ агента.")


@app.put("/agents/{machine_id}/heartbeat", status_code=204, dependencies=[Depends(authorize_agent)])
async def heartbeat(machine_id: UUID, data: Heartbeat, request: Request):
    if machine_id in app.state.removed_machines:
        raise HTTPException(403, "Этот агент удалён. Добавь его UUID снова во вкладке «Машины».")
    machines = app.state.machines
    now = monotonic()
    if machine_id not in machines and len(machines) >= 64:
        offline = next((key for key, machine in machines.items() if not machine.online(now)), None)
        if offline is None:
            raise HTTPException(429, "Достигнут предел зарегистрированных агентов.")
        del machines[offline]
    machine = machines.setdefault(machine_id, Machine())
    machine.data = data
    machine.ip = request.client.host if request.client else None
    machine.seen_at = now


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
        accepted = run and machine and run.complete(machine_id, machine.nickname, result, monotonic())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not accepted:
        raise HTTPException(409, "Блок уже завершён или срок аренды истёк.")


def prepare_job(request):
    if request.user_id not in app.state.users:
        raise HTTPException(404, "Пользователь не найден.")
    if request.operation == "matmul":
        if request.mode not in ("cpu", "gpu", "auto"):
            raise HTTPException(422, "Умножение матриц доступно в режимах CPU, GPU и Авто.")
        if request.size > 1024 or request.repeats > 10:
            raise HTTPException(422, "Для матриц допустим размер до 1024 × 1024 и до 10 прогонов.")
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

    gpu = app.state.gpu
    if request.mode == "gpu" and gpu is None:
        raise HTTPException(503, app.state.gpu_reason)
    workers = CPU_WORKERS.copy() if request.mode in ("auto", "cpu") else {}
    if workers and request.operation == "matmul":
        workers = {name: multiply_cpu for name in workers}
    if request.mode in ("auto", "gpu") and gpu is not None:
        workers["GPU"] = gpu.multiply if request.operation == "matmul" else gpu.add
    if request.mode == "fpga":
        if app.state.fpga is None:
            raise HTTPException(503, "Для симуляции FPGA установи Icarus Verilog.")
        workers["FPGA · симуляция"] = app.state.fpga.add
    return total, workers


def job_snapshot(job, position=None):
    return {
        **job.snapshot(queue_position=position),
        "owner_name": app.state.users[job.request.user_id].name,
    }


def restore_job(snapshot):
    job = Job(snapshot["job_id"], snapshot["total_blocks"], snapshot["counts"],
              request=JobRequest(**snapshot["parameters"]))
    for name in ("status", "worker_labels", "elapsed_ms", "cpu_time_ms", "cpu_percent", "rss_mib",
                 "peak_rss_mib", "result_preview", "verified", "error", "preparation_ms", "compute_ms", "verification_ms"):
        if name in snapshot:
            setattr(job, name, snapshot[name])
    return job


@app.get("/queue", dependencies=[Depends(require_session)])
async def queue_status():
    active = [job for job in app.state.jobs.values() if job.status in ("running", "queued")]
    return {
        "running": sum(job.status == "running" for job in active),
        "queued": sum(job.status == "queued" for job in active),
        "users": len({job.request.user_id for job in active}),
    }


@app.get("/jobs")
async def list_jobs(user_id: str | None = None, actor: Browser = LOCAL_ADMIN):
    if actor.role != "admin":
        user_id = actor.user_id
    pending = []
    finished = []
    position = 0
    for job in app.state.jobs.values():
        if job.status == "queued":
            position += 1
        if user_id is not None and job.request.user_id != user_id:
            continue
        snapshot = job_snapshot(job, position if job.status == "queued" else None)
        if job.status in ("running", "queued"):
            pending.append(snapshot)
        else:
            finished.append(snapshot)
    # Снимки в памяти содержат текущие метрики; завершённые записи читаем из БД.
    history = app.state.store.history(user_id=user_id)
    known = {row["job_id"] for row in pending + finished}
    older = [job_snapshot(restore_job(row)) for row in history if row["job_id"] not in known]
    return pending + list(reversed(finished)) + older


@app.post("/jobs", status_code=202)
async def create_job(request: JobRequest, response: Response, actor: Browser = LOCAL_ADMIN):
    if actor.role != "admin":
        request = request.model_copy(update={"user_id": actor.user_id})
    total, workers = prepare_job(request)
    jobs = app.state.jobs
    waiting = sum(job.status == "queued" for job in jobs.values())
    running = any(job.status == "running" for job in jobs.values())
    if waiting + running >= MAX_ACTIVE_JOBS or app.state.job_queue.full():
        raise HTTPException(429, "Очередь заполнена. Попробуй снова после завершения одного из заданий.")

    if len(jobs) >= MAX_SAVED_JOBS:
        finished_id = next(job_id for job_id, job in jobs.items() if job.status in ("done", "failed"))
        del jobs[finished_id]

    job = Job(uuid4().hex, total, dict.fromkeys(workers, 0), request=request, workers=workers)
    jobs[job.job_id] = job
    app.state.store.save_job(job)
    app.state.job_queue.put_nowait(job)
    response.headers["Location"] = f"/jobs/{job.job_id}"
    return job_snapshot(job, waiting + 1)


@app.post("/comparisons", status_code=202)
async def compare_modes(request: JobRequest, actor: Browser = LOCAL_ADMIN):
    """Ставит три одинаковые задачи для сравнения CPU, GPU и общей очереди."""
    if app.state.gpu is None:
        raise HTTPException(503, app.state.gpu_reason)
    user_id = request.user_id if actor.role == "admin" else actor.user_id
    requests = [request.model_copy(update={"mode": mode, "user_id": user_id})
                for mode in ("cpu", "gpu", "auto")]
    for candidate in requests:
        prepare_job(candidate)
    active = sum(job.status in ("running", "queued") for job in app.state.jobs.values())
    if active + len(requests) > MAX_ACTIVE_JOBS or app.state.job_queue.qsize() + len(requests) > MAX_SAVED_JOBS:
        raise HTTPException(429, "Для сравнения нужны три свободных места в очереди.")
    return [await create_job(candidate, Response(), actor) for candidate in requests]


def visible_job(job_id, actor):
    job = app.state.jobs.get(job_id)
    if job is None:
        rows = app.state.store.rows("SELECT snapshot FROM jobs WHERE id=?", (job_id,))
        if rows:
            job = restore_job(json.loads(rows[0]["snapshot"]))
    if job is None or (actor.role != "admin" and actor.user_id != job.request.user_id):
        raise HTTPException(404, "Задание не найдено.")
    return job


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, actor: Browser = LOCAL_ADMIN):
    job = visible_job(job_id, actor)
    if job.status == "queued":
        position = 1
        for previous in app.state.jobs.values():
            if previous is job:
                break
            if previous.status == "queued":
                position += 1
        return job_snapshot(job, position)
    return job_snapshot(job)


@app.patch("/jobs/{job_id}")
async def edit_job(job_id: str, request: JobRequest, actor: Browser = LOCAL_ADMIN):
    job = visible_job(job_id, actor)
    if job.status != "queued":
        raise HTTPException(409, "Изменить можно только задание в очереди.")
    if actor.role != "admin":
        request = request.model_copy(update={"user_id": actor.user_id})
    total, workers = prepare_job(request)
    job.request = request
    job.workers = workers
    job.total_blocks = total
    job.counts = dict.fromkeys(workers, 0)
    app.state.store.save_job(job)
    return await get_job(job_id, actor)


@app.delete("/jobs/{job_id}", status_code=204)
async def delete_job(job_id: str, actor: Browser = LOCAL_ADMIN):
    job = visible_job(job_id, actor)
    if job.status == "running":
        raise HTTPException(409, "Дождись завершения расчёта.")
    job.status = "cancelled"
    app.state.jobs.pop(job_id, None)
    app.state.store.execute("DELETE FROM jobs WHERE id=?", (job_id,))
