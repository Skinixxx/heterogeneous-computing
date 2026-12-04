from collections import deque
from dataclasses import dataclass
from time import monotonic
from typing import Annotated, Literal
from uuid import UUID, uuid4

import numpy as np
from pydantic import BaseModel, Field


OFFLINE_AFTER = 15
LEASE_SECONDS = 10
REMOTE_BLOCK_LIMIT = 25_000


class Heartbeat(BaseModel):
    nickname: str = Field(min_length=1, max_length=48)
    os: str = Field(min_length=1, max_length=32)
    backend: Literal["cpu", "gpu"]
    gpu: str | None = Field(default=None, max_length=256)
    cpu_percent: float | None = Field(default=None, ge=0, le=100)
    ram_percent: float | None = Field(default=None, ge=0, le=100)


class BlockResult(BaseModel):
    job_id: str
    lease_id: UUID
    values: list[Annotated[int, Field(strict=True, ge=-(2**31), lt=2**31)]] = Field(
        min_length=1, max_length=REMOTE_BLOCK_LIMIT
    )


@dataclass
class Machine:
    data: Heartbeat | None = None
    ip: str | None = None
    seen_at: float | None = None
    alias: str | None = None

    @property
    def nickname(self):
        return self.alias or (self.data.nickname if self.data else "Агент")

    def online(self, now):
        return self.seen_at is not None and now - self.seen_at < OFFLINE_AFTER


@dataclass(frozen=True)
class Lease:
    """Временное право конкретного агента вернуть результат одного блока."""

    block: int
    token: UUID
    deadline: float


class DistributedRun:
    """Хранит состояние одного распределённого расчёта на сервере.

    pending содержит ещё не выданные номера блоков, а leases — по одной
    активной аренде на UUID агента. После тайм-аута блок возвращается в
    очередь и при новой выдаче получает другой токен.
    """

    def __init__(self, job, size, chunk_size):
        self.job = job
        self.size = size
        self.chunk_size = chunk_size
        self.blocks_per_pass = (size + chunk_size - 1) // chunk_size
        self.pending = deque(range(job.total_blocks))
        self.leases = {}
        self.finished = 0
        self.preview = np.empty(min(size, 10), dtype=np.int32)
        self.last_progress = monotonic()

    def expire(self, now):
        # Просроченный блок снова доступен, а старый токен больше не принимается.
        for machine_id, lease in list(self.leases.items()):
            if now >= lease.deadline:
                self.pending.appendleft(lease.block)
                del self.leases[machine_id]

    def bounds(self, block):
        # Номера блоков уникальны и для повторных прогонов, а индексы массива повторяются.
        start = (block % self.blocks_per_pass) * self.chunk_size
        return start, min(start + self.chunk_size, self.size)

    def claim(self, machine_id, now):
        """Выдаёт работу свободному агенту или повторяет его текущую выдачу."""
        self.expire(now)
        lease = self.leases.get(machine_id)
        if lease is None:
            if not self.pending:
                return None
            lease = Lease(self.pending.popleft(), uuid4(), now + LEASE_SECONDS)
            self.leases[machine_id] = lease
        start, end = self.bounds(lease.block)
        return {"job_id": self.job.job_id, "lease_id": lease.token, "start": start, "end": end}

    def complete(self, machine_id, nickname, result, now):
        """Проверяет токен и результат. Блок учитывается только после обеих проверок."""
        self.expire(now)
        lease = self.leases.get(machine_id)
        if lease is None or result.job_id != self.job.job_id or result.lease_id != lease.token:
            return False
        start, end = self.bounds(lease.block)
        expected = np.arange(start, end, dtype=np.int32) * 11
        if len(result.values) != len(expected) or not np.array_equal(expected, result.values):
            raise ValueError("Результат блока отличается от эталона.")
        # В интерфейсе нужны только первые десять чисел, остальной результат уже проверен.
        if start < len(self.preview):
            stop = min(end, len(self.preview))
            self.preview[start:stop] = result.values[:stop - start]
        del self.leases[machine_id]
        # Счётчик привязан к полному UUID, поэтому одинаковые или изменённые ники его не смешивают.
        self.job.block_done(str(machine_id), f"{nickname} · {str(machine_id)[:8]}")
        self.finished += 1
        self.last_progress = now
        return True
