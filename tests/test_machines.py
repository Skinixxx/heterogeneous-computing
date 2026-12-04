import asyncio
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException, Request

import app as backend
from app import Job
from machines import LEASE_SECONDS, BlockResult, DistributedRun, Heartbeat


def test_expired_lease_is_reassigned_and_late_result_is_rejected():
    first = uuid4()
    second = uuid4()
    job = Job("example", 2, {})
    run = DistributedRun(job, size=6, chunk_size=4)
    original = run.claim(first, now=0)
    assert run.claim(first, now=1) == original

    replacement = run.claim(second, now=LEASE_SECONDS)
    assert (replacement["start"], replacement["end"]) == (0, 4)
    assert replacement["lease_id"] != original["lease_id"]
    stale = BlockResult(job_id="example", lease_id=original["lease_id"], values=[0, 11, 22, 33])
    assert not run.complete(first, "Ноутбук", stale, now=LEASE_SECONDS)

    current = BlockResult(job_id="example", lease_id=replacement["lease_id"], values=stale.values)
    assert run.complete(second, "Ноутбук", current, now=LEASE_SECONDS)
    assert not run.complete(second, "Ноутбук", current, now=LEASE_SECONDS)
    assert job.counts == {str(second): 1}


def test_same_nickname_and_uuid_prefix_keep_separate_counts():
    first = UUID("cafecafe-0000-4000-8000-000000000001")
    second = UUID("cafecafe-0000-4000-8000-000000000002")
    job = Job("example", 2, {})
    run = DistributedRun(job, size=5, chunk_size=3)

    for machine_id, values in ((first, [0, 11, 22]), (second, [33, 44])):
        lease = run.claim(machine_id, now=0)
        result = BlockResult(job_id="example", lease_id=lease["lease_id"], values=values)
        assert run.complete(machine_id, "Ноутбук", result, now=1)

    assert job.counts == {str(first): 1, str(second): 1}
    assert run.preview.tolist() == [0, 11, 22, 33, 44]


def test_manually_added_machine_keeps_alias_and_can_be_removed(monkeypatch):
    async def verify_machine():
        machine_id = uuid4()
        request = Request({"type": "http", "client": ("192.0.2.10", 1234)})
        signal = Heartbeat(nickname="Ник агента", os="Linux", backend="cpu")
        monkeypatch.setattr(backend, "detect_gpu", lambda: (None, None))
        monkeypatch.setattr(backend, "detect_fpga_simulator", lambda: None)
        async with backend.lifespan(backend.app):
            await backend.add_machine(backend.MachineCreate(id=machine_id, nickname="Рабочая станция"))
            assert (await backend.get_machines())["machines"][1]["online"] is False
            await backend.heartbeat(machine_id, signal, request)
            await backend.rename_machine(machine_id, backend.MachineName(nickname="Станция A"))
            await backend.heartbeat(machine_id, signal, request)
            row = (await backend.get_machines())["machines"][1]
            assert row["online"] and row["nickname"] == "Станция A" and row["ip"] == "192.0.2.10"
            await backend.delete_machine(machine_id)
            with pytest.raises(HTTPException) as removed:
                await backend.heartbeat(machine_id, signal, request)
            assert removed.value.status_code == 403
            await backend.add_machine(backend.MachineCreate(id=machine_id, nickname="Снова в списке"))
            await backend.heartbeat(machine_id, signal, request)
            assert (await backend.get_machines())["machines"][1]["nickname"] == "Снова в списке"

    asyncio.run(verify_machine())
