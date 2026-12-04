import asyncio

import pytest
from fastapi import HTTPException, Response

import app as backend


def test_jobs_accept_multiple_submissions_and_run_in_order(monkeypatch):
    async def verify_queue():
        started = asyncio.Event()
        release = asyncio.Event()
        order = []

        async def run_job(request, job, workers):
            job.status = "running"
            order.append(request.size)
            started.set()
            await release.wait()
            job.status = "done"

        monkeypatch.setattr(backend, "detect_gpu", lambda: (None, "GPU недоступен"))
        monkeypatch.setattr(backend, "run_job", run_job)
        monkeypatch.setattr(backend, "MAX_ACTIVE_JOBS", 3)

        async with backend.lifespan(backend.app):
            try:
                first = await backend.create_job(backend.JobRequest(size=1, chunk_size=1), Response())
                await asyncio.wait_for(started.wait(), timeout=1)
                second = await backend.create_job(backend.JobRequest(size=2, chunk_size=1), Response())
                third = await backend.create_job(backend.JobRequest(size=3, chunk_size=1), Response())

                assert (await backend.get_job(first["job_id"]))["status"] == "running"
                assert second["status"] == third["status"] == "queued"
                assert (await backend.get_job(second["job_id"]))["queue_position"] == 1
                assert (await backend.get_job(third["job_id"]))["queue_position"] == 2
                with pytest.raises(HTTPException) as full_queue:
                    await backend.create_job(backend.JobRequest(size=4, chunk_size=1), Response())
                assert full_queue.value.status_code == 429
            finally:
                release.set()

            await asyncio.wait_for(backend.app.state.job_queue.join(), timeout=1)
            assert order == [1, 2, 3]
            assert (await backend.get_job(third["job_id"]))["status"] == "done"

    asyncio.run(verify_queue())
