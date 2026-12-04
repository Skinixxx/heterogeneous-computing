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
                owner = await backend.add_user(backend.UserProfile(name="Ирина"))
                edited = await backend.edit_job(
                    second["job_id"], backend.JobRequest(size=5, chunk_size=2, user_id=owner["id"])
                )
                assert edited["owner_name"] == "Ирина"
                assert edited["queue_position"] == 1
                assert edited["total_blocks"] == 3
                assert (await backend.get_user(owner["id"]))["active_jobs"] == 1
                assert [row["job_id"] for row in await backend.list_jobs(owner["id"])] == [second["job_id"]]
                with pytest.raises(HTTPException) as running:
                    await backend.delete_job(first["job_id"])
                assert running.value.status_code == 409
                with pytest.raises(HTTPException) as full_queue:
                    await backend.create_job(backend.JobRequest(size=4, chunk_size=1), Response())
                assert full_queue.value.status_code == 429
                await backend.delete_job(third["job_id"])
            finally:
                release.set()

            await asyncio.wait_for(backend.app.state.job_queue.join(), timeout=1)
            assert order == [1, 5]
            assert (await backend.get_job(second["job_id"]))["status"] == "done"
            await backend.rename_user(owner["id"], backend.UserProfile(name="Ирина П."))
            assert (await backend.get_job(second["job_id"]))["owner_name"] == "Ирина П."
            with pytest.raises(HTTPException) as has_history:
                await backend.delete_user(owner["id"])
            assert has_history.value.status_code == 409
            await backend.delete_job(second["job_id"])
            await backend.delete_user(owner["id"])
            assert [profile["id"] for profile in await backend.get_users()] == [backend.DEFAULT_USER]

    asyncio.run(verify_queue())
