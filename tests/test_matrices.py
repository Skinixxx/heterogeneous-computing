import asyncio

import numpy as np
import pytest
from fastapi import HTTPException, Response

import app as backend
from compute import matrix_inputs, multiply_cpu
from scheduler import add_in_parallel


@pytest.mark.parametrize("rows", [1, 3, 10])
def test_matrix_blocks_match_full_product_with_short_last_block(rows):
    a = np.arange(rows * 4, dtype=np.int32).reshape(rows, 4)
    b = np.arange(20, dtype=np.int32).reshape(4, 5)
    result, counts = add_in_parallel(
        a, b, 2, workers={"CPU": multiply_cpu}, operation="matmul"
    )
    np.testing.assert_array_equal(result, a @ b)
    assert counts == {"CPU": (rows + 1) // 2}


def test_comparison_is_validated_before_any_job_is_queued(monkeypatch):
    class TestGpu:
        multiply = staticmethod(multiply_cpu)
        add = staticmethod(np.add)

    async def verify():
        monkeypatch.setattr(backend, "detect_gpu", lambda: (TestGpu(), None))
        monkeypatch.setattr(backend, "detect_fpga_simulator", lambda: None)
        async with backend.lifespan(backend.app):
            with pytest.raises(HTTPException) as invalid:
                await backend.compare_modes(backend.JobRequest(
                    size=1025, chunk_size=4, operation="matmul"
                ))
            assert invalid.value.status_code == 422
            assert backend.app.state.jobs == {}
            rows = await backend.compare_modes(backend.JobRequest(
                size=7, chunk_size=3, operation="matmul"
            ))
            await asyncio.wait_for(backend.app.state.job_queue.join(), timeout=3)
            a, b = matrix_inputs(7)
            for row in rows:
                job = await backend.get_job(row["job_id"])
                assert job["status"] == "done" and job["verified"]
                assert job["result_preview"] == (a @ b).ravel()[:10].tolist()
                assert job["processed_blocks"] == 3
                assert job["compute_ms"] > 0
                assert job["verification_ms"] >= 0
            with pytest.raises(HTTPException):
                await backend.create_job(backend.JobRequest(
                    size=7, chunk_size=3, mode="fpga", operation="matmul"
                ), Response())

    asyncio.run(verify())
