from uuid import UUID, uuid4

from app import Job
from machines import LEASE_SECONDS, BlockResult, DistributedRun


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
