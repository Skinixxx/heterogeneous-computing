import numpy as np
import pytest

from compute import verify_result
from scheduler import add_in_chunks, add_in_parallel, make_chunks


@pytest.mark.parametrize(
    ("size", "chunk_size", "expected"),
    [
        (10, 4, [(0, 4), (4, 8), (8, 10)]),
        (8, 4, [(0, 4), (4, 8)]),
        (3, 5, [(0, 3)]),
        (0, 4, []),
    ],
)
def test_make_chunks(size, chunk_size, expected):
    assert make_chunks(size, chunk_size) == expected


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_make_chunks_rejects_nonpositive_chunk_size(chunk_size):
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        make_chunks(10, chunk_size)


def test_add_in_chunks_matches_cpu_with_short_last_block():
    a = np.array([1, -2, 3, 4, 5], dtype=np.int32)
    b = np.array([10, 20, -30, 40, 50], dtype=np.int32)

    result = add_in_chunks(a, b, chunk_size=2)

    np.testing.assert_array_equal(result, [11, 18, -27, 44, 55])
    assert result.dtype == np.int32
    assert verify_result(a, b, result)


def test_add_in_chunks_accepts_empty_arrays():
    empty = np.array([], dtype=np.int32)

    result = add_in_chunks(empty, empty, chunk_size=2)

    assert result.shape == (0,)
    assert verify_result(empty, empty, result)


def test_add_in_chunks_rejects_different_lengths():
    with pytest.raises(ValueError, match="same length"):
        add_in_chunks(np.array([1, 2]), np.array([3]), chunk_size=2)


@pytest.mark.parametrize(("size", "chunk_size", "block_count"), [(10, 4, 3), (0, 4, 0)])
def test_add_in_parallel_returns_correct_result_and_counts(size, chunk_size, block_count):
    a = np.arange(size)
    b = a * 10

    result, counts = add_in_parallel(a, b, chunk_size)

    assert verify_result(a, b, result)
    assert counts.keys() == {"CPU-1", "CPU-2"}
    assert sum(counts.values()) == block_count


def test_add_in_parallel_preserves_fractional_values():
    a = np.array([1, 2, 3], dtype=np.int32)
    b = np.array([0.5, 1.25, 2.75])

    result, _ = add_in_parallel(a, b, chunk_size=2)

    np.testing.assert_array_equal(result, [1.5, 3.25, 5.75])
    assert result.dtype == np.result_type(a, b)


def test_add_in_parallel_calls_supplied_worker_for_each_block():
    a = np.arange(10, dtype=np.int32)
    b = a * 10
    sizes = []
    completed = []

    def add_block(left, right):
        sizes.append(len(left))
        return left + right

    result, counts = add_in_parallel(
        a, b, chunk_size=4, workers={"GPU": add_block}, on_block_done=completed.append
    )

    assert verify_result(a, b, result)
    assert sizes == [4, 4, 2]
    assert counts == {"GPU": 3}
    assert completed == ["GPU"] * 3


@pytest.mark.parametrize("wrong_result", [[4, 7], [4], [[4, 6]]])
def test_verify_result_rejects_wrong_values_or_shape(wrong_result):
    a = np.array([1, 2])
    b = np.array([3, 4])

    assert not verify_result(a, b, np.array(wrong_result))
