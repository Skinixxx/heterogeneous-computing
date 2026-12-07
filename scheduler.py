from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

import numpy as np

from compute import add_cpu
from utils import Utils


CPU_WORKERS = {"CPU-1": add_cpu, "CPU-2": add_cpu}


def make_chunks(size, chunk_size):
    """Разбивает массив на диапазоны: начало включено, конец исключён."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return list(Utils._make_pairs(size, chunk_size))


def add_in_chunks(a, b, chunk_size):
    """Складывает два одномерных массива по блокам на CPU."""
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("a and b must be one-dimensional arrays of the same length")

    chunks = make_chunks(len(a), chunk_size)
    result = np.empty(a.shape, dtype=np.result_type(a, b))
    for start, end in chunks:
        # Записываем сумму блока на те же позиции, что и во входных массивах.
        result[start:end] = add_cpu(a[start:end], b[start:end])
    return result


def add_in_parallel(a, b, chunk_size, *, workers=None, on_block_done=None, operation="add"):
    """Обрабатывает независимые блоки сложения или строки матричного произведения."""
    if operation not in ("add", "matmul"):
        raise ValueError("Неизвестная операция")
    if operation == "matmul" and (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]):
        raise ValueError("Несовместимые размеры матриц")
    if operation == "add" and a.shape != b.shape:
        raise ValueError("Массивы должны иметь одинаковую форму")
    if operation == "matmul" and workers is None:
        raise ValueError("Для умножения укажи исполнителей")
    if workers is None:
        workers = CPU_WORKERS
    if not workers:
        raise ValueError("Нужен хотя бы один исполнитель")

    chunks = make_chunks(len(a), chunk_size)
    chunk_queue = Queue()
    for chunk in chunks:
        chunk_queue.put(chunk)
    shape = (a.shape[0], b.shape[1]) if operation == "matmul" else a.shape
    result = np.empty(shape, dtype=np.result_type(a, b))

    def worker(name, add_block):
        processed = 0
        while True:
            try:
                start, end = chunk_queue.get_nowait()
            except Empty:
                break

            # В матричном режиме блок содержит строки A, а матрица B нужна целиком.
            right = b if operation == "matmul" else b[start:end]
            result[start:end] = add_block(a[start:end], right)
            processed += 1
            if on_block_done is not None:
                on_block_done(name)
        return name, processed

    with ThreadPoolExecutor(max_workers=len(workers)) as executor:
        futures = [
            executor.submit(worker, name, add_block)
            for name, add_block in workers.items()
        ]
        counts = dict(future.result() for future in futures)

    return result, counts
