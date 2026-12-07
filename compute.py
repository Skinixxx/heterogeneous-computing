import numpy as np


def add_cpu(a, b):
    return a + b


def matrix_inputs(size):
    """Готовит одинаковые целочисленные матрицы для всех исполнителей."""
    indices = np.arange(size * size, dtype=np.int32).reshape(size, size)
    return indices % 7, indices % 5


def multiply_cpu(a, b):
    return a @ b


def verify_result(a, b, result):
    """Сравнивает результат с суммой массивов, вычисленной целиком на CPU."""
    return np.array_equal(add_cpu(a, b), result)
