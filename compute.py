import numpy as np


def add_cpu(a, b):
    return a + b


def verify_result(a, b, result):
    """Сравнивает результат с суммой массивов, вычисленной целиком на CPU."""
    return np.array_equal(add_cpu(a, b), result)
