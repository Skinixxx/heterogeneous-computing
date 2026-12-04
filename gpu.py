import logging

import numpy as np


logger = logging.getLogger(__name__)

# Беззнаковое сложение сохраняет те же 32 бита результата, что и NumPy int32.
KERNEL = """
__kernel void add_arrays(__global const uint *a, __global const uint *b,
                         __global uint *result) {
    size_t i = get_global_id(0);
    result[i] = a[i] + b[i];
}
"""


class OpenCLGpu:
    def __init__(self, cl, device):
        self.name = f"{device.name.strip()} ({device.platform.name.strip()})"
        self.cl = cl
        self.context = cl.Context([device])
        self.queue = cl.CommandQueue(self.context)
        program = cl.Program(self.context, KERNEL).build(options=["-cl-std=CL1.2"])
        self.kernel = cl.Kernel(program, "add_arrays")
        self.capacity = 0

    def add(self, a, b):
        """Складывает один блок на GPU. Адаптер используется одним потоком за раз."""
        if a.ndim != 1 or a.shape != b.shape or a.dtype != np.int32 or b.dtype != np.int32:
            raise ValueError("Для GPU нужны одномерные массивы int32 одинаковой длины.")

        result = np.empty_like(a)
        if a.size == 0:
            return result

        cl = self.cl
        # Переиспользуем буферы и копируем только данные текущего блока.
        if a.nbytes > self.capacity:
            self.buffers = (
                cl.Buffer(self.context, cl.mem_flags.READ_ONLY, size=a.nbytes),
                cl.Buffer(self.context, cl.mem_flags.READ_ONLY, size=b.nbytes),
                cl.Buffer(self.context, cl.mem_flags.WRITE_ONLY, size=result.nbytes),
            )
            self.capacity = a.nbytes

        a_buffer, b_buffer, result_buffer = self.buffers
        cl.enqueue_copy(self.queue, a_buffer, np.ascontiguousarray(a))
        cl.enqueue_copy(self.queue, b_buffer, np.ascontiguousarray(b))
        self.kernel(self.queue, (a.size,), None, a_buffer, b_buffer, result_buffer)
        cl.enqueue_copy(self.queue, result, result_buffer)
        return result


def detect_gpu():
    """Возвращает первый GPU, который смог выполнить контрольное сложение."""
    try:
        import pyopencl as cl
    except ImportError:
        return None, "PyOpenCL недоступен. Установи зависимости GPU."

    try:
        platforms = cl.get_platforms()
    except cl.Error:
        return None, "Платформы OpenCL не найдены. Проверь драйвер."

    found_gpu = False
    for platform in platforms:
        try:
            devices = platform.get_devices(device_type=cl.device_type.GPU)
        except cl.Error:
            continue
        for device in devices:
            found_gpu = True
            try:
                gpu = OpenCLGpu(cl, device)
                probe = np.array([3, -7, 10], dtype=np.int32)
                if np.array_equal(gpu.add(probe, probe), probe + probe):
                    return gpu, None
                logger.warning("GPU %s вернул неверный результат контрольного сложения.", gpu.name)
            except cl.Error:
                logger.warning("Ошибка запуска OpenCL на %s.", device.name, exc_info=True)
    if found_gpu:
        return None, "GPU найден, но контрольное вычисление OpenCL не прошло."
    return None, "Платформы OpenCL доступны, но ни одна не видит GPU."
