import logging
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


RTL = Path(__file__).with_name("rtl")
logger = logging.getLogger(__name__)


class FpgaSimulator:
    """Собирает RTL-модель один раз и запускает её для каждого блока."""

    name = "Icarus Verilog · симуляция RTL"

    def __init__(self, compiler, runtime):
        self.directory = TemporaryDirectory(prefix="hetero-rtl-")
        self.runtime = runtime
        self.model = Path(self.directory.name) / "add32.vvp"
        subprocess.run(
            [compiler, "-g2012", "-s", "add32_tb", "-o", str(self.model),
             str(RTL / "add32.sv"), str(RTL / "add32_tb.sv")],
            check=True, capture_output=True, timeout=15,
        )

    def add(self, a, b):
        # Передаём битовые представления int32 в RTL-модель и считываем выход регистра.
        stdin = "".join(f"{left:08x} {right:08x}\n" for left, right in zip(a.view(np.uint32), b.view(np.uint32)))
        completed = subprocess.run(
            [self.runtime, str(self.model)], input=stdin, text=True,
            check=True, capture_output=True, timeout=15,
        )
        values = np.array([int(line, 16) for line in completed.stdout.splitlines()], dtype=np.uint32)
        if values.shape != a.shape:
            raise ValueError("Симулятор вернул неверное число элементов.")
        return values.view(np.int32)


def detect_fpga_simulator():
    compiler = shutil.which("iverilog")
    runtime = shutil.which("vvp")
    if compiler is None or runtime is None:
        return None
    try:
        simulator = FpgaSimulator(compiler, runtime)
        probe = np.array([2**31 - 1, -3, 10], dtype=np.int32)
        if np.array_equal(simulator.add(probe, probe), probe + probe):
            return simulator
    except (OSError, ValueError, subprocess.SubprocessError):
        logger.warning("Не удалось запустить контрольный расчёт RTL.", exc_info=True)
    return None
