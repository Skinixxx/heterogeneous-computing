"""Сохраняет повторные измерения через обычный HTTP API платформы."""

import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime, timezone
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.request import HTTPCookieProcessor, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 10:
        parser.error("--rounds должен быть от 1 до 10")
    opener = build_opener(HTTPCookieProcessor(CookieJar()))

    def request(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        outgoing = Request(args.server.rstrip("/") + path, data=body,
                           headers={"Content-Type": "application/json"})
        with opener.open(outgoing, timeout=10) as response:
            return json.load(response)

    if os.environ.get("HETERO_ADMIN_TOKEN"):
        request("/session/admin", {"token": os.environ["HETERO_ADMIN_TOKEN"]})
    devices = request("/devices")
    if not devices["gpu"]:
        parser.error("Для серии сравнения требуется доступный GPU.")

    def compare(size):
        jobs = request("/comparisons", {
            "size": size, "chunk_size": 32, "repeats": 3, "operation": "matmul"
        })
        result = []
        for job in jobs:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                snapshot = request("/jobs/" + job["job_id"])
                if snapshot["status"] in ("done", "failed"):
                    break
                time.sleep(.05)
            else:
                raise RuntimeError("Превышено время ожидания сравнения")
            if snapshot["status"] != "done" or not snapshot["verified"]:
                raise RuntimeError("Вычисление не прошло контроль результата")
            result.append(snapshot)
        return result

    # Прогрев создаёт контекст и выполняет все три пути до измеряемой серии.
    compare(64)
    results = []
    for size in (64, 128, 256, 512):
        samples = [compare(size) for _ in range(args.rounds)]
        for index, mode in enumerate(("cpu", "gpu", "auto")):
            runs = [sample[index] for sample in samples]
            durations = [run["compute_ms"] for run in runs]
            results.append({
                "size": size, "mode": mode, "chunk_rows": 32, "repeats": 3,
                "median_ms": statistics.median(durations),
                "min_ms": min(durations), "max_ms": max(durations), "runs": runs,
            })
        print(f"N={size}: измерены CPU, GPU и Авто", flush=True)
    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "measurement_client": platform.platform(),
        "devices": devices,
        "rounds": args.rounds, "warmup": "64 × 64, три режима, три прогона",
        "scope": "Подготовленные матрицы, все блоки и копирование GPU. Проверка эталона отдельно.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
