import argparse
import json
import os
import platform
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

import numpy as np
import psutil

from compute import add_cpu
from gpu import detect_gpu


def load_machine_id(path):
    """Создаёт UUID один раз, чтобы адрес и ник можно было менять отдельно."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        try:
            with path.open("x", encoding="utf-8") as file:
                file.write(str(uuid4()))
        except FileExistsError:
            pass
    return UUID(path.read_text(encoding="utf-8").strip())


def run_agent(server, token, machine_id, status, add_block):
    base = f"{server.rstrip('/')}/agents/{machine_id}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    next_heartbeat = 0
    psutil.cpu_percent()

    def request(method, action, payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        outgoing = Request(f"{base}/{action}", data=body, headers=headers, method=method)
        with urlopen(outgoing, timeout=5) as response:
            return None if response.status == 204 else json.load(response)

    while True:
        try:
            now = monotonic()
            if now >= next_heartbeat:
                request("PUT", "heartbeat", {
                    **status, "cpu_percent": psutil.cpu_percent(),
                    "ram_percent": psutil.virtual_memory().percent,
                })
                next_heartbeat = now + 5

            block = request("POST", "claim")
            if block is None:
                sleep(.5)
                continue

            # Для контрольной операции обе стороны генерируют одинаковые данные по диапазону.
            a = np.arange(block["start"], block["end"], dtype=np.int32)
            result = add_block(a, a * 10)
            request("POST", "result", {
                "job_id": block["job_id"], "lease_id": block["lease_id"], "values": result.tolist(),
            })
        except HTTPError as error:
            if error.code == 409:
                next_heartbeat = 0
                sleep(.5)
                continue
            raise SystemExit(f"Сервер отклонил запрос агента (HTTP {error.code}): {error.read().decode()}") from error
        except (URLError, TimeoutError) as error:
            print(f"Связь с сервером потеряна: {error}. Повтор через 2 секунды.", flush=True)
            next_heartbeat = 0
            sleep(2)


def main():
    parser = argparse.ArgumentParser(description="Агент распределённых вычислений")
    parser.add_argument("--server", required=True, help="Адрес сервера FastAPI")
    parser.add_argument("--nickname", default=platform.node().split(".")[0][:48] or "Агент")
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--id-file", type=Path, default=Path.home() / ".heterogeneous-computing" / "machine-id")
    args = parser.parse_args()
    token = os.environ.get("HETERO_AGENT_TOKEN")
    if not token:
        parser.error("Задай HETERO_AGENT_TOKEN с тем же значением, что и на сервере.")
    if not args.nickname.strip() or len(args.nickname) > 48:
        parser.error("Ник должен содержать от 1 до 48 символов.")

    gpu = None
    if args.backend == "gpu":
        gpu, reason = detect_gpu()
        if gpu is None:
            parser.error(reason)

    machine_id = load_machine_id(args.id_file)
    print(f"Агент {args.nickname}: {machine_id} → {args.server}", flush=True)
    status = {
        "nickname": args.nickname.strip(), "backend": args.backend,
        "gpu": gpu.name if gpu is not None else None, "os": platform.system(),
    }
    try:
        run_agent(args.server, token, machine_id, status, gpu.add if gpu is not None else add_cpu)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
