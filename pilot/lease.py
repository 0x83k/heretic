# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import signal
import subprocess
import sys
import time
from http.client import HTTPConnection


def renew(lease_id):
    connection = HTTPConnection("127.0.0.1", 8999, timeout=5)
    try:
        connection.request(
            "POST",
            "/renew",
            json.dumps({"lease_id": lease_id}),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            raise OSError(f"HTTP {response.status}")
    except OSError:
        raise SystemExit("No se pudo renovar el lease. Piloto cancelado.") from None
    finally:
        connection.close()


def stop(signum, frame):
    raise SystemExit(128 + signum)


def supervise(lease_id):
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    start = time.monotonic()
    renew(lease_id)
    worker = subprocess.Popen([sys.executable, "-m", "pilot.measure"])
    try:
        for minute in range(1, 56):
            try:
                return worker.wait(
                    timeout=max(0, start + minute * 60 - time.monotonic())
                )
            except subprocess.TimeoutExpired:
                if minute == 55:
                    raise SystemExit("Límite de 55 minutos alcanzado.")
                renew(lease_id)
    finally:
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=5)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


if __name__ == "__main__":
    sys.exit(supervise(sys.argv[1]))
