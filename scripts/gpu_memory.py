"""Optional Windows GPU process accounting. Never used by the launcher's RAM guard."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import threading


def accumulate(stats, line):
    fields = line.split()
    if len(fields) != 3 or any(not value.isdigit() for value in fields):
        raise ValueError("Malformed GPU Process Memory sample")
    names = ("shared_bytes", "dedicated_bytes", "committed_bytes")
    values = dict(zip(names, map(int, fields)))
    if values["committed_bytes"] <= 0:
        raise ValueError("Empty GPU process counters")
    if not stats:
        stats.update(samples=0, first=values, peak=values.copy(), interval_s=1)
    stats["samples"] += 1
    for key in values:
        stats["peak"][key] = max(stats["peak"][key], values[key])


@contextmanager
def observe(pid, stats):
    """Read fixed PowerShell counters out of process. Do not poll on the inference/guard thread."""
    command = ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(Path(__file__).with_suffix(".ps1")),
               "-ServerId", str(pid)]
    first = threading.Event()
    errors = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW) as reader:
        def drain():
            try:
                for line in reader.stdout:
                    accumulate(stats, line)
                    first.set()
            except Exception as exc:
                errors.append(exc)
            finally:
                first.set()

        observer = threading.Thread(target=drain, daemon=True)
        observer.start()
        try:
            if not first.wait(20) or errors or not stats:
                raise RuntimeError("Unable to sample GPU Process Memory. Check Get-Counter or omit --gpu-memory.")
            yield
            if not observer.is_alive() or reader.poll() is not None:
                raise RuntimeError("GPU Process Memory observer exited early")
        finally:
            if reader.poll() is None:
                reader.terminate()
            reader.wait(timeout=10)
            observer.join(5)
        if errors or observer.is_alive():
            raise RuntimeError("Incomplete GPU Process Memory samples")
