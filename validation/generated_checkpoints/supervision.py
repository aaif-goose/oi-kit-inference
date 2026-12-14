"""Cooperative cancellation for native validation processes and their ranks."""
from contextlib import contextmanager
import os
import signal
import subprocess
import tempfile
import time


class Supervisor:
    def __init__(self):
        self.signal = None

    def _cancel(self, signum, frame):
        # Never unwind between spawning a launcher and taking ownership of it.
        self.signal = signum

    def check(self):
        if self.signal is not None:
            raise SystemExit(128 + self.signal)

    @contextmanager
    def listen(self):
        previous = {sig: signal.signal(sig, self._cancel)
                    for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            yield
            self.check()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    @contextmanager
    def launch(self, command, **options):
        self.check()
        process = subprocess.Popen(command, start_new_session=True, **options)
        try:
            yield process
        finally:
            # A launcher can exit before its ranks, even on an ordinary failure.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def run(self, command, *, timeout, cwd=None, check=True):
        # A file keeps stdout distinct from diagnostics without a full pipe
        # blocking the launcher while we poll for cancellation.
        with self.listen(), tempfile.TemporaryFile() as output:
            with self.launch(command, cwd=cwd, stdout=output) as process:
                status = self.wait(process, timeout)
            output.seek(0)
            result = subprocess.CompletedProcess(command, status, output.read().decode())
        if check:
            result.check_returncode()
        return result

    def wait(self, process, timeout):
        deadline = time.monotonic() + timeout
        while True:
            self.check()
            remaining = deadline - time.monotonic()
            try:
                return process.wait(timeout=max(0, min(remaining, 0.25)))
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(process.args, timeout) from None
