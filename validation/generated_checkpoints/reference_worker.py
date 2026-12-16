"""Amortize CPU runtime imports across a bounded batch of compact fixtures.

The launcher lends one local socket to one native recipe at a time. Only paths to
that probe's private request and response files cross it. There is no listener,
network address, tensor cache or reuse of publisher models between requests.
"""

import io
import json
import socket
import sys
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path


@contextmanager
def worker(supervisor, env):
    entry = Path(__file__).with_name("publisher.py")
    client, server = socket.socketpair()
    with client, server:
        fd = server.fileno()
        with supervisor.launch(
            [sys.executable, entry, "--worker", str(fd)], env=env, pass_fds=(fd,)
        ) as process:
            server.close()
            try:
                yield client.fileno()
            finally:
                # A failed import can leave a zombie before the first relay.
                # Reap it before process-group teardown. Darwin can reject a
                # signal to a group that contains only the exited worker.
                process.poll()


def relay(fd, paths):
    with socket.socket(fileno=fd) as channel:
        channel.sendall(json.dumps(paths).encode() + b"\n")
        with channel.makefile("rb") as response:
            line = response.readline()
        if not line:
            raise RuntimeError("publisher worker terminated without a response")
        status, diagnostics = json.loads(line)
        print(diagnostics, file=sys.stderr, end="")
        return status


def serve(fd, evaluate):
    with socket.socket(fileno=fd) as channel, channel.makefile("rb") as requests:
        with io.StringIO() as log, redirect_stdout(log), redirect_stderr(log):
            for line in requests:
                log.seek(0)
                log.truncate()
                try:
                    status = evaluate(*json.loads(line))
                except Exception:
                    traceback.print_exc()
                    status = 1
                reply = json.dumps([status, log.getvalue()]).encode() + b"\n"
                channel.sendall(reply)
