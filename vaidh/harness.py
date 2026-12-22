"""Supervisor: owns the event script and the worker process.

The worker is a real child process that reads one JSON job per line. While a job
runs, the worker can call back at three moments (a task finished, just before a
write, just after a fault). The supervisor may then deliver new documents, arm a
fault, or kill the process. The event position lives here, outside the worker,
so it survives a restart and the worker never sees what is coming.
"""
import json
import os
import subprocess
import sys

from . import config
from .store import Store


class WorkerKilled(RuntimeError):
    pass


class Supervisor:
    def __init__(self, db, settings):
        self.db, self.settings = str(db), dict(settings)
        self.store = Store(db)
        self.proc, self.restarts, self.on_hook = None, 0, lambda hook: {}
        self.kill_requested = False

    def start(self):
        env = {**os.environ, "PYTHONPATH": str(config.ROOT)}
        self.proc = subprocess.Popen([sys.executable, "-m", "vaidh.worker", self.db, json.dumps(self.settings)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=config.ROOT)
        self.store.log("worker_started", worker_pid=self.proc.pid)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def kill(self, reason):
        """SIGKILL: no clean-up code runs in the worker."""
        pid = self.proc.pid
        self.proc.kill()
        self.proc.wait()
        self.proc = None
        self.restarts += 1
        self.store.log("worker_killed", worker_pid=pid, reason=reason)

    def job(self, **job):
        """Run one job to completion, answering hooks on the way. Raises WorkerKilled if we killed it."""
        if self.proc is None:
            self.start()
        self._send(job)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                code = self.proc.wait()
                self.proc = None
                raise RuntimeError(f"worker exited unexpectedly with code {code}")
            msg = json.loads(line)
            if "hook" in msg:
                reply = self.on_hook(msg) or {}
                if self.kill_requested:
                    self.kill_requested = False
                    self.kill(msg["hook"])
                    raise WorkerKilled(msg["hook"])
                self._send(reply)
            elif "error" in msg:
                raise RuntimeError(msg["error"])
            else:
                return msg["result"]

    def _send(self, d):
        self.proc.stdin.write(json.dumps(d) + "\n")
        self.proc.stdin.flush()
