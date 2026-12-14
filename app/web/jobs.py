"""One background job at a time (analysis or generation), with a log, progress and stop.

The GPU can only do one thing at a time on this machine, so jobs are not run in parallel;
a second request while one is running is refused rather than queued.
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque


class JobRunner:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.state = {"id": 0, "kind": None, "status": "idle", "started": None,
                      "finished": None, "done": 0, "total": 0, "result": None, "error": None}
        self.log_lines: deque[str] = deque(maxlen=400)
        self._stop = threading.Event()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, kind: str, fn) -> int:
        """fn(log, should_stop, progress) -> result (json-able)."""
        with self.lock:
            if self.busy:
                raise RuntimeError(f"A {self.state['kind']} job is already running")
            self._stop.clear()
            self.log_lines.clear()
            self.state.update(id=self.state["id"] + 1, kind=kind, status="running",
                              started=time.time(), finished=None, done=0, total=0,
                              result=None, error=None)
            self.thread = threading.Thread(target=self._run, args=(fn,), daemon=True)
            self.thread.start()
            return self.state["id"]

    def _run(self, fn):
        try:
            result = fn(self.log, self._stop.is_set, self.progress)
            self.state.update(status="stopped" if self._stop.is_set() else "finished",
                              result=result)
        except Exception as e:
            self.log(f"ERROR: {type(e).__name__}: {e}")
            self.log(traceback.format_exc(limit=3))
            self.state.update(status="failed", error=f"{type(e).__name__}: {e}")
        finally:
            self.state["finished"] = time.time()

    def log(self, msg: str) -> None:
        for line in str(msg).splitlines():
            self.log_lines.append(f"{time.strftime('%H:%M:%S')}  {line}")

    def progress(self, done: int, total: int) -> None:
        self.state.update(done=done, total=total)

    def stop(self) -> None:
        self._stop.set()
        self.log("Stop requested - finishing the current item...")

    def snapshot(self) -> dict:
        return {**self.state, "busy": self.busy, "log": list(self.log_lines)[-200:]}
