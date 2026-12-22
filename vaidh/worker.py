"""Worker process. Reads jobs from stdin, writes hooks and results to stdout, logs to stderr."""
import json
import sys
import threading
import traceback

from .store import Store


def main():
    db, settings = sys.argv[1], json.loads(sys.argv[2])
    out, lock = sys.stdout, threading.Lock()
    sys.stdout = sys.stderr  # a stray print must not corrupt the protocol
    store = Store(db)

    def send(d):
        out.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
        out.flush()

    def hook(event, **info):
        with lock:
            send({"hook": event, **info})
            return json.loads(sys.stdin.readline() or "{}")

    from .jobs import run_job
    for line in sys.stdin:
        job = json.loads(line)
        try:
            send({"result": run_job(store, settings, hook, job)})
        except Exception as e:
            traceback.print_exc()
            store.log("job_error", error=f"{type(e).__name__}: {e}")
            send({"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()
