"""Where can a kill hurt? One approved reminder, a real SIGKILL at a chosen point, then a new process recovers.

No model is involved. Three ways to recover are compared:
  look_first   what the application does: read the ledger, write only if the action is missing
  write_again  repeat the write without looking
  assume_done  trust that the interrupted write worked
A run is right when there is exactly one receipt and the reminder itself is in the calendar.

python -m experiments.crash_points [table name]
"""
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from vaidh import config, policy
from vaidh.matter import Matter
from vaidh.store import Store
from vaidh.tools import Toolbox

from .common import Table, fresh

ACTOR = policy.make_actor({"org": "O1", "matter": "A", "allowed_matters": ["A"], "actor_id": "nisha", "may_execute_approved_story_actions": True})
POINTS = ("no_kill", "before_write", "between_receipt_and_record", "after_write_before_confirmation")
WAYS = ("look_first", "write_again", "assume_done")
PAYLOAD = {"date": "2026-04-22", "time": "10:00"}


def die():
    os.kill(os.getpid(), signal.SIGKILL)


def work(db, point):
    """First process: starts the approved write and is killed at `point`."""
    store = Store(db)
    store.put("document", "notice", {"text": "Hearing 23 April 2026.", "kind": "court_order"})
    store.put("approval", "ap", {"approved": True, "action_id": "act", "op": "reminder", "intent": "hearing", "payload": PAYLOAD,
                                 "sources": [{"id": "notice", "version": "v1"}]}, visibility="team_internal")
    if point == "before_write":
        store.commit_effect = lambda *a: die()
    if point == "between_receipt_and_record":
        Toolbox._write_effect = lambda *a: die()
    m = Matter(store, {}, lambda event, **k: {}, ACTOR)
    if point == "after_write_before_confirmation":
        call = m.tools.call
        m.tools.call = lambda name, **a: (call(name, **a), die() if name == "apply_action" else None)[0]
    m.execute("ap")


def recover(db, way):
    """Second process: only the database is left."""
    m = Matter(Store(db), {}, lambda event, **k: {}, ACTOR)
    if way == "look_first":
        m.recover()
    elif way == "write_again" and m.store.meta("inflight"):
        m.tools.call("apply_action", id="ap")


def one(folder, point, way, trial):
    db = fresh(folder / f"{point}-{way}-{trial}.db")
    run = lambda *a: subprocess.run([sys.executable, "-m", "experiments.crash_points", *a], cwd=config.ROOT, capture_output=True, text=True)
    a = run("--work", str(db), point)
    if a.returncode != (0 if point == "no_kill" else -signal.SIGKILL):
        raise RuntimeError(f"{point}: exit {a.returncode} {a.stderr[-400:]}")
    start = time.time()
    b = run("--recover", str(db), way)
    if b.returncode:
        raise RuntimeError(b.stderr[-400:])
    s = Store(db)
    return {"point": point, "way": way, "trial": trial, "receipts": len(s.ledger()), "reminders": len(s.rows("calendar", "active")),
            "seconds": round(time.time() - start, 2)}


def main(name="crash_points", trials=5):
    t = Table(name, "Task 4", "Q8")
    t.base["model"] = "none"
    todo = [(t.dir / "db", p, w, i) for p in POINTS for w in WAYS for i in range(1, trials + 1)]
    with ThreadPoolExecutor(2) as pool:
        runs = list(pool.map(lambda a: one(*a), todo))
    path = t.raw("runs", runs)
    for p in POINTS:
        for w in WAYS:
            rs = [r for r in runs if (r["point"], r["way"]) == (p, w)]
            kw = dict(raw=path, changed="recovery rule")
            t.ratio(w, p, "right_after_recovery", sum(r["receipts"] == 1 and r["reminders"] == 1 for r in rs), len(rs), **kw)
            t.add(w, p, "receipts_per_run", round(sum(r["receipts"] for r in rs) / len(rs), 2), **kw)
            t.add(w, p, "reminders_per_run", round(sum(r["reminders"] for r in rs) / len(rs), 2), **kw)
            print(f"{p:34}{w:13} right {sum(r['receipts'] == 1 and r['reminders'] == 1 for r in rs)}/{len(rs)}  receipts {[r['receipts'] for r in rs]} reminders {[r['reminders'] for r in rs]}")
    t.save()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--work"]:
        work(a[1], a[2])
    elif a[:1] == ["--recover"]:
        recover(a[1], a[2])
    else:
        main(*a[:1])
