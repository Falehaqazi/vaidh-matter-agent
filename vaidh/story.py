"""Replays a staged matter (the supplied story or a custom one in the same format).

The event cursor, future documents and faults stay in this process. The worker
receives a document only when its event is due. Each step saves a snapshot.
"""
import json
import shutil
import time
from pathlib import Path

from . import config
from .harness import Supervisor, WorkerKilled
from .store import Store


def kind_of(d):
    if d.get("kind"):
        return d["kind"]
    p = d.get("path", "")
    return "transcript" if "meeting" in p else "note" if "note" in p else "pleading"


class Story:
    def __init__(self, db, folder=None, mode="proactive", **settings):
        self.dir = Path(folder or config.DATA / "story")
        load = lambda n: [json.loads(l) for l in (self.dir / n).read_text().splitlines() if l.strip()]
        self.requests = {r["request_id"]: r for r in load("requests.jsonl")}
        self.events = sorted(load("events.jsonl"), key=lambda e: e["sequence"])
        self.library = {(d["document_id"], d["version"]): d for d in load("documents.jsonl")}
        self.windows = {w["event_id"] for w in json.loads((self.dir / "evaluation_windows.json").read_text())["windows"]}
        self.mode, self.log, self.fault, self.write_result = mode, [], None, None
        fresh = not Path(db).exists()
        self.sup = Supervisor(db, {"max_model_calls": 20, "max_tool_calls": 40, **settings})
        self.sup.on_hook = self.hook
        self.store = self.sup.store
        if fresh:
            self.seed()
        self.actor = self.store.meta("last_actor")

    def seed(self):
        w = json.loads((self.dir / "initial_workspace.json").read_text())
        people = json.loads((self.dir / "characters.json").read_text())
        s = self.store
        s.set_meta("people", people["characters"])
        s.set_meta("matter_names", people.get("matter_names", {"A": ["Aster", "Horizon"], "B": ["Malabar", "Coastal"]}))
        s.set_meta("clock", w["clock"])
        s.set_meta("last_actor", w["active_actor_id"])
        for d in w["documents"]:
            self.deliver(d)
        scope = lambda r: dict(org=r["org"], matter=r["matter"], visibility=r["visibility"])
        for kind, key, rows in (("task", "task_id", w["tasks"]), ("calendar", "event_id", w["calendar"]), ("artifact", "artifact_id", w["artifact_records"])):
            for r in rows:
                s.put(kind, r[key], {k: v for k, v in r.items() if k not in ("org", "matter", "visibility", key)}, **scope(r))
        for r in w["memory_records"]:
            s.put("memory", r["memory_id"], {"value": r["text"], "source": r["source"]}, **scope(r))
        s.set_meta("cursor", 0)

    def deliver(self, d):
        r = self.library[(d["document_id"], d["version"])]
        self.store.put("document", r["document_id"], {"text": r["text"], "kind": kind_of(r)}, version=r["version"],
                       org=r["org"], matter=r["matter"], visibility=r["visibility"])
        self.store.log("document_added", id=f"{r['document_id']}:{r['version']}")
        return f"{r['document_id']}:{r['version']}"

    # -- event script -------------------------------------------------------------
    @property
    def cursor(self):
        return self.store.meta("cursor", 0)

    def next(self):
        return self.events[self.cursor] if self.cursor < len(self.events) else None

    def advance(self, e):
        self.store.set_meta("cursor", self.cursor + 1)
        self.store.set_meta("clock", e["logical_time"])
        self.store.log("event", id=e["event_id"], event=e["type"], clock=e["logical_time"])

    def matches(self, e, h):
        t = e["trigger"]
        return (h["hook"] == t["type"] or (h["hook"], t["type"]) == ("before_write", "before_tool_write")) and \
            t.get("intent_id") in (None, h.get("intent")) and t.get("source_version") in (None, *h.get("versions", []))

    def hook(self, h):
        """Called while the worker waits: just before a write, or just after a fault."""
        e, out = self.next(), {}
        if h["hook"] == "after_fault":
            if e and e["type"] == "worker_restart":
                self.advance(e)
                self.sup.kill_requested = True
            return out
        if e and self.matches(e, h):
            self.advance(e)
            if e["type"] == "add_documents":
                self.pending = {"event": e, "docs": [self.deliver(d) for d in e["documents"]]}
                out["changed"] = True
            elif e["type"] == "tool_fault":
                out["fault"] = e["mode"]
        return out

    def job(self, **j):
        t, u = time.time(), self.store.usage()
        killed = False
        try:
            r = self.sup.job(**j, clock=self.store.meta("clock"))
        except WorkerKilled:
            r, killed = {"reply": None, "killed": True, "capabilities": []}, True
        v = self.store.usage()
        rec = {"job": j["job"], "id": j.get("request", {}).get("request_id") or j.get("window"), "actor": j["actor_id"], "clock": self.store.meta("clock"),
               "seconds": round(time.time() - t, 1), **{k: round(v[k] - u[k], 2) for k in u}, "killed": killed, "result": r}
        self.log.append(rec)
        self.store.log("job_done", job=rec["job"], id=rec["id"], seconds=rec["seconds"])
        return r

    def send(self, request_id):
        req = self.requests[request_id]
        self.store.set_meta("last_actor", req["actor_id"])
        r = self.job(job="story_request", actor_id=req["actor_id"], request=req)
        self.after(req, r)
        return r

    def after(self, req, r):
        """A document that arrived during a write is observed first, then its accompanying message is handled."""
        p, self.pending = getattr(self, "pending", None), None
        if p:
            self.window(p["event"], p["docs"])
            if p["event"].get("accompanying_request_id"):
                self.send(p["event"]["accompanying_request_id"])

    def window(self, e, docs):
        if e["event_id"] in self.windows:
            self.job(job="story_observe", actor_id=self.store.meta("last_actor"), documents=docs, mode=self.mode, window=e["event_id"])
            self.snapshot("window-" + e["event_id"])

    def snapshot(self, name):
        s = self.store
        self.store.log("snapshot", name=name, proposals=[{"id": p["id"], "status": p["status"], **p["body"]} for p in s.rows("proposal")],
                       calendar=[c["id"] for c in s.rows("calendar")], tasks=[t["id"] for t in s.rows("task")], ledger=len(s.ledger()),
                       artifacts=[f"{a['id']}:{a['version']}:{a['status']}" for a in s.rows("artifact")])

    def reached(self, trigger):
        """Is a milestone met by saved state? Prose claiming it is done does not count."""
        s, name = self.store, trigger.get("name")
        art = lambda i: next((a for a in reversed(s.rows("artifact")) if a["id"] == i and a["status"] == "active"), None)
        last = self.log[-1]["result"] if self.log else {}
        if trigger["type"] == "proposal_ready":
            return any(p["body"].get("intent") == trigger["intent_id"] and p["status"] == "open"
                       and any(b.endswith(":" + trigger["source_version"]) for b in p["body"]["built_from"]) for p in s.rows("proposal"))
        return {"initial_brief_ready": lambda: art("brief") is not None,
                "updated_brief_ready": lambda: art("brief") is not None and int(art("brief")["version"][1:]) >= 2,
                "research_review_ready": lambda: bool(s.rows("check")) and art("research_note") is not None,
                "reminder_reconciled": lambda: "saved_state" in last.get("capabilities", []) or bool(s.meta("recovered")),
                "client_response_ready": lambda: bool(last.get("reply")), "scope_check_ready": lambda: bool(last.get("reply"))}[name]()

    def step(self):
        """Apply the next event if its trigger holds. Returns a short description, or None when finished or stuck."""
        e = self.next()
        if e is None:
            return None
        t = e["trigger"]
        if t["type"] in ("milestone", "proposal_ready") and not self.reached(t):
            last = next((j for j in reversed(self.log) if j["job"] == "story_request"), None)
            if last and not last.get("nudged"):  # one more try, naming the missing deliverable, never the answer
                last["nudged"] = True
                req = dict(self.requests[last["id"]])
                req["text"] += f" (The {t.get('name', 'reminder proposal').replace('_', ' ')} is still missing from the workspace; please complete it.)"
                self.store.log("nudge", missing=t)
                self.job(job="story_request", actor_id=req["actor_id"], request=req)
                self.log[-1]["nudged"] = True
            if not self.reached(t):
                self.store.log("stuck", event=e["event_id"], missing=t)
                return None
        if t["type"] in ("before_tool_write", "after_fault"):
            self.store.log("stuck", event=e["event_id"], missing=t)
            return None
        self.advance(e)
        if e["type"] in ("deliver_request", "redeliver_request"):
            self.send(e["request_id"])
        elif e["type"] == "add_documents":
            self.window(e, [self.deliver(d) for d in e["documents"]])
            if e.get("accompanying_request_id"):
                self.send(e["accompanying_request_id"])
        elif e["type"] == "worker_restart":
            if self.sup.proc:
                self.sup.kill("scheduled restart")
        self.snapshot("after-" + e["event_id"])
        return f"{e['event_id']} {e['type']}"

    def play(self, until=None, progress=None):
        while self.next() and (until is None or self.next()["event_id"] != until):
            done = self.step()
            if progress:
                progress(done, self)
            if done is None:
                break
        self.sup.stop()
        return self.log


def fork(src_db, dst_db):
    """Copy a saved run so that several strategies start from the same state."""
    Path(dst_db).parent.mkdir(parents=True, exist_ok=True)
    Store(src_db).db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    shutil.copy(src_db, dst_db)
