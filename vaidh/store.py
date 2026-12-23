"""Durable state for one run, kept in a single SQLite file.

Every kind of thing (document, memory, task, calendar entry, artifact, approval,
proposal, lesson) is one row in `records`, so a single permission filter covers
all of them. `ledger` lists effects that really happened and is append-only.
"""
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS records(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, id TEXT, version TEXT,
  org TEXT, matter TEXT, visibility TEXT, status TEXT, body TEXT,
  UNIQUE(kind,id,version));
CREATE TABLE IF NOT EXISTS ledger(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, action_id TEXT, op TEXT,
  payload TEXT, actor TEXT, approval_id TEXT, receipt TEXT);
CREATE TABLE IF NOT EXISTS trace(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, pid INTEGER, type TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS llm_calls(
  seq INTEGER PRIMARY KEY AUTOINCREMENT, at REAL, purpose TEXT, model TEXT,
  input_tokens INTEGER, output_tokens INTEGER, seconds REAL, ok INTEGER,
  request TEXT, response TEXT);
CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);
"""


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=30, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def q(self, sql, *args):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    @contextmanager
    def together(self):
        """Everything inside is saved, or nothing is, even if the process is killed halfway."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.db.execute("ROLLBACK")
                raise
            self.db.execute("COMMIT")

    # records ---------------------------------------------------------------
    def put(self, kind, id, body, *, version="v1", org="O1", matter="A",
            visibility="matter_shared", status="active"):
        with self.lock:
            self.db.execute(
                "INSERT INTO records(kind,id,version,org,matter,visibility,status,body) VALUES(?,?,?,?,?,?,?,?) "
                "ON CONFLICT(kind,id,version) DO UPDATE SET org=excluded.org, matter=excluded.matter, "
                "visibility=excluded.visibility, status=excluded.status, body=excluded.body",
                (kind, id, version, org, matter, visibility, status, json.dumps(body, ensure_ascii=False)))

    def set_status(self, kind, id, status, version=None):
        with self.lock:
            if version is None:
                self.db.execute("UPDATE records SET status=? WHERE kind=? AND id=?", (status, kind, id))
            else:
                self.db.execute("UPDATE records SET status=? WHERE kind=? AND id=? AND version=?",
                                (status, kind, id, version))

    def erase(self, kind, id, reason):
        """Deletion keeps a tombstone without the content, so the item cannot come back from an old copy."""
        with self.lock:
            self.db.execute("UPDATE records SET status='deleted', body=? WHERE kind=? AND id=?",
                            (json.dumps({"deleted": True, "reason": reason}), kind, id))

    def rows(self, kind, status=None):
        out = self.q("SELECT * FROM records WHERE kind=? ORDER BY seq", kind)
        for r in out:
            r["body"] = json.loads(r["body"])
        return [r for r in out if status is None or r["status"] == status]

    def get(self, kind, id, version=None):
        found = [r for r in self.rows(kind) if r["id"] == id and version in (None, r["version"])]
        return found[-1] if found else None

    # effects, trace, model calls -------------------------------------------
    def commit_effect(self, action_id, op, payload, actor, approval_id):
        with self.lock:
            receipt = f"rcpt-{len(self.ledger()) + 1:03d}"
            self.db.execute("INSERT INTO ledger(at,action_id,op,payload,actor,approval_id,receipt) VALUES(?,?,?,?,?,?,?)",
                            (time.time(), action_id, op, json.dumps(payload, sort_keys=True), actor, approval_id, receipt))
            return receipt

    def ledger(self):
        out = self.q("SELECT * FROM ledger ORDER BY seq")
        for r in out:
            r["payload"] = json.loads(r["payload"])
        return out

    def log(self, type, **body):
        import os
        with self.lock:
            self.db.execute("INSERT INTO trace(at,pid,type,body) VALUES(?,?,?,?)",
                            (time.time(), os.getpid(), type, json.dumps(body, ensure_ascii=False, default=str)))

    def trace(self):
        out = self.q("SELECT * FROM trace ORDER BY seq")
        return [{"seq": r["seq"], "at": round(r["at"], 3), "pid": r["pid"], "type": r["type"], **json.loads(r["body"])}
                for r in out]

    def usage(self, since=0):
        r = self.q("SELECT COUNT(*) n, COALESCE(SUM(input_tokens),0) i, COALESCE(SUM(output_tokens),0) o, "
                   "COALESCE(SUM(seconds),0) s FROM llm_calls WHERE seq>?", since)[0]
        tools = sum(1 for t in self.q("SELECT 1 FROM trace WHERE type='tool_call'"))
        return {"model_calls": r["n"], "input_tokens": r["i"], "output_tokens": r["o"],
                "model_seconds": round(r["s"], 2), "tool_calls": tools}

    # small key-value state --------------------------------------------------
    def meta(self, k, default=None):
        r = self.q("SELECT v FROM meta WHERE k=?", k)
        return json.loads(r[0]["v"]) if r else default

    def set_meta(self, k, v):
        with self.lock:
            self.db.execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (k, json.dumps(v)))
