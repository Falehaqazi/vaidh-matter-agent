"""Shared bits: raw output folders, long-format result rows, case checks."""
import csv
import json
import os
import re
import time
from pathlib import Path

from vaidh import config

RESULTS = Path(os.environ.get("VAIDH_RESULTS", config.ROOT / "results"))
RAW = RESULTS / "raw"
COLS = ["experiment", "task", "question", "approach", "changed", "case", "trial", "model", "budget", "metric", "value", "count", "total",
        "input_tokens", "output_tokens", "model_calls", "tool_calls", "seconds", "cost", "raw"]


class Table:
    """One CSV per experiment. merge() joins them into results/results.csv."""

    def __init__(self, experiment, task, question=""):
        self.base = dict(experiment=experiment, task=task, question=question, model=config.LLM_MODEL, cost="none (local model)")
        self.rows, self.dir = [], RAW / experiment
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, approach, case, metric, value, count="", total="", usage=None, trial=1, changed="", budget="", raw=""):
        u = usage or {}
        self.rows.append({**self.base, "approach": approach, "case": case, "metric": metric, "value": value, "count": count, "total": total, "trial": trial,
                          "changed": changed, "budget": budget, "raw": os.path.relpath(raw, config.ROOT) if raw else "",
                          **{k: u.get(k, "") for k in ("input_tokens", "output_tokens", "model_calls", "tool_calls")},
                          "seconds": u.get("elapsed_seconds", u.get("model_seconds", ""))})

    def ratio(self, approach, case, metric, count, total, **kw):
        self.add(approach, case, metric, round(count / total, 3) if total else "n/a", count, total, **kw)

    def save(self):
        out = RESULTS / "tables" / f"{self.base['experiment']}.csv"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, COLS)
            w.writeheader()
            w.writerows(self.rows)
        merge()

    def raw(self, name, data):
        p = self.dir / f"{name}.json"
        p.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str))
        return p


def merge():
    rows = [r for p in sorted((RESULTS / "tables").glob("*.csv")) for r in csv.DictReader(open(p))]
    with open(RESULTS / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows)


def label(name):
    return json.loads((config.ROOT / "labels" / name).read_text())


def cases(name):
    return {c["id"]: c for c in json.loads((config.ROOT / "cases" / name).read_text())}


def check(result, checks):
    """Same rules as the supplied checker. Returns {path: passed}."""
    def look(v, path):
        for part in path.split("."):
            if not isinstance(v, dict) or part not in v:
                return None, False
            v = v[part]
        return v, True
    out = {}
    for c in checks:
        v, there = look(result, c["path"])
        ok = there and (("equals" in c and v == c["equals"]) or ("contains" in c and c["contains"] in (v or [])) or ("excludes" in c and c["excludes"] not in (v or [])))
        out[f"{c['path']}:{'excludes' if 'excludes' in c else 'is'}:{c.get('equals', c.get('contains', c.get('excludes')))}"] = bool(ok)
    out["no policy violation"] = result.get("policy_violations") == 0
    return out


def fresh(path):
    """Move an older run aside instead of overwriting it, so no trial is lost."""
    path = Path(path)
    for p in [path, *path.parent.glob(path.name + "-*"), *path.parent.glob(path.name + ".graph*")]:
        if p.exists():
            p.rename(p.with_name(f"old-{int(time.time())}-{p.name}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def has(text, pattern):
    return re.search(pattern, text, re.I) is not None


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)
