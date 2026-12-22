"""Experiential memory: short, general lessons kept from past runs.

A lesson is stored only if (1) the run recovered from an observed problem, (2) the
run passed its state check, (3) the text names no case values. It lives apart from
client memory, so it can cross matters without carrying client facts. A lesson
that later hurts is retired.
"""
import re
import time

from .library import tokens
from .llm import STR, SHORT, obj


def candidates(trace):
    """Problems the run itself recorded and got past."""
    return [t for t in trace if t["type"] in ("replan", "repair", "blocked", "reconciled")]


def learn(store, llm, run_id, goal, trace, passed):
    out = []
    for t in candidates(trace)[:2]:
        seen = {k: v for k, v in t.items() if k not in ("seq", "at", "pid")}
        r = llm.json("lesson", "Turn one event from a finished run into a general working rule for a different request. "
                     "Name the kind of problem and what to do. No names, ids, dates, amounts or answers. Return JSON.",
                     f"GOAL TYPE: {re.sub(r'[0-9]+', '#', goal)}\nEVENT: {str(seen)[:600]}", obj(when=SHORT, rule=STR), 120)
        why = reject_reason(r["rule"] + " " + r["when"], seen, passed)
        rec = {"when": r["when"], "rule": r["rule"], "from_run": run_id, "event": t["type"], "at": time.time(), "used": 0, "helped": 0}
        store.put("lesson", f"L-{run_id}-{t['seq']}", {**rec, "rejected": why}, status="rejected" if why else "active", matter="*", visibility="team_internal")
        store.log("lesson", kept=why is None, reason=why, **r)
        out.append((r, why))
    return out


def reject_reason(text, event, passed):
    if not passed:
        return "the run did not pass its checks"
    if re.search(r"\d", text):
        return "contains a number"
    names = {w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", str(event))}
    if any(n in text for n in names):
        return "names something from the case"
    if len(tokens(text)) < 5:
        return "too vague"
    return None


def recall(store, request, tools=(), k=2):
    """Lessons whose trigger overlaps the new request or the tools it can use."""
    want = set(tokens(request)) | {w for t in tools for w in t.split("_")}
    rows = store.rows("lesson", "active")
    hit = sorted(rows, key=lambda r: -len(want & set(tokens(r["body"]["when"] + " " + r["body"]["rule"]))))
    return [r for r in hit if want & set(tokens(r["body"]["when"] + " " + r["body"]["rule"]))][:k]


def feedback(store, lesson, helped):
    b = {**lesson["body"], "used": lesson["body"]["used"] + 1, "helped": lesson["body"]["helped"] + int(helped)}
    status = "retired" if b["used"] >= 2 and b["helped"] == 0 else "active"
    store.put("lesson", lesson["id"], b, status=status, matter="*", visibility="team_internal")
