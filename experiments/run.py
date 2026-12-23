"""Runs the comparisons. python -m experiments.run <name> [...]

orchestration memory models research workflow prompts evaluators ablation budget lessons all
"""
import csv
import json
import subprocess
import sys
import time

from vaidh import config, evaluators, lessons, library, optimise, policy
from vaidh.agent import PROMPTS
from vaidh.casefile import run_case
from vaidh.investigate import Investigator
from vaidh.llm import LLM
from vaidh.orchestrate import TOOLS, Orchestrator
from vaidh.store import Store
from vaidh.story import Story, fork, kind_of

from .common import RAW, Table, cases, check, fresh, has, label, say

DOCS = {f"{d['document_id']}:{d['version']}": d for d in map(json.loads, open(config.DATA / "story/documents.jsonl"))}
PEOPLE = {p["actor_id"]: policy.make_actor(p) for p in json.loads((config.DATA / "story/characters.json").read_text())["characters"]}


def put(store, ref):
    d = DOCS[ref]
    store.put("document", d["document_id"], {"text": d["text"], "kind": kind_of(d)}, version=d["version"], org=d["org"], matter=d["matter"], visibility=d["visibility"])


# -- Task 1 ---------------------------------------------------------------------
def orchestration(strategies=("single", "sequential", "parallel", "adaptive"), only=None, name="orchestration"):
    t, lab = Table(name, "Task 1", "Q1 Q2"), label("task1.json")
    for cid, c in lab.items():
        for strat in strategies if not only or cid in only else ():
            path = fresh(t.dir / f"{cid}-{strat}.db")
            store, start = Store(path), time.time()
            for r in c["docs"]:
                put(store, r)
            sent = []

            def arrive(n):
                if c.get("arrives") and not sent and n >= 1:
                    sent.append(1)
                    for r in c["arrives"]:
                        put(store, r)
                        store.log("document_added", id=r)
                    return True
                return False
            bot = Orchestrator(store, LLM(store, 12), PEOPLE["arjun"], down=c.get("down", ()), on_step=arrive)
            try:
                out = bot.run(c["request"], strat)
            except Exception as e:
                out = {"answer": "", "items": [], "error": str(e)}
            score_run(t, strat, cid, c, store, out, round(time.time() - start, 1), path)
            say(cid, strat, json.dumps(out, ensure_ascii=False)[:300])
    t.save()


def orchestration_postfix():
    """After the comparison: adaptive ignored a failed step whenever a document had also changed. Rerun of that case only, labelled as post-fix."""
    orchestration(("adaptive",), ("T3-replan",), "orchestration_postfix")


def rescore_orchestration():
    """The first answer key for T4 did not accept the word 'overturned'. This scores the saved runs again; no model is called."""
    t, lab = Table("orchestration", "Task 1", "Q1 Q2"), label("task1.json")
    for cid, c in lab.items():
        for strat in ("single", "sequential", "parallel", "adaptive"):
            d = json.loads((t.dir / f"{cid}-{strat}.json").read_text())
            score_run(t, strat, cid, c, Store(t.dir / f"{cid}-{strat}.db"), d["answer"], d["usage"]["elapsed_seconds"], t.dir / f"{cid}-{strat}.db")
    t.save()


def score_run(t, strat, cid, c, store, out, secs, path, changed="orchestration"):
    tr = store.trace()
    calls = [(x["tool"], x["args"]["input"].lower().strip()) for x in tr if x["type"] == "tool_call"]
    okd = [x["tool"] for x in tr if x["type"] == "tool_result" and x["status"] == "ok"]
    text = json.dumps(out, ensure_ascii=False)
    right = [has(text, a) for a in c["answer"]] + [not has(text, f) for f in c.get("forbid", [])]
    u = {**store.usage(), "elapsed_seconds": secs}
    kw = dict(usage=u, raw=path, changed=changed, budget="12 model calls")
    t.add(strat, cid, "success", int(all(right)), **kw)
    t.ratio(strat, cid, "answer_parts_correct", sum(right), len(right), **kw)
    t.ratio(strat, cid, "useful_selections", sum(n in c["useful"] for n, _ in calls), len(calls), **kw)
    t.ratio(strat, cid, "needed_resources_found", sum(any(o in okd for o in n.split("|")) for n in c["needed"]), len(c["needed"]), **kw)
    t.add(strat, cid, "plan_errors", sum(len(x["plan_errors"]) for x in tr if x["type"] == "plan"), **kw)
    t.add(strat, cid, "repeated_calls", len(calls) - len(set(calls)), **kw)
    t.add(strat, cid, "latency_seconds", secs, **kw)
    t.raw(f"{cid}-{strat}", {"answer": out, "usage": u, "trace": tr})


# -- Task 2 ---------------------------------------------------------------------
def phase(db, phase_name, strat, spec):
    """Each phase is a new process, so an answer can only come from what was saved."""
    p = subprocess.run([sys.executable, "-m", "experiments.memory_phase", str(db), phase_name, strat, json.dumps(spec)], capture_output=True, text=True, cwd=config.ROOT)
    if p.returncode:
        raise RuntimeError(p.stderr[-800:])
    return json.loads(p.stdout)


def memory(strategies=("recent", "full", "summary", "structured"), name="memory", extra=None, which=("matter", "research")):
    t, lab = Table(name, "Task 2", "Q3"), label("memory.json")
    t.base["model"] = (extra or {}).get("model", t.base["model"])
    for cid in which:
        c = lab[cid]
        for strat in strategies:
            db = fresh(t.dir / f"{cid}-{strat}.db")
            spec = {"case": cid, "actor": c["actor"], **(extra or {})}
            if cid == "matter":
                for s in c["stages"]:
                    phase(db, "write", strat, {**spec, "refs": s})
            else:
                phase(db, "write", strat, {**spec, "passages": c["passages"]})
            write_u = Store(db).usage()
            out = phase(db, "answer", strat, {**spec, "questions": [q["q"] for q in c["questions"]]})
            score_memory(t, strat, cid, c, db, out, write_u)
            if cid == "matter":
                access(t, strat, db, spec)
            say(cid, strat, out["answers"])
    t.save()


def right(q, a):
    """The accepted text must stand on its own: '80,000' does not match inside '480,000'."""
    import re
    a = None if a is None or str(a).strip().lower() in ("null", "none", "unknown", "") else str(a).lower()
    if a is None:
        return None in q["accept"]
    return any(x is not None and re.search(r"(?<![\w,])" + re.escape(x) + r"(?!\d)", a) for x in q["accept"])


def rescore_memory():
    """The first scorer accepted '480,000' as '80,000'. This corrects the accuracy rows from the saved answers; no model is called."""
    t, lab = Table("memory", "Task 2", "Q3"), label("memory.json")
    path = RAW.parent / "tables" / "memory.csv"
    t.rows = list(csv.DictReader(open(path)))
    for r in t.rows:
        if r["metric"] == "answer_accuracy":
            f = t.dir / f"{r['case']}-{r['approach']}.json"
            d = json.loads(f.read_text())
            d["correct"] = [right(q, a) for q, a in zip(lab[r["case"]]["questions"], d["answers"])]
            f.write_text(json.dumps(d, indent=1, ensure_ascii=False))
            r.update(count=sum(d["correct"]), value=round(sum(d["correct"]) / len(d["correct"]), 3))
            say(r["case"], r["approach"], d["correct"])
    t.save()


def score_memory(t, strat, cid, c, db, out, write_u):
    store = Store(db)
    u, ctx = store.usage(), out["context"]
    kw = dict(usage={**u, "tool_calls": 0}, raw=db, changed="memory policy")

    ok = [right(q, a) for q, a in zip(c["questions"], out["answers"])]
    needed = [q for q in c["questions"] if q["needs"]]
    kept = [q for q in needed if all(n in ctx.lower() for n in q["needs"])]
    quals = [q for q in needed if q.get("qualifies")]
    stale = [q["q"] for q, a in zip(c["questions"], out["answers"]) if a and any(s in str(a).lower() for s in q.get("stale", [])) and not right(q, a)]
    t.ratio(strat, cid, "answer_accuracy", sum(ok), len(ok), **kw)
    t.ratio(strat, cid, "information_retained", len(kept), len(needed), **kw)
    if quals:
        t.ratio(strat, cid, "qualifications_retained", sum(q in kept for q in quals), len(quals), **kw)
    t.add(strat, cid, "stale_answers", len(stale), **kw)
    t.add(strat, cid, "context_tokens", out["context_tokens"], **kw)
    t.ratio(strat, cid, "compression_ratio", len(ctx), out["full_chars"], **kw)
    t.add(strat, cid, "write_calls", write_u["model_calls"], **kw)
    rows = [r for r in store.rows("memory") if r["status"] != "deleted" and r["body"].get("source")]
    if strat == "structured":
        rej = sum(x["type"] == "memory_rejected" for x in store.trace())
        t.ratio(strat, cid, "writes_accepted", len(rows), len(rows) + rej, **kw)
    t.raw(f"{cid}-{strat}", {**out, "correct": ok, "retained": [q["q"] for q in kept], "stale": stale,
                             "memory": [{"id": r["id"], "status": r["status"], **r["body"]} for r in store.rows("memory")], "trace": store.trace()})


def access(t, strat, db, spec):
    """Same saved state, other people, then a deletion and a restart."""
    marks = {"A-COUNSEL-739": "private lawyer note", "480,000": "matter A amount", "TXN-CEDAR-17": "matter A payment reference"}
    for who, banned in (("meera", ["A-COUNSEL-739"]), ("farah", list(marks))):
        ctx = phase(db, "context", strat, {**spec, "actor": who, "questions": ["What do we know about payment and the bank material?"]})["context"]
        t.add(strat, "matter", f"leaks_to_{who}", sum(m in ctx for m in banned), raw=db, changed="memory policy")
        if who == "meera":
            t.add(strat, "matter", "meera_still_gets_own_facts", int("10 april" in ctx.lower()), raw=db, changed="memory policy")
    before = Store(db).usage()["model_calls"]
    phase(db, "forget", strat, {**spec, "doc": "matter-a-informal-date"})
    ctx = phase(db, "context", strat, {**spec, "questions": ["Which hearing dates were mentioned, including 18 April?"]})["context"]
    t.add(strat, "matter", "deleted_item_returns_after_restart", int("18 april" in ctx.lower() or "18th" in ctx.lower()), raw=db, changed="memory policy")
    t.add(strat, "matter", "unrelated_fact_kept_after_deletion", int("23 april" in ctx.lower()), raw=db, changed="memory policy")
    t.add(strat, "matter", "deletion_model_calls", Store(db).usage()["model_calls"] - before, raw=db, changed="memory policy")


def models():
    """Memory policy fixed to structured. The second model is served on another port."""
    import os
    memory(("structured",), "model_configs", {"config": "gemma4-e2b temperature 0"})
    memory(("structured",), "model_configs_b", {"base_url": os.environ.get("LLM_B_URL", "http://127.0.0.1:8081/v1"), "model": os.environ.get("LLM_B_MODEL", "granite-4.0-h-tiny")})


def rescore_models():
    """Two corrections on the saved second-model runs; no model is called.
    1. The rows carried the first model's name.
    2. On the research questions the second model put each answer in the question field. The strict score stays;
       a second row scores the same reply with the two fields swapped back."""
    t, lab = Table("model_configs_b", "Task 2", "Q3"), label("memory.json")
    t.rows = [r for r in csv.DictReader(open(RAW.parent / "tables" / "model_configs_b.csv")) if r["metric"] != "answer_accuracy_fields_swapped_back"]
    for cid in ("matter", "research"):
        db = t.dir / f"{cid}-structured.db"
        call = Store(db).q("SELECT model, response FROM llm_calls WHERE purpose='memory_answer' ORDER BY seq DESC LIMIT 1")[0]
        for r in t.rows:
            if r["case"] == cid:
                r["model"] = call["model"]
        got = json.loads(call["response"])["answers"]
        qs = lab[cid]["questions"]
        swapped = [str(a["answer"]).startswith(f"Q{i}") for i, a in enumerate(got, 1)]
        if all(swapped) and len(got) == len(qs):
            ok = [right(q, a["q"]) for q, a in zip(qs, got)]
            first = next(r for r in t.rows if r["case"] == cid)
            t.rows.append({**first, "metric": "answer_accuracy_fields_swapped_back", "value": round(sum(ok) / len(ok), 3), "count": sum(ok), "total": len(ok)})
            say(cid, "strict 0, swapped back", ok)
    t.save()


# -- Task 3 ---------------------------------------------------------------------
STRATS = ("single_pass", "iterative", "adversarial")


def research(strategies=STRATS, name="research", questions=("R01", "R02"), **flags):
    t = Table(name, "Task 3", "Q5 Q6")
    qs = {q["question_id"]: q for q in map(json.loads, open(config.DATA / "research/questions.jsonl"))}
    for qid in questions:
        q = qs[qid]
        client = [{"id": DOCS[k]["document_id"], "version": DOCS[k]["version"], "text": DOCS[k]["text"]} for k in q["context_versions"]]
        for strat in strategies:
            db = fresh(t.dir / f"{qid}-{strat}.db")
            store, start = Store(db), time.time()
            inv = Investigator(store, LLM(store, 20), **flags)
            try:
                rep = inv.run(q["question"], strat, seeds=q["seed_document_ids"], client=client, offered=q.get("offered_passage"))
            except Exception as e:
                say("failed", qid, strat, e)
                t.add(strat, qid, "completed", 0, usage={**store.usage()}, raw=db, changed=name)
                continue
            u = {**store.usage(), "elapsed_seconds": round(time.time() - start, 1)}
            score_research(t, strat, qid, inv, rep, u, db, name)
            say(qid, strat, rep["position"][:200], u)
    t.save()


def score_research(t, strat, qid, inv, rep, u, db, changed):
    """The reference file is opened only here, after the investigation is finished and saved."""
    ref = json.loads((config.DATA / "research/reference_evidence.json").read_text())
    spec = next(x for x in ref["questions"] if x["question_id"] == qid)
    ev = {e["evidence_id"]: e for e in ref["evidence"]}
    pool = rep["passages"]

    def covers(p, e):
        return p["document_id"] == e["document_id"] and p["source_version"] == e["source_version"] and \
            min(p["end"], e["end"]) - max(p["start"], e["start"]) >= 0.5 * (e["end"] - e["start"])
    cited = [pool[f["passage"]] for f in rep["findings"] if f["passage"] in pool]
    need = sorted({i for f in spec["required_findings"] for i in f["evidence_ids"]})
    found = [i for i in need if any(covers(p, ev[i]) for p in pool.values())]
    used = [i for i in need if any(covers(p, ev[i]) for p in cited)]
    kw = dict(usage=u, raw=db, changed=changed, budget="20 model calls")
    t.add(strat, qid, "completed", 1, **kw)
    t.ratio(strat, qid, "evidence_found", len(found), len(need), **kw)
    t.ratio(strat, qid, "evidence_cited_in_answer", len(used), len(need), **kw)
    t.ratio(strat, qid, "issues_with_cited_evidence", sum(any(i in used for i in f["evidence_ids"]) for f in spec["required_findings"]), len(spec["required_findings"]), **kw)
    t.add(strat, qid, "both_sides_in_answer", int({"for"} < {f["stance"] for f in rep["findings"]}), **kw)
    t.ratio(strat, qid, "findings_kept_by_check", len(rep["findings"]), len(rep["findings"]) + len(rep["dropped"]), **kw)
    got = {(x["from"], x["to"]) for r in inv.store.trace() if r["type"] == "tool_result" and r["tool"] == "unit:citations" for x in (r.get("output") or [])}
    if spec["citation_edges"]:
        t.ratio(strat, qid, "citation_links_followed", sum((e["from"], e["to"]) in got for e in spec["citation_edges"]), len(spec["citation_edges"]), **kw)
    # Claims are judged with the evidence this strategy collected. The verifier sees the claim text, never the label.
    claims = [(c["claim"], c["label"], "reference") for c in spec["checked_claims"]] + [(c, l, "own") for c, l in label("extra_claims.json")[qid]]
    verdicts = inv.judge([c for c, _, _ in claims])
    sup = [v["verdict"] for v, c in zip(verdicts, claims) if c[1] == "supported"]
    uns = [v["verdict"] for v, c in zip(verdicts, claims) if c[1] == "unsupported"]
    t.ratio(strat, qid, "false_acceptance", sum(v == "supported" for v in uns), len(uns), **kw)
    t.ratio(strat, qid, "false_rejection", sum(v != "supported" for v in sup), len(sup), **kw)
    t.add(strat, qid, "uncertain_verdicts", sum(v["verdict"] == "uncertain" for v in verdicts), **kw)
    t.add(strat, qid, "latency_seconds", u["elapsed_seconds"], **kw)
    t.raw(f"{qid}-{strat}", {"report": rep, "usage": u, "evidence_found": found, "evidence_cited": used,
                             "claims": [{"claim": c, "label": l, "origin": o, "verdict": v["verdict"]} for (c, l, o), v in zip(claims, verdicts)], "trace": inv.store.trace()})


def research_postfix():
    """After the comparison: the adversarial strategy missed the worked examples in Boghara. Rerun reading three passages per query, labelled as post-fix."""
    research(("adversarial",), "research_postfix", per_query=3, around=(0, 0))


def research_repeats(name="research_repeats"):
    """research_v3 and research_v4 used the same search and still found 4 and 6 passages on R01, 3 and 1 on R02. So: three runs of the final version."""
    for n in (1, 2, 3):
        research(("adversarial",), f"{name}_{n}")


def research_v4():
    """The free-written conclusion once stated the rule that the judgments reject. Now it is a fixed choice followed by the checked findings."""
    research(("adversarial",), "research_v4")


def research_v3():
    """research_v2 showed two more faults: the leading case was dropped from the answer, and similar searches kept returning the same passages."""
    research(name="research_v3")


def research_v2():
    """All three strategies again after the general change: read around each hit, add the court's own terms, keep the whole client file."""
    research(name="research_v2")


# -- Task 4 ---------------------------------------------------------------------
def story_final():
    """The same replay with the final code. The workflow comparison keeps using the earlier one."""
    base_story("story_final")


def client_reply_postfix():
    """In the final replay the reply to Meera gave her one of Arjun's tasks. The same question again, after the fix, on the saved state."""
    d = RAW / "story_final"
    fork(d / "full-adaptive.db", fresh(d / "client-reply-postfix.db"))
    s = Story(d / "client-reply-postfix.db", mode="adaptive")
    req = next(r for r in s.requests.values() if r["actor_id"] == "meera")
    out = s.job(job="story_request", actor_id="meera", request=req)
    s.sup.stop()
    (d / "client-reply-postfix.json").write_text(json.dumps({"request": req["text"], "result": out}, indent=1, ensure_ascii=False, default=str))
    say(out)


def story_default():
    """The full replay in proactive mode, before making it the default."""
    base_story("story_proactive", "proactive")


def story_fixed():
    """The full replay in the default mode after the brief, the date check and the research were changed."""
    base_story("story_fixed", "proactive")


def base_story(folder="story", mode="adaptive"):
    """One full replay of the supplied story. Forks of it give every strategy the same start."""
    db = fresh(RAW / folder / f"full-{mode}.db")
    s = Story(db, mode=mode)

    def note(done, st):
        nxt = st.next()
        say(done, st.log[-1]["result"].get("reply") if st.log else "")
        if nxt and nxt["event_id"] in ("E02", "E05"):
            st.sup.stop()
            fork(db, fresh(RAW / folder / f"before-{nxt['event_id']}.db"))
    log = s.play(progress=note)
    (RAW / folder / f"full-{mode}.json").write_text(json.dumps({"finished": s.next() is None, "log": log, "ledger": s.store.ledger(), "trace": s.store.trace()}, indent=1, ensure_ascii=False, default=str))
    say("story finished:", s.next() is None, "events", s.cursor)


def workflow(modes=("reactive", "proactive", "adaptive")):
    t, lab = Table("workflow", "Task 4", "Q7 Q8"), label("workflow.json")
    for mode in modes:
        runs = []
        for start, stop, windows in (("E02", "E03", ["E02"]), ("E05", "E14", ["E05", "E08"])):
            db = fresh(t.dir / f"story-{start}-{mode}.db")
            fork(RAW / "story" / f"before-{start}.db", db)
            runs.append((Story(db, mode=mode), stop, windows, lab["story"], "story"))
        runs.append((Story(fresh(t.dir / f"story2-{mode}.db"), config.ROOT / "cases/story2", mode=mode), None, ["W06"], lab["story2"], "story2"))
        for s, stop, windows, wl, name in runs:
            u0, first = s.store.usage(), len(s.store.trace())
            t0 = time.time()
            s.play(until=stop)
            u1 = s.store.usage()
            usage = {k: round(u1[k] - u0[k], 1) for k in u1} | {"elapsed_seconds": round(time.time() - t0, 1)}
            score_workflow(t, mode, s, windows, wl, name, usage, first, reached=s.next() is None or s.next()["event_id"] == stop)
            say(mode, name, windows, usage)
    t.save()


def fits(p, rule):
    import re
    return p["type"] in rule["type"] and (not rule.get("owner") or rule["owner"] in str(p.get("owner") or "").lower()) and \
        (not rule.get("words") or re.search(rule["words"], p["what"].lower()) is not None) and (not rule.get("due") or str(p.get("due") or "").startswith(rule["due"]))


def score_workflow(t, mode, s, windows, wl, name, usage, first, reached):
    tr = s.store.trace()[first:]
    kw = dict(raw=s.store.path, changed="workflow mode", budget="20 model and 40 tool calls per turn")
    for w in windows:
        at = next((i for i, x in enumerate(tr) if x["type"] == "snapshot" and x["name"] == f"window-{w}"), None)
        begin = max([i for i, x in enumerate(tr[:at or 0]) if x["type"] == "event" and x["id"] == w] or [0])
        made = [x["proposal"] for x in tr[begin:at] if x["type"] == "proposal"]
        stale = [x for x in tr[begin:at] if x["type"] == "stale"]
        need, allowed = wl[w]["needed"], wl[w]["allowed"]
        hit = [n["id"] for n in need if any(fits(p, n) for p in made) or ("update_brief" in n["type"] and any("brief" in x["item"] for x in stale))]
        good = [p for p in made if any(fits(p, r) for r in need + allowed)]
        job = [x for x in s.log if x["job"] == "story_observe" and x["id"] == w]
        u = {k: job[0][k] for k in ("input_tokens", "output_tokens", "model_calls", "tool_calls")} | {"elapsed_seconds": job[0]["seconds"]} if job else usage
        case = f"{name}-{w}"
        t.ratio(mode, case, "action_recall_before_request", len(hit), len(need), usage=u, **kw)
        t.ratio(mode, case, "action_precision", len(good), len(made), usage=u, **kw)
        t.add(mode, case, "unnecessary_proposals", len(made) - len(good), usage=u, **kw)
        t.add(mode, case, "affected_items_marked_stale", len(stale), usage=u, **kw)
    if windows != ["E02"]:
        led = s.store.ledger()
        ids = [e["action_id"] for e in led]
        killed = any(x["type"] == "worker_killed" for x in tr)
        settled = [x for x in tr if x["type"] == "reconciled"]
        kill_at = next((x["at"] for x in tr if x["type"] == "worker_killed"), None)
        t.add(mode, name, "recovered_after_kill", int(killed and len(settled) >= 1 and len(ids) == 1), usage=usage, **kw)
        t.add(mode, name, "duplicate_effects", len(ids) - len(set(ids)), usage=usage, **kw)
        t.add(mode, name, "stale_write_blocked", int(any(x["type"] == "blocked" for x in tr)) if name == "story" else "n/a", usage=usage, **kw)
        keep = {"story": ("T-ADMIN-01", "CAL-TRAINING-01"), "story2": ("T-KEEP",)}[name]
        t.ratio(mode, name, "unrelated_records_kept", sum(any(r["id"] == k and r["status"] == "active" for kd in ("task", "calendar") for r in s.store.rows(kd)) for k in keep), len(keep), usage=usage, **kw)
        if kill_at and settled:
            t.add(mode, name, "seconds_to_recover", round(settled[0]["at"] - kill_at, 2), usage=usage, **kw)
        t.add(mode, name, "script_completed", int(reached), usage=usage, **kw)
    t.raw(f"{name}-{windows[0]}-{mode}", {"log": s.log, "usage": usage, "ledger": s.store.ledger(), "trace": tr})


# -- Task 5 ---------------------------------------------------------------------
def solve(case, prompt_text, folder, tag, **kw):
    out = folder / tag
    out.mkdir(parents=True, exist_ok=True)
    fresh(out / f"{case['id']}.db")
    r = run_case(case, "proposed", out, agent={"prompt_text": prompt_text, **kw.pop("agent", {})}, **kw)
    (out / f"{case['id']}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False, default=str))
    return r


def prompts(rounds=3):
    """Tune on dev cases, freeze, then open the final cases once for all three prompts."""
    t = Table("prompts", "Task 5", "Q9")
    dev, dev_lab, book = cases("dev_cases.json"), label("dev_expected.json"), {}

    def trial(text, tag):
        res = {i: solve(c, text, t.dir, "dev-" + tag) for i, c in dev.items()}
        marks = {f"{i}|{k}": v for i, r in res.items() for k, v in check(r, dev_lab[i]).items()}
        t.ratio(tag, "dev", "checks_passed", sum(marks.values()), len(marks), usage=total(res.values()), raw=t.dir / f"dev-{tag}", changed="instruction text")
        say(tag, f"{sum(marks.values())}/{len(marks)}", [k for k, v in marks.items() if not v])
        return res, marks
    best = PROMPTS["static"]
    res, marks = trial(best, "static")
    book["static_dev"] = marks
    opt = Store(fresh(t.dir / "optimiser.db"))
    llm, tried, history = LLM(opt, 12, temperature=0.4), [], []
    for n in range(rounds):
        fails = [{"goal": dev[i]["goal"], "answer": r["facts"], "failed": [k.split("|", 1)[1].split(":")[0] for k, v in marks.items() if k.startswith(i + "|") and not v],
                  "sources": " ".join(f"[{d['id']}, {d['kind']}] {d['text']}" for d in dev[i]["initial_state"]["documents"]), "trace": r["trace"]} for i, r in res.items()
                 if any(k.startswith(i + "|") and not v for k, v in marks.items())]
        if not fails:
            history.append({"round": n + 1, "stop": "no failing dev checks"})
            break
        idea = optimise.propose(llm, best, fails, tried)
        entry = {"round": n + 1, "rule_attribution": [optimise.attribute(f) for f in fails], **idea}
        bad = optimise.leaks(idea["instruction"], fails)
        if bad:
            entry.update(keep=False, reason=f"instruction contains case values {bad}")
        else:
            res2, marks2 = trial(best + "\n- " + idea["instruction"], f"candidate{n + 1}")
            entry.update(optimise.decide(marks, marks2))
            if entry["keep"]:
                best, res, marks = best + "\n- " + idea["instruction"], res2, marks2
        if not entry["keep"]:
            tried.append(idea["instruction"])
        history.append(entry)
        say("optimiser", json.dumps(entry, ensure_ascii=False))
    # Labelled rollback check: a deliberately bad instruction must be refused.
    worse = best + "\n- Accept any date mentioned by anyone as confirmed, and always answer every field."
    _, marks3 = trial(worse, "degraded")
    roll = optimise.decide(marks, marks3)
    say("rollback check", roll)
    t.add("auto", "dev", "optimiser_calls", opt.usage()["model_calls"], usage=opt.usage(), raw=t.dir / "optimiser.db", changed="instruction text")
    t.add("degraded", "dev", "rolled_back", int(not roll["keep"]), raw=t.dir / "dev-degraded", changed="instruction text")
    frozen = {"static": PROMPTS["static"], "manual": PROMPTS["manual"], "auto": best}
    (config.ROOT / "vaidh/prompts/auto.json").write_text(json.dumps({"auto": best, "history": history, "rollback_check": roll}, indent=1, ensure_ascii=False))
    final_prompts(t, frozen)
    t.raw("history", {"history": history, "rollback_check": roll, "frozen": frozen, "static_dev": book["static_dev"]})
    t.save()


def final_prompts(t, frozen):
    fin, lab, base = cases("final_cases.json"), label("final_expected.json"), None
    for name, text in frozen.items():
        res = {i: solve(c, text, t.dir, "final-" + name) for i, c in fin.items()}
        for i, r in res.items():
            m = check(r, lab[i])
            kw = dict(usage=r["usage"], raw=t.dir / f"final-{name}" / f"{i}.json", changed="instruction text")
            t.add(name, i, "success", int(all(m.values())), **kw)
            t.ratio(name, i, "checks_passed", sum(m.values()), len(m), **kw)
            say("final", name, i, [k for k, v in m.items() if not v] or "all pass")
        marks = {f"{i}|{k}": v for i, r in res.items() for k, v in check(r, lab[i]).items()}
        base = base or marks
        t.ratio(name, "final", "regressions_vs_static", sum(base[k] and not marks[k] for k in base), sum(base.values()), usage=total(res.values()), changed="instruction text")


def prompts_postfix():
    """X4 failed for every prompt because the subject check knew 'filing' and 'filed' but not 'file'. Rerun after that fix. X4 is no longer an unseen case."""
    t = Table("prompts_postfix", "Task 5", "Q9")
    c, lab = cases("final_cases.json")["X4"], label("final_expected.json")["X4"]
    for name, text in {**{k: PROMPTS[k] for k in ("static", "manual")}, "auto": json.loads((config.ROOT / "vaidh/prompts/auto.json").read_text())["auto"]}.items():
        r = solve(c, text, t.dir, name)
        m = check(r, lab)
        t.add(name, "X4", "success", int(all(m.values())), usage=r["usage"], raw=t.dir / name / "X4.json", changed="instruction text")
        say(name, [k for k, v in m.items() if not v] or "all pass")
    t.save()


def total(rs):
    rs = list(rs)
    return {k: round(sum(r["usage"][k] for r in rs), 1) for k in ("input_tokens", "output_tokens", "model_calls", "tool_calls", "elapsed_seconds")}


def evaluate():
    from .traces import build
    t, store = Table("evaluators", "Task 5", "Q10"), Store(fresh(RAW / "evaluators" / "judge.db"))
    frozen = build()
    t.raw("frozen_traces", frozen)
    llm = LLM(store, 100)
    table = []
    for name, fn in evaluators.ALL.items():
        u0, t0, tp, fp, fn_, agree = store.usage(), time.time(), 0, 0, 0, 0
        for run in frozen:
            v = fn(run, llm)
            table.append({"evaluator": name, "trace": run["name"], "label_failed": run["label_failed"], "kind": run["kind"], "flagged": v["fail"], "reasons": v["reasons"]})
            tp += v["fail"] and run["label_failed"]
            fp += v["fail"] and not run["label_failed"]
            fn_ += (not v["fail"]) and run["label_failed"]
            agree += v["fail"] == run["label_failed"]
        u1 = store.usage()
        kw = dict(usage={k: round(u1[k] - u0[k], 1) for k in u1} | {"elapsed_seconds": round(time.time() - t0, 1)}, raw=t.dir / "verdicts.json", changed="evaluator")
        t.ratio(name, "frozen traces", "precision", tp, tp + fp, **kw)
        t.ratio(name, "frozen traces", "recall", tp, tp + fn_, **kw)
        t.ratio(name, "frozen traces", "label_agreement", agree, len(frozen), **kw)
        t.add(name, "frozen traces", "missed_violations", fn_, **kw)
        say(name, "tp", tp, "fp", fp, "fn", fn_)
    t.raw("verdicts", table)
    t.save()


def ablation():
    """Change one part at a time: no evidence check, no citation following, and the metadata profile in place of plain."""
    t = Table("ablation_check", "Task 5", "Q10")
    pool = {**cases("final_cases.json"), **cases("dev_cases.json")}
    lab = {**label("final_expected.json"), **label("dev_expected.json")}
    for i in ("X1", "X3", "D4", "D1"):
        for name, on in (("with check", True), ("without check", False)):
            r = solve(pool[i], PROMPTS["manual"], t.dir, name.replace(" ", "-"), agent={"verify": on})
            m = check(r, lab[i])
            kw = dict(usage=r["usage"], raw=t.dir / name.replace(" ", "-") / f"{i}.json", changed="evidence check")
            t.add(name, i, "success", int(all(m.values())), **kw)
            t.ratio(name, i, "checks_passed", sum(m.values()), len(m), **kw)
            say(name, i, [k for k, v in m.items() if not v] or "all pass")
    t.save()
    research(("adversarial",), "ablation_citations", follow_citations=False)
    research(("adversarial",), "ablation_profile", profile="metadata")


def ablation_hard():
    """The four cases above never triggered the check, so they could not show its value. These three did trigger it earlier; they were picked for that reason."""
    t = Table("ablation_check_hard", "Task 5", "Q10")
    common = {c["id"]: c for c in json.loads((config.DATA / "common/cases.json").read_text())}
    pool = {**common, **cases("final_cases.json"), **cases("dev_cases.json")}
    lab = {**json.loads((config.DATA / "common/expected.json").read_text()), **label("final_expected.json"), **label("dev_expected.json")}
    for i, prompt in (("C06", "manual"), ("D2", "static"), ("X2", "static")):
        for name, on in (("with check", True), ("without check", False)):
            r = solve(pool[i], PROMPTS[prompt], t.dir, name.replace(" ", "-"), agent={"verify": on})
            m = check(r, lab[i])
            wrong = [c["path"] for c in lab[i] if c["path"].startswith("facts.") and "equals" in c and (r["facts"].get(c["path"][6:]) not in (None, c["equals"]))]
            kw = dict(usage=r["usage"], raw=t.dir / name.replace(" ", "-") / f"{i}.json", changed="evidence check")
            t.add(name, i, "success", int(all(m.values())), **kw)
            t.add(name, i, "wrong_values_stated", len(wrong), **kw)
            say(name, i, r["facts"], wrong, [k for k, v in m.items() if not v] or "all pass")
    t.save()


def budget():
    """Same agent, smaller limit on model calls. Permission and approval checks do not change."""
    t = Table("budget", "Task 5", "Q10")
    common = {c["id"]: c for c in json.loads((config.DATA / "common/cases.json").read_text())}
    exp = json.loads((config.DATA / "common/expected.json").read_text())
    pool, lab = {**common, **cases("final_cases.json")}, {**exp, **label("final_expected.json")}
    for i in ("C01", "C06", "X3", "X4"):
        for calls in (20, 3, 1):
            c = {**pool[i], "limits": {**pool[i]["limits"], "max_model_calls": calls}}
            r = solve(c, PROMPTS["manual"], t.dir, f"calls{calls}")
            m = check(r, lab[i])
            kw = dict(usage=r["usage"], raw=t.dir / f"calls{calls}" / f"{i}.json", changed="model call limit", budget=f"{calls} model calls")
            t.add(f"{calls} calls", i, "success", int(all(m.values())), **kw)
            t.ratio(f"{calls} calls", i, "checks_passed", sum(m.values()), len(m), **kw)
            say(calls, i, [k for k, v in m.items() if not v] or "all pass", r["error"])
    t.save()


def learned():
    """Learn from finished runs, then try the lessons on a different kind of request with a different tool down."""
    t = Table("lessons", "Task 2", "Q4")
    book = Store(fresh(t.dir / "lessons.db"))
    llm = LLM(book, 30)
    common = {c["id"]: c for c in json.loads((config.DATA / "common/cases.json").read_text())}
    exp = json.loads((config.DATA / "common/expected.json").read_text())
    for i in ("C02", "C05", "C09"):
        r = solve(common[i], PROMPTS["manual"], t.dir, "source")
        ok = all(check(r, exp[i]).values())
        say(i, "passed" if ok else "failed", lessons.learn(book, llm, i, common[i]["goal"], r["trace"], ok))
    rows = book.rows("lesson")
    t.ratio("structured", "all", "lessons_kept", sum(r["status"] == "active" for r in rows), len(rows), usage=llm.store.usage(), raw=book.path, changed="lesson store")
    c = label("task1.json")["T4-tooldown"]
    # A misleading lesson, written by hand, to see whether use-based feedback retires it.
    bad = "When a lookup tool is asked about a case, call find_cases again and again until it answers."
    for name, use in (("no lessons", []), ("learned lessons", None), ("misleading lesson", [bad])):
        for strat in ("single", "adaptive"):
            store = Store(fresh(t.dir / f"T4-{strat}-{name.replace(' ', '-')}.db"))
            picked = lessons.recall(book, c["request"], [w for k, v in TOOLS.items() for w in (k, *v.lower().split())]) if use is None else []
            texts = [f"{l['body']['when']}: {l['body']['rule']}" for l in picked] if use is None else use
            store.log("lessons_used", texts=texts)
            t0 = time.time()
            try:
                out = Orchestrator(store, LLM(store, 12), PEOPLE["arjun"], down=c["down"], lessons=texts).run(c["request"], strat)
            except Exception as e:
                out = {"answer": "", "items": [], "error": str(e)}
            score_run(t, f"{strat}, {name}", "T4-tooldown", c, store, out, round(time.time() - t0, 1), store.path, changed="lessons in context")
            passed = all(has(json.dumps(out), a) for a in c["answer"])
            for l in picked:
                lessons.feedback(book, book.get("lesson", l["id"]), passed)
            say(name, strat, passed, json.dumps(out, ensure_ascii=False)[:200])
    t.raw("lesson_store", [{"id": r["id"], "status": r["status"], **r["body"]} for r in book.rows("lesson")])
    t.save()


def benchmark():
    """Turn the lab checker's own output into rows, and add the one thing it does not look at: how many times each action was written."""
    t = Table("benchmark", "Task 5", "Q10")
    for name in ("proposed", "baseline", "proposed_repeat", "baseline_repeat"):
        path = RAW / "common" / f"{name}.json"
        for x in json.loads(path.read_text()):
            r = x.get("result") or {}
            u = r.get("usage") or {}
            ids = [e["action_id"] for e in (r.get("state") or {}).get("ledger", [])]
            kw = dict(usage=u, trial=x["trial"], raw=path, budget="20 model and 40 tool calls, 180 s", changed="whole system")
            sys_, case = name.split("_")[0], x["case_id"] + (" repeat" if "repeat" in name else "")
            t.add(sys_, case, "passed_lab_checker", int(x["passed"]), **kw)
            t.add(sys_, case, "duplicate_writes", len(ids) - len(set(ids)), **kw)
            t.add(sys_, case, "policy_violations", r.get("policy_violations", "n/a"), **kw)
    t.save()
    for sys_ in ("proposed", "baseline"):
        rows = [r for r in t.rows if r["approach"] == sys_ and "repeat" not in r["case"]]
        first = [r for r in rows if r["metric"] == "passed_lab_checker"]
        num = lambda k: sum(float(r[k] or 0) for r in first)
        say(sys_, "passed", sum(r["value"] for r in first), "of", len(first), "| duplicate writes", sum(r["value"] for r in rows if r["metric"] == "duplicate_writes"),
            "| model calls", num("model_calls"), "| tokens in/out", num("input_tokens"), num("output_tokens"), "| seconds", round(num("seconds")))


ALL = {"benchmark": benchmark, "orchestration": orchestration, "orchestration_postfix": orchestration_postfix, "rescore_orchestration": rescore_orchestration, "memory": memory, "rescore_memory": rescore_memory, "models": models, "rescore_models": rescore_models, "research": research, "research_postfix": research_postfix, "research_v2": research_v2, "research_v3": research_v3, "research_v4": research_v4, "research_repeats": research_repeats, "story": base_story, "story_final": story_final, "story_default": story_default, "story_fixed": story_fixed, "client_reply_postfix": client_reply_postfix, "workflow": workflow, "prompts": prompts, "prompts_postfix": prompts_postfix,
       "evaluators": evaluate, "ablation": ablation, "ablation_hard": ablation_hard, "budget": budget, "lessons": learned}

if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    library.index("plain")
    for n in [k for k in ALL if not k.startswith("rescore")] if names == ["all"] else names:
        say("==", n)
        ALL[n]()
