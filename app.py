"""Streamlit workspace. It drives the same Story, Matter and tools as the command line.

Run: streamlit run app.py
"""
import csv
import json
from pathlib import Path

import streamlit as st

from vaidh import config, policy
from vaidh.story import Story

st.set_page_config(page_title="Matter workspace", layout="wide")
RUNS = config.RUNS / "ui"


def open_story(name, folder, mode):
    if st.session_state.get("key") != (name, folder, mode):
        if "story" in st.session_state:
            st.session_state.story.sup.stop()
        RUNS.mkdir(parents=True, exist_ok=True)
        st.session_state.story = Story(RUNS / f"{name}.db", folder, mode=mode)
        st.session_state.key = (name, folder, mode)
    return st.session_state.story


with st.sidebar:
    st.title("Matter workspace")
    which = st.selectbox("Matter", ["Aster v Horizon (supplied)", "Nila Textiles (custom)"])
    folder = None if which.startswith("Aster") else str(config.ROOT / "cases" / "story2")
    mode = st.radio("Workflow", ["proactive", "adaptive", "reactive"], help="What happens when a document arrives and nobody has asked for anything")
    run = st.text_input("Run name", "demo", help="Same name resumes the saved run. A new name starts clean.")
    story = open_story(f"{run}-{'a' if folder is None else 'n'}", folder, mode)
    store = story.store
    people = {p["actor_id"]: p for p in store.meta("people")}
    viewer = st.selectbox("Signed in as", list(people), format_func=lambda a: f"{people[a]['name']} - {people[a]['role']}")
    actor = policy.make_actor(people[viewer])
    st.caption(f"Clock {store.meta('clock')}  \nEvents applied {story.cursor} of {len(story.events)}")
    nxt = story.next()
    if st.button("Apply next event", disabled=nxt is None, type="primary"):
        with st.spinner(f"{nxt['event_id']}: {nxt['type'].replace('_', ' ')}"):
            done = story.step()
        st.toast(done or "The next event is waiting for a result that is not there yet. See Trace.")
    if st.button("Kill worker"):
        if story.sup.proc:
            story.sup.kill("button")
        st.toast("Worker killed. The next request starts a new process from saved state.")

ask, record, memory, research, trace, results = st.tabs(["Requests", "Record and approvals", "Artifacts and memory", "Research", "Trace", "Experiments"])

with ask:
    text = st.chat_input(f"Ask as {people[viewer]['name']}")
    if text:
        with st.spinner("Working"):
            story.job(job="story_request", actor_id=viewer, request={"request_id": "ui", "kind": "request", "actor_id": viewer, "text": text})
    for t in [t for t in store.trace() if t["type"] in ("reply", "access_denied", "observe", "blocked", "worker_killed", "recovering")][-25:]:
        if t["type"] == "reply" and (t["actor"] == viewer or "team_internal" in actor["allowed_visibility"] and viewer != "farah"):
            st.chat_message("assistant").write(f"**To {people[t['actor']]['name']}:** {t['text']}")
        elif t["type"] != "reply" and "team_internal" in actor["allowed_visibility"]:
            st.caption(f"{t['type']}: " + json.dumps({k: v for k, v in t.items() if k not in ('seq', 'at', 'pid', 'type')}, ensure_ascii=False)[:300])

seen = lambda kind: [r for r in store.rows(kind) if policy.can_read(actor, r)]
with record:
    st.subheader("Documents")
    docs = seen("document")
    st.dataframe([{"id": d["id"], "version": d["version"], "kind": d["body"].get("kind"), "authority": policy.authority(d),
                   "replaced by": (lambda n: f"{n['id']}:{n['version']}" if n else "")(policy.superseded_by(d, docs))} for d in docs], width="stretch")
    st.subheader("Proposals")
    st.dataframe([{"id": p["id"], "status": p["status"], **{k: str(p["body"].get(k) or "") for k in ("type", "owner", "what", "due", "built_from")}} for p in seen("proposal")], width="stretch")
    st.subheader("Approvals and what was really saved")
    st.json({"approvals": [{"id": a["id"], **a["body"]} for a in seen("approval")], "calendar": [{"id": c["id"], **c["body"]} for c in seen("calendar")],
             "tasks": [{"id": c["id"], **c["body"]} for c in seen("task")], "ledger": store.ledger() if "team_internal" in actor["allowed_visibility"] else "not visible to you"})

with memory:
    for kind in ("artifact", "memory"):
        st.subheader({"artifact": "Artifacts", "memory": "Memory"}[kind])
        for r in seen(kind):
            with st.expander(f"{r['id']} {r['version']} ({r['status']}, {r['visibility']})"):
                st.json(r["body"])

with research:
    notes = [a for a in seen("artifact") if a["body"].get("kind") == "research"]
    if not notes:
        st.info("No research note yet, or none you may read.")
    for n in reversed(notes):
        b = n["body"]
        st.subheader(f"{b['question']} ({n['version']}, {n['status']})")
        st.write(b["position"])
        for f in b["findings"]:
            p = b["passages"].get(f["passage"], {})
            st.markdown(f"- **{f['stance']}** {f['claim']}  \n  {p.get('title', '')} [{p.get('source_version')}:{p.get('start')}-{p.get('end')}]")
        st.write("Dropped by the check:", [f["claim"] for f in b["dropped"]] or "nothing")
        st.write("Missing:", b["missing"])

with trace:
    if "team_internal" in actor["allowed_visibility"] and actor["matter"] in store.meta("matter_names", {}) and viewer != "farah":
        rows = store.trace()
        kinds = st.multiselect("Event types", sorted({r["type"] for r in rows}))
        st.dataframe([{"seq": r["seq"], "pid": r["pid"], "type": r["type"], "detail": json.dumps({k: v for k, v in r.items() if k not in ("seq", "at", "pid", "type")}, ensure_ascii=False)[:400]}
                      for r in rows if not kinds or r["type"] in kinds], width="stretch", height=500)
        st.write(store.usage())
    else:
        st.info("The trace is internal to the team on this matter.")

with results:
    path = config.ROOT / "results" / "results.csv"
    if Path(path).exists():
        rows = list(csv.DictReader(open(path)))
        exp = st.selectbox("Experiment", sorted({r["experiment"] for r in rows}))
        st.dataframe([r for r in rows if r["experiment"] == exp], width="stretch", height=500)
    else:
        st.info("Run the experiments first (see README).")
