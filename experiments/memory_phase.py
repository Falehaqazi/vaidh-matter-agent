"""One phase of a memory run in its own process: write, answer, context or forget."""
import json
import sys

from vaidh import library
from vaidh.llm import LLM
from vaidh.memory import STRATEGIES, Full, answer
from vaidh.store import Store

from .run import PEOPLE, put


def main():
    db, phase, strat, spec = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
    store = Store(db)
    llm = LLM(store, 60, model=spec.get("model"), base_url=spec.get("base_url"))
    actor = PEOPLE[spec["actor"]]
    mem = STRATEGIES[strat](store, llm, actor)
    out = {}
    if phase == "write":
        refs = spec.get("refs", [])
        for r in refs:
            put(store, r)
        if spec["case"] == "matter" and not store.get("document", "private-note"):  # the seeded private lawyer note, so access can be tested
            store.put("document", "private-note", {"text": "Private preparation note A-COUNSEL-739: revisit the certificate wording when bank material is available.",
                                                   "kind": "note"}, visibility="lawyer_private")
            refs = refs + ["private-note:v1"]
        for i, (d, a, b) in enumerate(spec.get("passages", [])):
            j = library.judgments()[d]
            store.put("document", f"{d}-{i}", {"text": f"{j['title']}\n{j['text'][a:b]}", "kind": "legal_source"})
            refs.append(f"{d}-{i}:v1")
        mem.arrive(refs)
    elif phase == "forget":
        mem.forget(spec["doc"])
    else:
        question = " ".join(spec["questions"])
        ctx = mem.context(question)
        out = {"context": ctx, "context_tokens": round(len(ctx) / 4), "full_chars": len(Full(store, llm, actor).context(question))}
        if phase == "answer":
            out["answers"] = answer(llm, ctx, spec["questions"])
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
