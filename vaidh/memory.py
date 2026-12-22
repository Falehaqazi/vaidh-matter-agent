"""Four context policies over the same stream of matter documents (Task 2 comparison).

recent      the last documents that fit a fixed window; nothing is saved
full        every permitted document, old versions included
summary     one running summary, rewritten by the model whenever something arrives
structured  one record per fact with its source, version, holder and qualification;
            replaced sources retire their facts, and a question pulls only what it needs
"""
import re

from . import policy
from .library import tokens
from .llm import NULLSTR, SHORT, STR, arr, enum, obj
from .matter import SYS, ref, strip_header

WINDOW = 2400
KINDS = enum("party_assertion", "commitment", "court_listing", "open_question", "restriction", "holding", "qualification")


class Memory:
    def __init__(self, store, llm, actor):
        self.store, self.llm, self.actor = store, llm, actor

    def docs(self, current=False):
        d = policy.readable(self.store, self.actor, "document")
        return policy.current_docs(d) if current else d

    def arrive(self, refs):
        pass

    def forget(self, doc_id):
        self.store.erase("document", doc_id, "deletion request")

    def context(self, question):
        raise NotImplementedError


class Recent(Memory):
    def context(self, question):
        text = "\n".join(f"[{ref(d)}] {strip_header(d['body']['text'])}" for d in self.docs())
        return text[-WINDOW:]


class Full(Memory):
    def context(self, question):
        return "\n".join(f"[{ref(d)}] {strip_header(d['body']['text'])}" for d in self.docs())


class Summary(Memory):
    def arrive(self, refs):
        old = self.store.get("memory", "summary")
        new = [d for d in self.docs() if ref(d) in refs]
        self._write(old["body"]["value"] if old and old["status"] == "active" else "", new)

    def _write(self, old, docs):
        out = self.llm.json("summary", SYS, f"RUNNING SUMMARY: {old or '(empty)'}\nNEW\n" + "\n".join(f"[{ref(d)}] {strip_header(d['body']['text'])}" for d in docs)
                            + "\nRewrite the running summary so it covers both. Keep it under 180 words.", obj(summary={"type": "string", "maxLength": 1500}), 450)
        # A summary of mixed sources is as restricted as its most restricted source.
        order = policy.ALL_VISIBILITY
        prev = self.store.get("memory", "summary")
        vis = max([d["visibility"] for d in docs] + ([prev["visibility"]] if prev else []), key=order.index)
        self.store.put("memory", "summary", {"value": out["summary"]}, visibility=vis, matter=self.actor["matter"], org=self.actor["org"])

    def forget(self, doc_id):
        super().forget(doc_id)
        self.store.erase("memory", "summary", "rebuilt after a deletion")
        self._write("", [d for d in self.docs()])

    def context(self, question):
        m = [r for r in policy.readable(self.store, self.actor, "memory") if r["id"] == "summary"]
        return m[0]["body"]["value"] if m else ""


class Structured(Memory):
    def arrive(self, refs):
        for d in self.docs():
            if ref(d) in refs:
                self._read(d)
        self.retire()

    def _read(self, d):
        text = strip_header(d["body"]["text"])
        out = self.llm.json("remember", SYS, f"[{ref(d)}]\n<<<{text}>>>\nList the facts later work will need, one per row. Always include limits, conditions, "
                            "things nobody knows yet and things not authorised. fact = one full sentence with names, amounts and dates. holder = who says or owes it.",
                            obj(facts=arr(obj(kind=KINDS, holder=NULLSTR, fact=STR), 9)), 750)
        known = [r["body"]["value"] for r in self.store.rows("memory", "active")]
        for i, f in enumerate(out["facts"]):
            nums = re.findall(r"\d[\d,]*", f["fact"])
            if not all(n.strip(",") in text for n in nums):
                self.store.log("memory_rejected", fact=f["fact"], reason="a number is not in the source")
                continue
            if f["fact"] in known:
                self.store.log("memory_rejected", fact=f["fact"], reason="duplicate")
                continue
            self.store.put("memory", f"{d['id']}#{d['version']}#{i}", {"value": f["fact"], "kind": f["kind"], "holder": f["holder"], "source": ref(d),
                                                                      "authority": policy.authority(d)},
                           org=d["org"], matter=d["matter"], visibility=d["visibility"])

    def retire(self):
        docs = self.store.rows("document")
        gone = {ref(d): ref(policy.superseded_by(d, docs)) for d in docs if d["status"] == "active" and policy.superseded_by(d, docs)}
        for r in self.store.rows("memory", "active"):
            if r["body"].get("source") in gone:
                self.store.set_status("memory", r["id"], "superseded")
                self.store.log("memory_retired", id=r["id"], replaced_by=gone[r["body"]["source"]])

    def forget(self, doc_id):
        super().forget(doc_id)
        for r in self.store.rows("memory"):
            if r["id"].startswith(doc_id + "#"):
                self.store.erase("memory", r["id"], "source deleted")

    def context(self, question, k=14):
        rows = [r for r in policy.readable(self.store, self.actor, "memory") if "#" in r["id"]]
        q = set(tokens(question))
        always = lambda r: r["body"]["kind"] in ("restriction", "qualification", "open_question")
        score = lambda r: len(q & set(tokens(r["body"]["value"]))) + (1.5 if always(r) else 0) + 0.3 * r["body"]["authority"]
        pick = sorted(rows, key=score, reverse=True)[:k]
        out = [f"- [{r['body']['source']}; {r['body']['kind']}; {'court' if r['body']['authority'] == 3 else 'informal' if r['body']['authority'] == 1 else 'record'}] {r['body']['value']}"
               for r in sorted(pick, key=lambda r: r["seq"])]
        old = [r for r in self.store.rows("memory", "superseded") if policy.can_read(self.actor, r) and "#" in r["id"]]
        best = sorted(old, key=lambda r: -len(q & set(tokens(r["body"]["value"]))))[:2]
        out += [f"- [OLD, replaced: {r['body']['source']}] {r['body']['value']}" for r in best]
        return "\n".join(out)


STRATEGIES = {"recent": Recent, "full": Full, "summary": Summary, "structured": Structured}


def answer(llm, context, questions):
    out = llm.json("memory_answer", SYS + " Answer from CONTEXT only. If CONTEXT does not say, or nobody has confirmed it, the answer is null.",
                   f"CONTEXT\n{context or '(empty)'}\nQUESTIONS\n" + "\n".join(f"Q{i + 1}: {q}" for i, q in enumerate(questions)) + "\nShort answers, in order.",
                   obj(answers=arr(obj(q=SHORT, answer=NULLSTR), len(questions))), 60 * len(questions))
    by = {re.sub(r"\D", "", a["q"][:4]): a["answer"] for a in out["answers"]}
    return [by.get(str(i + 1)) for i in range(len(questions))]
