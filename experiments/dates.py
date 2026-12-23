"""Does a court order still fix this date? The word check against one narrow question to the model, on short made-up orders.
The question was written with the dev sentences only. held_out was run once, after the question was committed.

python -m experiments.dates dev
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from vaidh import config
from vaidh.agent import ask_date
from vaidh.fields import grounded, off_subject
from vaidh.llm import LLM
from vaidh.store import Store

from .common import Table, fresh


def main(part="dev"):
    t = Table(f"date_check_{part}", "Task 5", "Q10")
    pool = {c["id"]: c for c in json.loads((config.ROOT / "cases" / "date_sentences.json").read_text())[part]}
    llm = LLM(Store(fresh(t.dir / "calls.db")), 100)
    with ThreadPoolExecutor(2) as ex:
        said = list(ex.map(lambda c: ask_date(llm, c["field"], c["date"], c["documents"]), pool.values()))
    for (i, c), a in zip(pool.items(), said):
        source = next(x for x in c["documents"] if c["date"] in x)
        words = grounded(c["date"], source) and not off_subject(c["field"], c["date"], source)
        for way, accepted in (("word check", words), ("question", a["status"] == "stands")):
            kind = "right" if accepted == c["stands"] else "wrong date accepted" if accepted else "right date refused"
            t.add(way, i, "verdict", kind, raw=t.dir / "calls.db", changed="how a court date is checked")
        print(i, c["documents"], c["date"], a, "| should stand:", c["stands"], "| words accept:", words, flush=True)
    for way in ("word check", "question"):
        got = [r["value"] for r in t.rows if r["approach"] == way]
        print(way, {k: got.count(k) for k in sorted(set(got))})
    t.save()


if __name__ == "__main__":
    main(*sys.argv[1:])
