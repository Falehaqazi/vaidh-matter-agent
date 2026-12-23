"""How much of a judgment does the search read, and how much of what matters does it hit? No model is used.

60 long judgments, picked by a fixed seed, none of them in the lab's reference evidence. Queries: the last three sentences
of the saved abstractive summary. Target: the analysis and ruling sentences that the saved extractive summary copied.
Both are machine-made, so this measures the search setting and not legal quality.

python -m experiments.reading
"""
import json
import random
import re

from vaidh import config
from vaidh import library as lib
from vaidh.investigate import HOLDING

from .common import Table


def targets(d):
    label = {r["sentence_id"]: r["label"] for r in lib.unit("rhetorical_roles", d)["data"]}
    spans = [lib.find_quote(d, s) for s in re.split(r"(?<=[.;])\s+|\n", lib.unit("extractive_summaries", d)["data"]["text"]) if len(s) > 60]
    return [p for p in spans if p and any(label.get(x["sentence_id"]) in HOLDING for x in lib.sentences()[d] if x["start"] < p[1] and x["end"] > p[0])]


def main():
    ref = {e["document_id"] for e in json.loads((config.DATA / "research/reference_evidence.json").read_text())["evidence"]}
    docs = [d for d, j in lib.judgments().items() if d not in ref and len(j["text"]) > 25000]
    random.Random(3).shuffle(docs)
    docs, t = docs[:60], Table("reading", "Task 3", "Q5 Q6")
    want = {d: targets(d) for d in docs}
    asks = {d: [x for x in re.split(r"(?<=[.])\s+", lib.unit("abstractive_summaries", d)["data"]["text"]) if len(x) > 50][-3:] for d in docs}
    for name, k, around in (("before: 2 per query", 2, (0, 0)), ("4 per query", 4, (0, 0)), ("2 per query and around", 2, (300, 600)),
                            ("now: 3 per query and around", 3, (300, 600))):
        hit = total = chars = 0
        for d in docs:
            got = [p for q in asks[d] for p in lib.passages(q, document_ids=[d], k=k, roles=HOLDING, around=around)]
            chars += len({i for p in got for i in range(p["start"], p["end"])})
            total += len(want[d])
            hit += sum(any(min(p["end"], b) - max(p["start"], a) >= 0.5 * (b - a) for p in got) for a, b in want[d])
        t.ratio(name, f"{len(docs)} judgments", "key_sentences_read", hit, total, changed="how much is read around a hit")
        t.add(name, f"{len(docs)} judgments", "characters_read_per_judgment", chars // len(docs))
        print(f"{name}: {hit} of {total} key sentences, {chars // len(docs)} characters read per judgment")
    t.save()


if __name__ == "__main__":
    main()
