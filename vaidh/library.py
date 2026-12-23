"""Read-only access to the public court library: judgments, eight saved outputs, two retrieval profiles.

Citations always point at the clean_v1 text. A retrieved chunk comes from another
capture of the same case, so its sentences are matched back to clean_v1 before
anything can be quoted.
"""
import functools
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np

from . import config

UNITS = {
    "metadata": "case name, court, bench, date, parties of one judgment",
    "document_type": "whether one record is a judgment or an order",
    "ner": "people, courts, dates, statutes and precedents named in one judgment",
    "citations": "which earlier cases one judgment cites, with the citing sentence",
    "rhetorical_roles": "each sentence of one judgment labelled: facts, arguments, analysis, ratio, ruling",
    "extractive_summaries": "key sentences copied from one judgment",
    "abstractive_summaries": "a generated summary of one judgment",
    "conclusions": "how one judgment ended: allowed, dismissed and so on",
}
STOP = set("the of and to in a is that for on by was as it be with not or which this from at an are has have been had were his "
           "their its but any such no may shall would other than whether said they he if under can there who does do".split())


def _rows(path):
    with open(config.DATA / path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


@functools.lru_cache(None)
def judgments():
    return {r["document_id"]: r for r in _rows("documents/judgments.jsonl")}


@functools.lru_cache(None)
def sentences():
    return {r["document_id"]: r["sentences"] for r in _rows("documents/sentences.jsonl")}


@functools.lru_cache(None)
def _unit(name):
    return {r["document_id"]: r for r in _rows(f"annotations/{name}.jsonl")}


def unit(name, document_id):
    """One saved output for one judgment, with its identity kept. Works on its own; no other unit is needed."""
    r = _unit(name)[document_id]
    return {"unit_id": name, "document_id": document_id, "source_version": r["source_version"],
            "source_text_sha256": r["source_text_sha256"], "data": r["data"]}


def stem(w):
    for end in ("ingly", "edly", "ment", "ing", "ies", "ion", "ary", "ily", "ed", "es", "ly", "s", "y", "e"):
        if w.endswith(end) and len(w) - len(end) >= 4:
            return w[:-len(end)]
    return w


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]{2,}", text.lower()) if w not in STOP]


class Index:
    """BM25 plus the saved vectors for one profile."""

    def __init__(self, profile):
        self.profile = profile
        self.chunks = _rows(f"rag/{profile}/chunks.jsonl")
        v = np.load(config.DATA / f"rag/{profile}/embeddings.npy", allow_pickle=False)
        self.vec = v / np.linalg.norm(v, axis=1, keepdims=True)
        self.post, self.len = defaultdict(list), []
        for i, c in enumerate(self.chunks):
            tf = Counter(tokens(c["embedding_text"]))
            self.len.append(sum(tf.values()))
            for w, n in tf.items():
                self.post[w].append((i, n))
        self.avg = sum(self.len) / len(self.len)

    def bm25(self, query):
        s, n = np.zeros(len(self.chunks)), len(self.chunks)
        for w in set(tokens(query)):
            p = self.post.get(w, [])
            idf = math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for i, tf in p:
                s[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.len[i] / self.avg))
        return s

    def query_vector(self, query, lexical):
        """bge-m3 if it is installed; otherwise the mean of the best keyword hits.

        The second option (pseudo-relevance feedback) needs no model and stays in
        the right vector space because it only averages saved vectors.
        """
        enc = encoder()
        if enc is not None:
            return enc.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        top = np.argsort(-lexical)[:5]
        v = (self.vec[top] * lexical[top, None]).sum(0)
        return v / (np.linalg.norm(v) or 1)

    def search(self, query, k=6, per_doc=2, document_ids=None):
        lex = self.bm25(query)
        dense = self.vec @ self.query_vector(query, lex)
        rank = lambda s: np.argsort(np.argsort(-s))
        fused = 1 / (30 + rank(lex)) + 1 / (30 + rank(dense))
        out, seen = [], Counter()
        for i in np.argsort(-fused):
            c = self.chunks[int(i)]
            if document_ids is not None and c["document_id"] not in document_ids:
                continue
            if seen[c["document_id"]] < per_doc:
                seen[c["document_id"]] += 1
                out.append(c)
            if len(out) == k:
                break
        return out


@functools.lru_cache(None)
def index(profile):
    return Index(profile)


@functools.lru_cache(None)
def encoder():
    import os
    if not os.environ.get("VAIDH_BGE_M3"):
        return None
    from sentence_transformers import SentenceTransformer
    s = json.loads((config.DATA / "rag/encoder.json").read_text())
    return SentenceTransformer(s["model_id"], revision=s["compatible_query_encoder_revision"], device="cpu")


def squash(t):
    return re.sub(r"[^a-z0-9]+", "", t.lower())


def passages(query, document_ids=None, profile="plain", k=6, size=950, roles=None, around=(0, 0)):
    """Best clean_v1 passages for a query, as {document_id, start, end, text, title}.

    Chunks are ranked first. Inside each chunk, the run of whole sentences that
    covers most of the query's rare words is kept, so a condition and the example
    it belongs to stay together. around adds whole sentences up to that many characters
    before and after, because a court often states a rule and its examples side by side.
    """
    per_doc = 2 if document_ids is None else k
    q, out = set(tokens(query)), []
    for c in index(profile).search(query, k * 2 if document_ids is None else k + 2, per_doc, document_ids):
        d = c["document_id"]
        sents, chunk = sentences()[d], squash(c["text"])
        inside = [i for i, s in enumerate(sents) if squash(s["text"])[:50] in chunk]
        if not inside:
            continue
        if roles:
            label = {r["sentence_id"]: r["label"] for r in unit("rhetorical_roles", d)["data"]}
        best = None
        for i in inside:
            if roles and label.get(sents[i]["sentence_id"]) not in roles:
                continue
            words, end = set(), i
            for j in range(i, len(sents)):
                if sents[j]["end"] - sents[i]["start"] > size and j > i:
                    break
                words |= q & set(tokens(sents[j]["text"]))
                end = j
                score = sum(idf(w) for w in words) - 0.0012 * (sents[j]["end"] - sents[i]["start"])
                if best is None or score > best[0]:
                    best = (score, sents[i]["start"], end)
        if best is None or best[0] <= 0:
            continue
        a, b = best[1], min(sents[best[2]]["end"], best[1] + 1400)
        a = min([s["start"] for s in sents if a - around[0] <= s["start"] <= a] + [a])
        b = max([s["end"] for s in sents if b <= s["end"] <= b + around[1]] + [b])
        if any(o["document_id"] == d and a < o["end"] and o["start"] < b for o in out):
            continue
        out.append({"document_id": d, "title": judgments()[d]["title"], "source_version": "clean_v1", "start": a, "end": b,
                    "text": judgments()[d]["text"][a:b], "score": round(float(best[0]), 3)})
        if len(out) == k:
            break
    return out


def idf(w):
    ix = index("plain")
    p = len(ix.post.get(w, []))
    return math.log(1 + (len(ix.chunks) - p + 0.5) / (p + 0.5))


def name_key(name):
    drop = {"ltd", "limited", "pvt", "private", "co", "company", "and", "ors", "anr", "vs", "versus", "m", "s", "the", "of",
            "india", "state", "union", "corporation", "corpn", "chairman", "managing", "director", "md", "builders", "contractors"}
    return {w for w in re.findall(r"[a-z]{3,}", name.lower()) if w not in drop}


def resolve(case_name):
    """Find a cited case in the library by its name. Returns a document_id or None."""
    key = name_key(case_name)
    best, score = None, 0.0
    for d, j in judgments().items():
        other = name_key(j["title"])
        if key and other:
            s = len(key & other) / min(len(key), len(other))
            if len(key & other) >= 2 and s > score or (s == 1 and min(len(key), len(other)) == 1 and s > score):
                best, score = d, s
    return best if score >= 0.6 else None


def cited_by(document_id):
    """Cases this judgment cites that are also in the library, with the citing sentence."""
    out = {}
    for c in unit("citations", document_id)["data"]:
        if c.get("scope") != "cited_case" or not c.get("case_name"):
            continue
        d = resolve(c["case_name"])
        if d and d != document_id and d not in out:
            out[d] = {"document_id": d, "title": judgments()[d]["title"], "cited_as": c["case_name"],
                      "sentence": (c.get("evidence_text") or [""])[0][:400]}
    return list(out.values())


@functools.lru_cache(None)
def citing(document_id):
    """Judgments in the library that cite this one (the citations unit read backwards)."""
    return [d for d in judgments() if any(c["document_id"] == document_id for c in cited_by(d))]


def find_quote(document_id, quote):
    """Exact clean_v1 span for a quote, ignoring spacing and punctuation. None if it is not there."""
    if document_id not in judgments():
        return None
    text = judgments()[document_id]["text"]
    pos = [i for i, ch in enumerate(text) if ch.isalnum()]
    flat = "".join(text[i].lower() for i in pos)
    q = "".join(ch.lower() for ch in quote if ch.isalnum())
    if len(q) < 25:
        return None
    at = flat.find(q)
    return None if at < 0 else (pos[at], pos[at + len(q) - 1] + 1)
