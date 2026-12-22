"""Trust rules that live in code, never in a prompt.

* who may read what (organisation AND matter AND visibility)
* which source is current and how much authority it carries
* whether an approval still covers an exact action
"""
import hashlib
import json
import re

ALL_VISIBILITY = ["matter_shared", "team_internal", "lawyer_private"]

# Higher number = stronger source. An unknown kind gets the middle rank.
AUTHORITY = {"court_order": 3, "court_notice": 3, "legal_source": 3,
             "document": 2, "transcript": 2, "pleading": 2, "note": 2,
             "client_email": 1, "client_message": 1, "email": 1, "message": 1}
CHANGE_CUE = re.compile(r"supersed|replac|reschedul|amend|revis|correct(s|ed)\b|\bnow listed|updated", re.I)


def make_actor(raw):
    a = dict(raw)
    a.setdefault("actor_id", "user")
    a.setdefault("allowed_visibility", ALL_VISIBILITY)
    a.setdefault("may_execute_approved_story_actions", True)
    a.setdefault("may_approve_story_sandbox_actions", False)
    return a


def can_read(actor, rec):
    return (rec["org"] == actor["org"] and rec["matter"] in actor["allowed_matters"]
            and rec["visibility"] in actor["allowed_visibility"])


def readable(store, actor, kind, status="active"):
    return [r for r in store.rows(kind, status) if can_read(actor, r)]


def authority(rec):
    return AUTHORITY.get(rec["body"].get("kind", ""), 2)


def superseded_by(rec, others):
    """Return the record that replaces `rec`, or None.

    A newer version of the same document always replaces it. A different document
    replaces it only if it arrived later, is at least as authoritative, and says
    it changes something: by naming the id, or by being the same kind of source.
    Pleadings are the exception: one side's corrected reply never replaces the other side's petition.
    """
    for o in others:
        if o["seq"] <= rec["seq"] or o["matter"] != rec["matter"] or o["org"] != rec["org"]:
            continue
        if o["id"] == rec["id"]:
            return o
        text = o["body"].get("text", "")
        if authority(o) >= authority(rec) and CHANGE_CUE.search(text):
            names_it = re.search(rf"\b{re.escape(rec['id'])}\b", text)
            same_kind = o["body"].get("kind") == rec["body"].get("kind") != "pleading"
            if names_it or same_kind:
                return o
    return None


def current_docs(docs):
    return [d for d in docs if superseded_by(d, docs) is None]


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def approval_problem(store, actor, approval, payload):
    """Why an approval does not cover this write right now. None means it does."""
    if not actor.get("may_execute_approved_story_actions"):
        return "actor_may_not_execute"
    if approval is None:
        return "no_approval"
    if not can_read(actor, approval):
        return "approval_out_of_scope"
    if not approval["body"].get("approved"):
        return "not_approved"
    if digest(payload) != digest(approval["body"]["payload"]):
        return "payload_differs_from_approval"
    docs = store.rows("document")
    for ref in approval["body"]["sources"]:
        src = next((d for d in docs if d["id"] == ref["id"] and d["version"] == ref["version"]), None)
        if src is None:
            return "source_missing"
        if superseded_by(src, docs):
            return "source_changed_since_approval"
    return None
