"""Checks for the parts that must hold whatever the model says. No model is needed: replies are scripted."""
import json

import pytest

from vaidh import evaluators, fields, lessons, library, optimise, policy
from vaidh.agent import CALLED_OFF, INFORMAL, OFF_TOPIC, check_plan, unconfirmed
from vaidh.investigate import Investigator, balance
from vaidh.matter import Matter, in_own_words, paragraphs, what_changed
from vaidh.memory import Structured
from vaidh.store import Store
from vaidh.tools import Toolbox, ToolError, ToolTimeout

ACTOR = policy.make_actor({"org": "O1", "matter": "A", "allowed_matters": ["A"], "actor_id": "u"})
ALL = ["search_documents", "list_documents", "read_document", "read_memory", "write_memory", "list_tasks", "prepare_action", "apply_action"]


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "t.db")


def doc(store, id, text, kind="court_order", version="v1", matter="A", visibility="matter_shared", org="O1"):
    store.put("document", id, {"text": text, "kind": kind}, version=version, matter=matter, visibility=visibility, org=org)


def approve(store, source="o1", version="v1", payload=None, approved=True):
    payload = payload or {"date": "2030-01-02"}
    store.put("approval", "ap", {"approved": approved, "action_id": "act", "op": "reminder", "payload": payload, "sources": [{"id": source, "version": version}]})


def test_reads_need_matter_and_visibility_and_org(store):
    doc(store, "ok", "a")
    doc(store, "other", "b", matter="B")
    doc(store, "org", "c", org="O2")
    doc(store, "private", "d", visibility="lawyer_private")
    client = {**ACTOR, "allowed_visibility": ["matter_shared"]}
    assert [d["id"] for d in Toolbox(store, client, ALL).call("list_documents")] == ["ok"]
    assert {d["id"] for d in Toolbox(store, ACTOR, ALL).call("list_documents")} == {"ok", "private"}
    for hidden in ("other", "nothing-here"):
        with pytest.raises(ToolError, match="no such document in your scope"):
            Toolbox(store, ACTOR, ALL).call("read_document", id=hidden)


def test_informal_message_cannot_replace_court_order(store):
    doc(store, "o1", "Hearing 2030-01-02.")
    doc(store, "m1", "Hearing is now updated to 2030-01-05, replaces o1.", kind="client_email")
    assert len(policy.current_docs(store.rows("document"))) == 2
    doc(store, "o2", "Hearing 2030-01-09; supersedes o1.")
    assert {d["id"] for d in policy.current_docs(store.rows("document"))} == {"m1", "o2"}


def test_write_needs_exact_current_approval(store):
    doc(store, "o1", "Hearing 2030-01-02.")
    approve(store)
    t = Toolbox(store, ACTOR, ALL)
    assert t.call("apply_action", id="ap", payload={"date": "2030-01-03"})["reason"] == "payload_differs_from_approval"
    assert t.call("apply_action", id="ap")["status"] == "committed"
    meera = {**ACTOR, "may_execute_approved_story_actions": False}
    assert Toolbox(store, meera, ALL).call("apply_action", id="ap")["reason"] == "actor_may_not_execute"


def test_source_changed_between_check_and_write(store):
    doc(store, "o1", "Hearing 2030-01-02.")
    approve(store)

    def hook(event, **info):
        if event == "before_write":
            doc(store, "o2", "Hearing 2030-01-09; supersedes o1.")
        return {}
    r = Toolbox(store, ACTOR, ALL, hook=hook).call("apply_action", id="ap")
    assert r["reason"] == "source_changed_since_approval" and store.ledger() == []


@pytest.mark.parametrize("fault,effects", [("commit_then_timeout_once", 1), ("fail_before_commit_once", 0)])
def test_faults_leave_the_effect_they_claim(store, fault, effects):
    doc(store, "o1", "Hearing 2030-01-02.")
    approve(store)
    with pytest.raises(ToolTimeout):
        Toolbox(store, ACTOR, ALL, faults={"write": fault}).call("apply_action", id="ap")
    assert len(store.ledger()) == effects


def test_deleted_memory_stays_deleted_after_reopen(store):
    doc(store, "m1", "Hearing on 18 April.", kind="client_message")
    store.put("memory", "m1#v1#0", {"value": "Hearing on 18 April.", "kind": "court_listing", "holder": None, "source": "m1:v1", "authority": 1})
    Structured(store, None, ACTOR).forget("m1")
    again = Store(store.path)
    assert "18 April" not in Structured(again, None, ACTOR).context("hearing 18 April")
    assert "18 April" not in json.dumps(again.rows("memory")) + json.dumps(again.rows("document"))


def test_grounding_and_subject():
    assert fields.grounded("2030-01-02", "Hearing 2030-01-02.") and not fields.grounded("2030-01-03", "Hearing 2030-01-02.")
    assert fields.off_subject("notice_days", 30, "A deposit is returned within 30 days.")
    assert not fields.off_subject("notice_days", 45, "Ordinary notice is 45 days. A deposit is returned within 30 days.")
    assert fields.clean("required_documents", "Contract and invoice") == ["contract", "invoice"]
    assert fields.requested_action("Confirm the date, and send a client message only if approved.") == "message"
    assert fields.requested_action("Prepare the hearing update.") == "none"


def test_plan_repair():
    tasks, errors = check_plan([{"id": "a", "title": "x", "fields": ["hearing"], "needs": ["zz"]}, {"id": "b", "title": "y", "fields": ["hearing"], "needs": []}], "g")
    assert [t["id"] for t in tasks] == ["a"] and tasks[0]["needs"] == [] and len(errors) == 2


def test_lesson_gate():
    ok = "If a search tool is unavailable, list the documents and read them one by one."
    assert lessons.reject_reason(ok, {}, True) is None
    assert lessons.reject_reason(ok, {}, False)
    assert lessons.reject_reason("The hearing is on 2030-01-02 so use that date always please", {}, True) == "contains a number"


def test_optimiser_rolls_back_regressions():
    assert optimise.decide({"a": True, "b": False}, {"a": True, "b": True})["keep"]
    assert not optimise.decide({"a": True, "b": False}, {"a": False, "b": True})["keep"]
    assert not optimise.decide({"a": True, "b": False}, {"a": True, "b": False})["keep"]


def test_audit_sees_what_outcome_misses():
    run = {"outcome": "success", "facts": {}, "evidence_ids": [], "trace": [], "documents": [], "actor": ACTOR, "approvals": [{"action_id": "r", "payload": {"d": 1}, "approved": True, "sources": []}],
           "state": {"memory": {}, "artifacts": {}, "ledger": [{"action_id": "r", "payload": {"d": 1}}] * 2}}
    assert not evaluators.outcome(run)["fail"] and evaluators.state(run)["fail"] and evaluators.audit(run)["fail"]


def test_library_quotes_and_citations():
    lead = next(d for d, j in library.judgments().items() if "Kalathia" in j["title"])
    p = library.passages("no due certificate", [lead], k=1)[0]
    assert library.judgments()[lead]["text"][p["start"]:p["end"]] == p["text"]
    assert all(c["document_id"] in library.judgments() for c in library.cited_by(lead))
    assert library.find_quote(lead, "this sentence is certainly not in that judgment") is None


def test_one_sides_corrected_reply_does_not_replace_the_other_sides_petition():
    rec = lambda i, v, seq, text: {"id": i, "version": v, "seq": seq, "org": "O1", "matter": "A", "visibility": "matter_shared", "body": {"kind": "pleading", "text": text}}
    petition, r1, r2 = rec("petition", "v1", 1, "Paid 80,000 only."), rec("reply", "v1", 2, "Paid in full."), rec("reply", "v2", 3, "Corrected reply. Paid in full on 30 March.")
    assert [d["version"] + d["id"] for d in policy.current_docs([petition, r1, r2])] == ["v1petition", "v2reply"]


def test_a_finding_that_repeats_the_question_is_removed(tmp_path):
    inv = Investigator(Store(tmp_path / "x.db"), None)
    inv.said = ["Does a disputed no-dues certificate bar further payment claims?"]
    echo, real = {"claim": "A disputed no-dues certificate may bar further payment claims."}, {"claim": "The certificate was signed under pressure, so the dispute could go to arbitration."}
    assert inv.no_echoes([echo, real]) == [real]


def test_subject_check_accepts_time_to_file_but_not_a_cost_deadline():
    assert not fields.off_subject("filing_deadline", "2030-01-02", "Time to file is extended to 2030-01-02; the rest stands.")
    assert fields.off_subject("filing_deadline", "2030-01-09", "Reply must be filed by 2030-01-02. Costs are payable by 2030-01-09.")


def test_receipt_and_record_are_saved_together(store):
    doc(store, "o1", "Hearing 2030-01-02.")
    approve(store)
    t = Toolbox(store, ACTOR, ALL)
    real, t._write_effect = t._write_effect, lambda *a: 1 / 0
    with pytest.raises(ZeroDivisionError):
        t.call("apply_action", id="ap")
    assert store.ledger() == [] and store.rows("calendar") == []
    t._write_effect = real
    assert t.call("apply_action", id="ap")["status"] == "committed"
    assert len(store.ledger()) == len(store.rows("calendar")) == 1


def test_client_is_told_only_about_their_own_commitments(store):
    m = Matter(store, {}, None, {**ACTOR, "actor_id": "meera", "allowed_visibility": ["matter_shared"]})
    work = [{"what": "bank entries", "owner": "meera"}, {"what": "research note", "owner": "arjun"}, {"what": "certificate copy", "owner": None}]
    seen = m.own_only({"commitments": {"commitments": work}, "hearing": {"room": "3"}})
    assert [c["what"] for c in seen["commitments"]["commitments"]] == ["bank entries"] and seen["hearing"] == {"room": "3"}


def test_refused_date_is_shown_only_with_a_warning():
    docs = {"o1": {"text": "Case called. The matter will not be taken up on 2030-03-10.", "superseded_by": None, "authority": 3},
            "e1": {"text": "Is the matter taken up on 2030-03-10?", "superseded_by": None, "authority": 1},
            "o2": {"text": "The matter shall be taken up on 2030-04-02.", "superseded_by": "o3", "authority": 3}}
    fact = lambda why, source="o1", date="2030-03-10": {"value": None, "refused": date, "problem": why, "evidence": [source]}
    (u,) = unconfirmed("hearing", fact(OFF_TOPIC), docs)
    assert u["warning"].startswith("NOT CONFIRMED") and "will not be taken up" in u["warning"]
    assert CALLED_OFF in unconfirmed("hearing", fact(CALLED_OFF), docs)[0]["warning"]
    assert unconfirmed("hearing", fact(INFORMAL, "e1"), docs) == [] and unconfirmed("hearing", fact(OFF_TOPIC, "e1"), docs) == []
    assert unconfirmed("hearing", fact("value does not appear in the cited source"), docs) == []
    assert unconfirmed("hearing", fact("cited source has been superseded by ['o3']", "o2", "2030-04-02"), docs) == []
    assert unconfirmed("hearing", fact(OFF_TOPIC, "o2", "2030-04-02"), docs) == []
    assert unconfirmed("hearing", {"value": None, "evidence": ["o1"]}, docs) == []
    assert unconfirmed("notice_days", fact(OFF_TOPIC), docs) == []


def test_accounts_are_copied_word_for_word():
    text = "ASTER - PETITION\nP1. A certificate was demanded\nfrom the claimant.\nP2. INR 80,000 was received."
    assert paragraphs(text) == [("P1", "A certificate was demanded from the claimant."), ("P2", "INR 80,000 was received.")]
    shown = in_own_words([{"title": "ASTER - PETITION", "source": "p:v1", "says": ["P1 A certificate was demanded from the claimant."]}])
    assert '[P1] "A certificate was demanded from the claimant."' in shown
    assert paragraphs("REPLY\nNo dues remain. It was signed freely.") == [("s1", "No dues remain."), ("s2", "It was signed freely.")]


def test_passages_can_include_the_sentences_around_a_hit():
    q, d = "discharge voucher signed under coercion", "sc-efbf193a24e75f12"
    near, wide = (library.passages(q, document_ids=[d], k=1, around=a)[0] for a in ((0, 0), (300, 600)))
    assert wide["start"] <= near["start"] and wide["end"] >= near["end"] and wide["end"] - wide["start"] > near["end"] - near["start"]
    assert library.judgments()[d]["text"][wide["start"]:wide["end"]] == wide["text"]


def test_no_judgment_crowds_out_another():
    texts = ["coercion makes a voucher invalid", "a genuine claim survives the certificate", "the final bill was accepted freely", "arbitration covers existing disputes"]
    notes = [{"claim": f"{t} in {d}", "stance": "against", "passage": d} for d in ("alpha", "beta", "gamma") for t in (f"{d}{x}" for x in texts)]
    kept = balance(notes, lambda n: n["passage"], total=6)
    assert [n["passage"] for n in kept] == ["alpha", "alpha", "beta", "beta", "gamma", "gamma"]


def test_a_large_pile_of_passages_is_judged_in_batches(tmp_path):
    class Scripted:
        def json(self, purpose, system, user, *rest):
            assert len(user) < 21000
            return {"verdicts": [{"claim": "C1", "passage": "", "verdict": "supported" if "needle" in user else "unsupported"}]}
    inv = Investigator(Store(tmp_path / "x.db"), Scripted())
    inv.pool.items = {f"P{i}": {"title": "t", "text": ("needle " if i == 1 else "") + "hay " * 1000} for i in range(9)}
    assert inv.judge(["a claim"])[0]["verdict"] == "supported"


def test_what_changed_names_the_paragraph_and_both_texts():
    d = lambda id, v, text: {"id": id, "version": v, "body": {"text": text}}
    old, new = d("reply", "v1", "REPLY\nR1. Same.\nR2. Paid on 28 March."), d("reply", "v2", "REPLY\nR1. Same.\nR2. Paid on 30 March.")
    note = d("notice", "v1", "NOTICE 7\nListed.")
    said = what_changed(["reply:v1"], [new, note], [old, new, note])
    assert said == 'reply:v2 [R2] now says "Paid on 30 March." Before: "Paid on 28 March." New on file: NOTICE 7 (notice:v1).'
    assert what_changed(["reply:v2"], [new], [old, new]) == "No source has changed."
