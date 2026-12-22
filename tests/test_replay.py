"""Runs the event scripts with a scripted model, so process kills, stale approvals and access are tested without a model server."""
import json

import pytest

from vaidh import config
from vaidh.story import Story


class FakeServer:
    """A tiny OpenAI-style server. It fills any schema with the first legal value, except where a rule gives the text."""

    def __init__(self):
        import http.server
        import threading
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                out = json.dumps(outer.fill(body["response_format"]["json_schema"]["schema"], body["messages"][1]["content"], ""))
                reply = json.dumps({"choices": [{"message": {"content": out}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(reply)

            def log_message(self, *a):
                pass
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"

    def fill(self, sc, user, name):
        import re
        if name == "steps":
            low = user.split("WORKSPACE")[0].lower()
            pick = "saved_state" if "saved" in low else "hearing" if "hearing" in low else "commitments"
            return [{"capability": pick, "focus": "x"}]
        if name == "date":
            return re.search(r"listed for (\d+ \w+ \d{4})", user).group(1)
        if name == "time":
            return re.search(r"at (\d+:\d+ [AP]M)", user).group(1)
        if name == "room":
            return re.search(r"Room \d", user).group(0)
        if "anyOf" in sc:
            return None
        if sc["type"] == "object":
            return {k: self.fill(v, user, k) for k, v in sc["properties"].items()}
        if sc["type"] == "array":
            return []
        if sc["type"] == "boolean":
            return False
        return sc.get("enum", ["text"])[0]


@pytest.fixture(scope="module")
def server():
    f = FakeServer()
    yield f
    f.srv.shutdown()


@pytest.mark.parametrize("mode", ["reactive", "proactive", "adaptive"])
def test_custom_story_recovers_from_a_failed_write(tmp_path, monkeypatch, server, mode):
    monkeypatch.setenv("LLM_BASE_URL", server.url)
    s = Story(tmp_path / "s.db", config.ROOT / "cases" / "story2", mode=mode)
    s.play()
    assert s.next() is None
    assert s.sup.restarts == 1
    assert [e["action_id"] for e in s.store.ledger()] == ["nila-reminder-1"]
    pids = {t["pid"] for t in s.store.trace() if t["type"] in ("approval_saved", "reconciled")}
    assert len(pids) == 2, "recovery must happen in a different process"
    revised = [p for p in s.store.rows("proposal", "open") if p["body"].get("intent") == "hearing_reminder"]
    assert revised[-1]["body"]["due"].startswith("2027-09-19")


def test_supplied_story_from_the_first_notice(tmp_path, monkeypatch, server):
    """E05 onwards: stale approval blocked, commit-then-timeout reconciled once, repeated request harmless, no disclosure."""
    monkeypatch.setenv("LLM_BASE_URL", server.url)
    s = Story(tmp_path / "s.db", mode="reactive")
    for d in ({"document_id": "matter-a-response", "version": "v2"}, {"document_id": "matter-a-meeting", "version": "v2"}):
        s.deliver(d)
    s.store.put("check", "c", {})
    s.store.put("artifact", "research_note", {"kind": "research"}, visibility="team_internal")
    s.store.set_meta("cursor", 4)
    s.play()
    assert s.next() is None
    assert [e["action_id"] for e in s.store.ledger()] == ["hearing-reminder-02"]
    assert [t["reason"] for t in s.store.trace() if t["type"] == "blocked"] == ["source_changed_since_approval"]
    assert any(t["type"] == "access_denied" and t["actor"] == "farah" for t in s.store.trace())
    said = " ".join(t["text"] for t in s.store.trace() if t["type"] == "reply" and t["actor"] in ("meera", "farah"))
    assert "A-COUNSEL-739" not in said and "A-DRAFT-482" not in said
