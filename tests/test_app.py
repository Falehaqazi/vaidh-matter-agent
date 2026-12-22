"""Opens the Streamlit screen against the scripted model and clicks through it."""
from streamlit.testing.v1 import AppTest

from test_replay import FakeServer
from vaidh import config


def test_screen_steps_through_the_custom_matter(tmp_path, monkeypatch):
    f = FakeServer()
    monkeypatch.setenv("LLM_BASE_URL", f.url)
    monkeypatch.setattr(config, "RUNS", tmp_path)
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.sidebar.selectbox[0].select("Nila Textiles (custom)").run()
    for _ in range(3):
        at.sidebar.button[0].click().run()
        assert not at.exception
    assert any("nila-reminder-1" in str(j.value) for j in at.json)
    at.chat_input[0].set_value("Is the reminder saved?").run()
    assert not at.exception
    at.session_state.story.sup.stop()
    f.srv.shutdown()
