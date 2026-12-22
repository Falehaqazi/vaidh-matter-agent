"""What a worker can be asked to do. Builds the right agent from the run settings."""
from .agent import Agent
from .baseline import Baseline
from .llm import LLM
from .tools import Toolbox


def build(store, settings, hook, actor):
    llm = LLM(store, settings.get("max_model_calls", 20), temperature=settings.get("temperature", 0.0),
              seed=settings.get("seed", 7), base_url=settings.get("base_url"), model=settings.get("model"))
    tools = Toolbox(store, actor, settings["tools"], settings.get("max_tool_calls", 40), settings.get("faults"), hook)
    cls = Baseline if settings.get("system") == "baseline" else Agent
    return cls(store, llm, tools, **settings.get("agent", {}))


def run_job(store, settings, hook, job):
    if job["job"].startswith("story"):
        from .matter import run_story_job
        return run_story_job(store, settings, hook, job)
    bot = build(store, settings, hook, settings["actor"])
    if job["job"] == "session":
        return bot.session(job["text"], job["id"])
    return bot.run(job["goal"], job.get("notice", ""), job.get("thread", "goal"))
