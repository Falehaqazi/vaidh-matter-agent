"""One small client for any OpenAI-compatible chat endpoint, with JSON-schema output.

The default target is a local llama.cpp server. Every request is written to the
run database, including failed ones, and counted against the case budget.
"""
import json
import re
import threading
import time
import unicodedata
import urllib.request

from . import config


COMPACT = " Write the JSON on one line without extra spaces."


class BudgetExceeded(RuntimeError):
    pass


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def arr(item, n=8):
    return {"type": "array", "items": item, "maxItems": n}


def enum(*v):
    return {"type": "string", "enum": list(v)}


def tidy(v):
    """Small models sometimes try to close the JSON, or start the next field, from inside a string. Cut that tail off and drop items with no words in them."""
    if isinstance(v, str):
        cut = re.split(r"```|\]?\}\s*[\]}]|\}\s*\{|\w+_\w+\"?\s*:\s*\"", v)[0]
        return cut if cut == v else cut.rstrip(" ,;\"'{}[]")
    if isinstance(v, list):
        return [t for t in map(tidy, v) if not (isinstance(t, str) and not re.search(r"\w", t))]
    return {k: tidy(x) for k, x in v.items()} if isinstance(v, dict) else v


STR = {"type": "string", "maxLength": 300}
SHORT = {"type": "string", "maxLength": 80}
BOOL = {"type": "boolean"}
NULLSTR = {"anyOf": [{"type": "string", "maxLength": 160}, {"type": "null"}]}


class LLM:
    def __init__(self, store, max_calls=20, model=None, base_url=None, temperature=0.0, seed=7):
        self.store, self.max_calls = store, max_calls
        self.model, self.base = model or config.LLM_MODEL, base_url or config.LLM_BASE_URL
        self.temperature, self.seed = temperature, seed
        self.base_count = store.usage()["model_calls"] if store.meta("budget_scope") == "request" else 0
        self.lock = threading.Lock()

    @property
    def used(self):
        return self.store.usage()["model_calls"] - self.base_count

    @property
    def left(self):
        return self.max_calls - self.used

    def json(self, purpose, system, user, schema, max_tokens=500):
        """Return a dict that fits `schema`. One retry if the reply was cut off or malformed."""
        user = unicodedata.normalize("NFKC", user)  # the client PDFs contain "fi" ligatures
        err = None
        for attempt in range(2):
            with self.lock:
                if self.left <= 0:
                    raise BudgetExceeded(f"{self.max_calls} model calls used")
                row = self._reserve(purpose if attempt == 0 else purpose + ":retry", system, user)
            text, err = self._send(row, system, user, schema, max_tokens + 150 * attempt)
            if err is None:
                try:
                    return tidy(json.loads(text))
                except ValueError as e:
                    err = f"bad json: {e}"
        raise RuntimeError(f"model call failed for {purpose}: {err}")

    def _reserve(self, purpose, system, user):
        with self.store.lock:
            cur = self.store.db.execute(
                "INSERT INTO llm_calls(at,purpose,model,input_tokens,output_tokens,seconds,ok,request) VALUES(?,?,?,0,0,0,0,?)",
                (time.time(), purpose, self.model, json.dumps({"system": system, "user": user}, ensure_ascii=False)))
            return cur.lastrowid

    def _send(self, row, system, user, schema, max_tokens):
        body = {"model": self.model, "temperature": self.temperature, "seed": self.seed, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system + COMPACT}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}
        if "127.0.0.1" in self.base or "localhost" in self.base:
            # Gemma sometimes opens its hidden thinking channel even when the template turns thinking off, and then
            # spends the whole token limit there. A zero thinking budget closes the channel at once.
            # The mild penalty over a short window stops loops inside a JSON string.
            body.update(chat_template_kwargs={"enable_thinking": False}, thinking_budget_tokens=0, repeat_penalty=1.05, repeat_last_n=48)
        head = {"Content-Type": "application/json"}
        if config.LLM_API_KEY:
            head["Authorization"] = "Bearer " + config.LLM_API_KEY
        t = time.time()
        text, usage, err = "", {}, None
        try:
            req = urllib.request.Request(self.base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), head)
            with urllib.request.urlopen(req, timeout=config.LLM_TIMEOUT) as r:
                out = json.load(r)
            text, usage = out["choices"][0]["message"]["content"] or "", out.get("usage", {})
            if out["choices"][0].get("finish_reason") == "length":
                err = "cut off at max_tokens"
                text = text or "hidden thinking: " + str(out["choices"][0]["message"].get("reasoning_content"))
        except Exception as e:  # network, timeout, HTTP error: recorded, then retried once
            err = f"{type(e).__name__}: {e}" + (" " + e.read(300).decode("utf-8", "replace") if hasattr(e, "read") else "")
        with self.store.lock:
            self.store.db.execute(
                "UPDATE llm_calls SET input_tokens=?,output_tokens=?,seconds=?,ok=?,response=? WHERE seq=?",
                (usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), time.time() - t,
                 int(err is None), text if err is None else f"[{err}] {text}", row))
        return text, err
