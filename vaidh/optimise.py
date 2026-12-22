"""Automatic prompt improvement: attribute a failure, propose an instruction, test it, keep or roll back.

Only the instruction text can change. Tools, checks, permissions, labels and the
model stay fixed. The optimiser sees development cases only.
"""
import json

from .llm import STR, SHORT, enum, obj

LAYERS = enum("planning", "memory", "context", "prompt", "tools", "reasoning")


def attribute(failure):
    """Rule-based first guess at which layer failed, from recorded events rather than from prose."""
    types = {t["type"] for t in failure["trace"]}
    errors = [t for t in failure["trace"] if t["type"] == "tool_result" and t["status"] != "ok"]
    if errors and "replan" not in types:
        return "tools"
    if any(t["type"] == "plan" and t["plan_errors"] for t in failure["trace"]):
        return "planning"
    if any(p.startswith("state.memory") for p in failure["failed"]):
        return "memory"
    if any(t["type"] == "check" and t["problem"] for t in failure["trace"]):
        return "reasoning"
    return "prompt"


def propose(llm, prompt, failures, rejected):
    lines = [f"- goal: {f['goal']}\n  answer given: {json.dumps(f['answer'], ensure_ascii=False)[:300]}\n  what was wrong: {f['failed']}\n  sources: {f['sources'][:500]}" for f in failures[:3]]
    out = llm.json("propose", "You improve the instructions of an assistant that extracts facts from legal sources. Write one new general instruction that would have "
                   "prevented the mistakes. Do not mention any value, name, id or date from the examples. Return JSON.",
                   f"CURRENT INSTRUCTIONS\n{prompt}\n\nMISTAKES\n" + "\n".join(lines) + (f"\n\nALREADY TRIED AND REJECTED\n{rejected}" if rejected else ""),
                   obj(cause=SHORT, layer=LAYERS, instruction=STR), 220)
    return out


def leaks(instruction, failures):
    """Refuse an instruction that smuggles in an answer."""
    import re
    vals = {str(v) for f in failures for v in f["answer"].values() if v} | set(re.findall(r"\d{4}-\d{2}-\d{2}|\d{2,}", " ".join(f["sources"] for f in failures)))
    return [v for v in vals if len(v) > 2 and v.lower() in instruction.lower()]


def decide(before, after):
    """Keep only if more checks pass and nothing that passed before now fails."""
    broke = [k for k in before if before[k] and not after[k]]
    gained = [k for k in before if after[k] and not before[k]]
    return {"keep": bool(gained) and not broke, "gained": gained, "regressions": broke,
            "regression_rate": f"{len(broke)}/{sum(before.values())}"}
