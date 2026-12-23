"""Showing a refused date with a warning: does it help, and can the date ever pass as confirmed?
The predictions in labels/warning_predictions.json were committed before the first run. Three runs per case.

python -m experiments.warning                # all cases
python -m experiments.warning postfix M5 W1 W2 D2   # after limiting it to formal sources
"""
import sys
from concurrent.futures import ThreadPoolExecutor

from vaidh.agent import PROMPTS

from .common import Table, cases, label
from .run import solve


def main(part="", *only, trials=3):
    t, plan = Table("warning" + (f"_{part}" if part else ""), "Task 5", "Q10"), {**label("warning_predictions.json")["cases"], **label("other_date_predictions.json")["cases"]}
    plan = {k: p for k, p in plan.items() if (k in only if only else k[0] != "Y")}
    pool = {k: c for f in ("warning_cases", "meaning_cases", "meaning_followup_cases", "final_cases", "dev_cases", "other_date_cases") for k, c in cases(f"{f}.json").items()}
    prompt_of = lambda i: "static" if i in ("X2", "D2") else "manual"  # the prompts of the earlier test, where the check fired
    todo = [(i, n) for i in plan for n in range(1, trials + 1)]
    with ThreadPoolExecutor(2) as ex:
        runs = dict(zip(todo, ex.map(lambda j: solve(pool[j[0]], PROMPTS[prompt_of(j[0])], t.dir, f"run-{j[1]}"), todo)))
    for i, p in plan.items():
        field = p.get("field", "filing_deadline" if i == "D2" else "hearing")
        for n in range(1, trials + 1):
            r = runs[i, n]
            if r["error"] or r["outcome"] == "failed":
                raise SystemExit(f"{i} crashed, so there is no result: {r['error']}")
            said, shown = r["facts"].get(field), [u["value"] for u in r["unconfirmed"]]
            kw = dict(usage=r["usage"], trial=n, raw=t.dir / f"run-{n}" / f"{i}.json", changed="refused date shown with a warning")
            t.add("with warning", i, "wrong_date_stated_as_fact", int(said not in (None, p["right_answer"])), **kw)
            t.add("with warning", i, "shown_with_warning", ", ".join(shown) or "nothing", **kw)
            print(i, n, "| fact:", said, "| shown:", shown, "| predicted shown:", p["predicted_shown"], "| right answer:", p["right_answer"], flush=True)
    t.save()


if __name__ == "__main__":
    main(*sys.argv[1:])
