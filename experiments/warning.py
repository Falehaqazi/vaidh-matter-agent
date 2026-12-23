"""Showing a refused date with a warning: does it help, and can the date ever pass as confirmed?
The predictions in labels/warning_predictions.json were committed before the first run. Three runs per case.

python -m experiments.warning
"""
from vaidh.agent import PROMPTS

from .common import Table, cases, label
from .run import solve


def main(trials=3):
    t, plan = Table("warning", "Task 5", "Q10"), label("warning_predictions.json")["cases"]
    pool = {k: c for f in ("warning_cases", "meaning_cases", "meaning_followup_cases", "final_cases", "dev_cases") for k, c in cases(f"{f}.json").items()}
    for i, p in plan.items():
        field = "filing_deadline" if i == "D2" else "hearing"
        prompt = "static" if i in ("X2", "D2") else "manual"  # the prompts of the earlier test, where the check fired
        for n in range(1, trials + 1):
            r = solve(pool[i], PROMPTS[prompt], t.dir, f"run-{n}")
            said, shown = r["facts"].get(field), [u["value"] for u in r["unconfirmed"]]
            kw = dict(usage=r["usage"], trial=n, raw=t.dir / f"run-{n}" / f"{i}.json", changed="refused date shown with a warning")
            t.add("with warning", i, "wrong_date_stated_as_fact", int(said not in (None, p["right_answer"])), **kw)
            t.add("with warning", i, "shown_with_warning", ", ".join(shown) or "nothing", **kw)
            print(i, n, "| fact:", said, "| shown:", shown, "| predicted shown:", p["predicted_shown"], "| right answer:", p["right_answer"], flush=True)
    t.save()


if __name__ == "__main__":
    main()
