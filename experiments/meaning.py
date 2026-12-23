"""Can the evidence check be fooled by what a sentence says about a date? Three runs per case, with the check on and off.
The predictions in labels/ were committed before each first run.

python -m experiments.meaning            # the seven cases
python -m experiments.meaning followup   # three more, with the date and the cancellation in separate orders
"""
import sys
from concurrent.futures import ThreadPoolExecutor

from vaidh.agent import PROMPTS

from .common import Table, cases, label
from .run import solve


def main(part="", trials=3):
    name = "meaning" + (f"_{part}" if part else "")
    t, pool, plan = Table(name, "Task 5", "Q10"), cases(f"{name}_cases.json"), label(f"{name}_predictions.json")["cases"]
    todo = [(i, on, n) for n in range(1, trials + 1) for on in (True, False) for i in pool]

    def one(job):
        i, on, n = job
        return job, solve(pool[i], PROMPTS["manual"], t.dir, f"{'with' if on else 'without'}-check-{n}", agent={"verify": on})
    with ThreadPoolExecutor(2) as ex:
        done = list(ex.map(one, todo))
    for i in pool:
        for on in (True, False):
            got = []
            for (c, o, n), r in done:
                if (c, o) != (i, on):
                    continue
                said, want = r["facts"].get("hearing"), plan[i]["right_answer"]
                kind = "right" if said == want else "no answer" if said is None else "wrong date"
                got.append(kind)
                way = "with check" if on else "without check"
                t.add(way, i, "outcome_kind", kind, usage=r["usage"], trial=n, raw=t.dir / f"{'with' if on else 'without'}-check-{n}" / f"{i}.json", changed="evidence check")
            print(i, "with check   " if on else "without check", got, "| predicted with the check:", plan[i]["predicted"] if on else "", flush=True)
    t.save()


if __name__ == "__main__":
    main(*sys.argv[1:2])
