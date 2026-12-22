# First pass of the common cases

Kept as it was. Two things changed after it, so the numbers in `results/results.csv` come from a rerun.

- **Baseline:** my loop stopped it at 14 steps although it had a budget of 20 model calls, so it never got its "last turn" warning. That was unfair to it. It now uses the full budget and is told not to repeat a call.
- **Proposed agent:** it gave up on C06 because it picked the same wrong source twice. A source that fails the subject check is now left out of the second try.
