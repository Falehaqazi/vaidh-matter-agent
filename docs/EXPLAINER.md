# What every file does, in plain words

Read this with the code open. Each part ends with a question you should be able to answer out loud.

## The idea in one paragraph

A small language model reads and writes text. Ordinary Python decides everything that must not go wrong: who may see a document, which source is current, whether an approval still covers an action, and whether a write already happened. The model proposes, the code checks, the database remembers.

## The two ways in

| File | What it does |
| --- | --- |
| `agent.py` | The proposed system, as the lab's checker calls it: one case file in, one JSON result out. |
| `baseline.py` | The same, for the single-agent baseline. |
| `app.py` | The Streamlit screen. It holds no logic of its own. Buttons call the same classes the command line uses. |

## The engine: `vaidh/`

**`config.py`** reads settings from the environment: where the data is, which model server to call.

**`store.py`** is the memory of a run, one SQLite file. Documents, facts, tasks, approvals and proposals are all rows in one table called `records`, so one permission check covers them all. A second table, `ledger`, lists writes that really happened. Nothing in the code ever edits or deletes a ledger row. That is why "was it saved twice?" has a definite answer.
*Ask yourself: why is the ledger separate from the calendar?*

**`policy.py`** holds the trust rules. `can_read` checks organisation, matter and visibility, and all three must pass. `superseded_by` decides whether a newer source replaces an older one. An email can never replace a court order, however recent it is. `approval_problem` returns the reason an approval does not cover a write, or nothing if it does.
*Ask yourself: why does this file not mention the model at all?*

**`tools.py`** is the only door to the data. Every call is logged. `t_apply_action` checks the approval twice: once at the start and once at the last moment before writing, because a new court notice can arrive in between. Faults (a tool that is down, a write that times out) are simulated here, so the model cannot know about them in advance.

**`harness.py` and `worker.py`** are two processes. The supervisor owns the script of events. The worker runs the agent. When a case says "restart", the supervisor kills the worker with SIGKILL, so no clean-up code runs, and starts a new one that knows only what is in the database.
*Ask yourself: what would be wrong with restarting inside the same process?*

**`jobs.py`** builds the right agent from the settings and runs one job.

**`llm.py`** is the only file that talks to a model. It asks for JSON that fits a schema, records every call including failed ones, and stops at the call budget. It also cleans "fi" ligatures out of the text. The client PDFs contain them, and they sent this model into a loop.

**`fields.py`** lists the facts an answer can contain and how to check them. `grounded` asks whether the value is really in the cited text. `off_subject` asks whether the sentence holding the value is about the right thing. "10 days" can be in the source and still be about payment, not notice.

**`agent.py`** is the proposed agent, a LangGraph graph:

`gather -> plan (only if needed) -> work -> verify -> act -> finish`

- *gather* reads documents. If search is down, it finds another tool from the tool descriptions.
- *plan* splits a bigger request into tasks. `check_plan` repairs bad dependencies and drops repeated work.
- *work* runs tasks that do not depend on each other at the same time. If a document arrives in the middle, only tasks built on a replaced source run again.
- *verify* checks each value in code and gives the model one chance to fix a mistake.
- *act* first looks for a receipt, then writes. After a timeout it looks again before trying again.
- LangGraph saves a checkpoint after each node, so a killed worker continues where it stopped.

*Ask yourself: in C10, which line stops the second write?*

**`baseline.py`** is one loop: pick a tool, read the result, repeat until "finish". Same tools, same model, same permission checks. No planner, no verifier, no receipt check.

**`casefile.py`** runs one benchmark case: loads the starting state, applies events in order, exports the result from the database and counts policy violations from the trace.

**`library.py`** is the court library. `passages` searches chunks with keywords and saved vectors together, then finds the best run of whole sentences in the clean text, so every quotation has exact positions. `cited_by` follows the citations output to other judgments we hold. `citing` reads it backwards.
*Ask yourself: where does the query vector come from when the bge-m3 encoder is not installed?* (The average of the best keyword hits' saved vectors.)

**`investigate.py`** has the three research strategies. They share one verifier, so a difference in results comes from how they look for evidence.

**`orchestrate.py`** has the four ways of organising a request for Task 1.

**`memory.py`** has the four memory policies for Task 2. The structured one stores a row per fact with its source. When a source is replaced, its facts retire. When a source is deleted, its facts are blanked, so they cannot come back.

**`lessons.py`** keeps general lessons from past runs. A lesson with a number or a name in it is refused, because it would be a copied answer. A lesson that keeps failing to help is retired.

**`matter.py`** runs the connected client matter: picks capabilities for a request, builds the comparison, research note and brief, saves proposals, executes approvals, recovers after a crash. `observe` is where reactive, proactive and adaptive differ.

**`story.py`** plays the supplied event script. Future documents stay in this process until they are due.

**`evaluators.py`** has four ways to judge a finished run. **`optimise.py`** proposes and tests changes to the instruction text.

**`prompts/`** holds the exact text of each prompt version.

## Everything else

- `experiments/run.py` runs each comparison and writes one table per experiment. `experiments/common.py` holds the result table and the checker rules. `experiments/memory_phase.py` runs one memory phase in its own process. `experiments/traces.py` builds the frozen traces for the evaluator test.
- `cases/` has my own test cases. `labels/` has the expected answers. Only the experiment scripts open `labels/`; the agent never does.
- `results/` has the tables and the raw runs behind them.
- `tests/` checks the rules that must hold whatever the model says. They need no model.
