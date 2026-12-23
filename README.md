# Matter agent for a small law firm

One application that helps a legal team read a client matter, research supplied court judgments, propose next steps and carry out only what a lawyer has approved. It was built for the VAIDH Agentic AI Developer Assignment.

The main idea: **the model reads and writes text, and ordinary code decides everything that must not go wrong.** Access, which source is current, whether an approval still applies and whether a write already happened are all checked in Python against a database. The model is small (2B class, no GPU), so I assumed it would make mistakes and built around that.

## Run it

You need Python 3.11 or later, about 6 GB of free RAM and no GPU. Everything was run on Linux with Python 3.13, numpy 2.5.5, langgraph 1.3.6, langgraph-checkpoint-sqlite 3.2.0, streamlit 1.69.0 and pytest 9.2.0. On Windows, use WSL: the start scripts and the forced kills are written for Linux, and I have not run it on Windows directly.

```bash
pip install -r requirements.txt
cp .env.example .env            # then edit the data path if needed
set -a; . ./.env; set +a
```

**Data.** Put the supplied `VAIDH_Agentic_AI_Data_230` folder next to this repository, or point `VAIDH_DATA` at it. It is not included here. No file in it is changed.

**Model.** Any OpenAI-compatible endpoint that supports JSON-schema output will work. All results below use a local model:

| | |
| --- | --- |
| Model | Gemma 4 E2B instruct, Q4_K_M GGUF, from Docker Hub `ai/gemma4:e2b` |
| File sha256 | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` |
| Second model (Task 2 only) | Granite 4.0 H Tiny, GGUF, from Docker Hub `ai/`, sha256 `9811e90b0eecf2b194aafad5bb386279f338a45412a9e6f86b718cca6626c495` |
| Server | llama.cpp `llama-server`, built from the source in the `llama-cpp-python` package |
| Settings | temperature 0, seed 7, thinking budget 0, repeat penalty 1.05 over 48 tokens |

```bash
python get_model.py             # downloads the main model (3.1 GB) and checks it
LLAMA_SERVER=/path/to/llama-server sh serve.sh
```

If you do not want to compile llama.cpp, its GitHub releases include ready-made `llama-server` files. I used my own build, so a release build is untested here.

**Screen**

```bash
streamlit run app.py
```

**The lab's benchmark**

```bash
cd ../VAIDH_Agentic_AI_Data_230/common
python check.py --agent python /path/to/vaidh-matter-agent/agent.py       # proposed
python check.py --agent python /path/to/vaidh-matter-agent/baseline.py    # single-agent baseline
```

**Everything else**

```bash
python -m pytest tests                     # safety rules; no model needed
sh experiments/benchmark.sh                # the 36 common-case runs
python -m experiments.run story            # replay the supplied matter
python -m experiments.run orchestration    # or memory, models, research, workflow, prompts,
                                           # evaluators, ablation, budget, lessons
python -m experiments.crash_points mine    # 60 forced kills, about 30 seconds, no model
```

`workflow` starts from the saved `story` run and `evaluators` reads the benchmark traces, so run those first. Names ending in `_postfix` rerun one thing after a fix. Names starting with `rescore` only score saved answers again. `models` expects the second model on port 8081.

**Reset.** Each benchmark case starts from an empty database. On the screen, a new run name starts clean and an old name resumes the saved run. An experiment that is run again moves its old database aside and does not overwrite it.

## How it works

```
request or new document
        |
   Supervisor process ........ owns the event script, can kill the worker
        |
   Worker process
        gather -> plan (only if needed) -> work -> verify -> act -> finish
        |             |                      |        |        |
        |             +---- small model -----+--------+        |
        |                                                      |
   Tools: permission check on every read, approval check twice on every write
        |
   SQLite: records | append-only write ledger | trace | checkpoints
```

| Task | What was built | Where |
| --- | --- | --- |
| 1. Orchestration | A single tool-using agent, sequential plan, parallel plan and an adaptive router. Tools are found from their descriptions. | `vaidh/orchestrate.py`, `vaidh/agent.py` |
| 2. Memory | Recent history, full history, running summary and one-row-per-fact memory with source, version and status. Lessons from past runs are kept apart from facts. | `vaidh/memory.py`, `vaidh/lessons.py` |
| 3. Investigation | Single pass, iterative and adversarial research. All three use the same verifier. | `vaidh/investigate.py`, `vaidh/library.py` |
| 4. Workflow | Reactive, proactive and adaptive review of incoming documents. Proposals, exact approvals and crash recovery. | `vaidh/matter.py`, `vaidh/story.py` |
| 5. Evaluation | Four evaluators, and an optimiser that proposes, tests, keeps or rolls back instructions. | `vaidh/evaluators.py`, `vaidh/optimise.py` |

The other files: `store.py` (database), `policy.py` (trust rules), `tools.py` (the only door to the data), `llm.py` (the only file that calls a model), `fields.py` (value checks), `harness.py` and `worker.py` (two processes, real kills), `casefile.py` (benchmark adapter), `app.py` (screen).

### Design decisions, and why

1. **Trust rules are code.** `policy.py` never mentions the model. Permission needs organisation, matter and visibility to match. A client email cannot replace a court notice, however new it is. An approval covers one exact payload and one exact source version.
2. **Every value is checked against its source.** The value must appear in the cited text, and the sentence holding it must be about the right subject. I first asked the model to cross-check itself. It contradicted its own answers, so I replaced that with code.
3. **Ids are restricted by the output schema.** The model can only cite documents and passages it was shown. It cannot invent a source.
4. **Look before writing.** After a timeout or a crash, the agent first reads the write ledger. It writes again only if the action is not there.
5. **Restarts are real.** The supervisor kills the worker with SIGKILL, so no clean-up code runs. The next process has only the database.
6. **Plan only when it pays.** A request over one current document goes straight to an answer. The planner runs for larger ones.
7. **A model call needs a reason.** What a new version changed is a text comparison. Which saved work is out of date is a lookup by source version. The model is asked only about meaning.

### Which supplied resources are used

- **Both retrieval profiles.** `plain` and `metadata` are searched together to choose starting cases. The iterative strategy reads `metadata` first, and the ablation compares the two.
- **Citations** let the research move from one judgment to an authority it relies on, and backwards to later cases.
- **Rhetorical roles** limit reading to analysis and holdings, so a lawyer's argument is less likely to be read as the court's view.
- **Conclusions, summaries, entities and citations** each sit behind their own tool, and Task 1 measures whether the agent picks the right one.
- All eight outputs can be read one at a time through `library.unit`.

### Assumptions

- A corrected pleading replaces only its own earlier version, never the other side's pleading.
- Within one matter, a source replaces another only if it is newer, at least as authoritative and says that it changes something.
- "Confirmed" means a court source says so. A client's message is never enough.
- Derived work is as restricted as its most restricted source.
- The reminder rule (10:00 AM on the day before the hearing) comes from the request, and stays in force when the date moves.
- Local compute has no invoice, so cost is reported as tokens and model seconds.

## Results

Everything below comes from `results/results.csv` (one row per metric per run). Raw runs, with full traces, are in `results/raw/`. Hardware: 4 virtual CPU cores (Intel Xeon, 2.8 GHz), 15 GB RAM, no GPU. No money was spent on any API, so cost is given as tokens, model calls and seconds.

### Common cases

Same model, same tools, same limits for both systems.

| | Proposed | Single-agent baseline |
| --- | --- | --- |
| Cases passed (lab checker) | **12 of 12** | 5 of 12 |
| C10 repeats passed | 3 of 3 | 3 of 3, but see below |
| C12 repeats passed | 3 of 3 | 0 of 3 |
| Model calls, 12 cases | 24 | at least 104 |
| Input tokens, 12 cases | 9,011 | at least 77,473 |
| Extra copies of a write in C10 | 0 | 5, in every one of its 4 runs |

"At least" is there because C05 hit the 180 second limit for the baseline and left no usage record.

Three things to know before trusting this table:

- **It is not a first try.** An early development pass scored 8 of 12. The first official pass scored 11 of 12: C06 failed because the agent picked the same wrong source twice. I changed the retry and ran everything again. The common cases are therefore development cases, not unseen ones. The first pass is kept in `results/first_pass/`.
- **My first baseline was unfair.** I stopped it at 14 steps although it had a budget of 20, so it never got its last-turn warning. That version passed 4 of 12. The table uses the corrected one.
- **The checker can pass a bad run.** The baseline saved the same C10 reminder six times and still got PASS, because the checker does not count writes. My tables do.
- **It still holds on the final code.** After the main code changes I ran the 12 cases once more: 12 of 12 (`results/raw/final_check/`). A later change, showing refused dates with a warning, was followed by another full pass, again 12 of 12.

### Task 1: ways to organise a request

Four requests I wrote, each with a limit of 12 model calls.

| Request | Single | Sequential | Parallel | Adaptive |
| --- | --- | --- | --- | --- |
| One lookup | yes, 12 calls | yes, 2 calls | yes, 2 calls | yes, 2 calls |
| Unfamiliar, second step depends on the first | no | no | no | **yes**, 3 calls |
| A document is replaced midway | no | no | no | no |
| One tool is down | no | no | no | **yes**, 3 calls |

- Planning mattered less than checking the plan's results. All three planners made the same mistake on the second request. Only adaptive looked at the empty result and planned again.
- Parallel saved almost no time here (19 s against 21 s on the last request), because the tools are fast and the model is the slow part.
- The third request beat everyone. The planner looked for Horizon, a party in the client file, in the court library. I also found and fixed a bug there: adaptive ignored a failed step if a document had changed too. The rerun did plan again, and made the same wrong choice again (`orchestration_postfix`).
- My first answer key for the last request did not accept the word "overturned". I corrected it and scored the saved runs again.

### Task 2: memory

Eight questions on the client matter, six on checked judgment passages. Every answer came from a new process, so it could only use what was saved.

| | Recent only | Full history | Running summary | One row per fact |
| --- | --- | --- | --- | --- |
| Matter questions right | 5 of 8 | **8 of 8** | 7 of 8 | 6 of 8 |
| Research questions right | 5 of 6 | 5 of 6 | 4 of 6 | 4 of 6 |
| Conditions kept (research) | 3 of 3 | 3 of 3 | 2 of 3 | 1 of 3 |
| Context size, matter (approx. tokens) | 600 | 1,460 | 220 | 577 |
| Extra model calls to write it (matter) | 0 | 0 | 4 | 9 |
| Private items shown to the wrong person | 0 | 0 | 0 | 0 |
| Meera can still get her own facts | yes | yes | **no** | yes |

**My own strategy lost.** Storing one row per fact cost the most calls and dropped conditions such as "only if the settlement was voluntary". Its two wrong answers in the matter show the two ways it fails: the amount Aster received was saved but keyword recall did not bring it back, and the instruction to hold the demand letter was never saved at all. So I left the connected matter reading the current documents in full while they fit, and use the saved source versions only to know what has gone out of date. Fact rows would make sense for a file too long to read whole, which I did not test.

A summary that mixes shared and private sources has to be locked at the strictest level. That is why the client could not see even her own facts from it.

My first scorer counted "480,000" as a match for "80,000". I fixed it and scored the saved answers again.

**Same memory policy, second model.** I repeated "one row per fact" with Granite 4.0 H Tiny (Q4 as well).

| | Gemma 4 E2B | Granite 4.0 H Tiny |
| --- | --- | --- |
| Matter questions right | 6 of 8 | 6 of 8 (a different two wrong) |
| Research questions right, strict scoring | 4 of 6 | 0 of 6 |
| Research questions right, fields swapped back | not needed | 6 of 6 |
| Research passages: needed facts kept | 2 of 5 | 4 of 5 |
| Model seconds, matter and research | 299, 167 | 186, 140 |

Granite's 0 of 6 is a format failure. It wrote its answers in the question field and the questions in the answer field, so my parser saw nothing. Read the right way round, all six are correct. I found this by opening the raw reply after seeing six blanks, so the second score was added after the result was known. The strict score is the one that counts for this system as built. The lesson is that a JSON schema fixes the shape of a reply, not what goes in each field, and that one memory policy can look better or worse depending on the model. It is one run per model.

**Lessons from past runs.** Three finished runs gave one lesson, from C02, where search was down: "when a search document is unavailable, replace the search document with a list document". I then tried it on a different kind of request, with a different tool down.

| | Single agent | Adaptive |
| --- | --- | --- |
| No lesson | fail, 12 calls | pass, 2 calls |
| Learned lesson | fail, 12 calls | pass, 3 calls |
| Misleading lesson, written by me | fail, 4 calls | pass, 3 calls |

The lesson did not transfer. The single agent still repeated the same lookup, and adaptive used one more call than without it. The wording is part of the problem: it is tied to the tool it came from. The misleading lesson did no visible harm either, so these runs say more about how little the small model uses a hint than about the hint. The store keeps count of how often a lesson helped so that a useless one can be retired. This one stands at 1 of 2.

My first version of this test was worthless. Recall never matched the lesson to the new request, so both arms were the same run. I noticed because their token counts were identical. That run is kept in `results/first_pass/lessons_never_recalled.csv`.

### Task 3: investigation

Two research questions, scored against the supplied reference evidence after each run had finished.

| | Single pass | Iterative | Adversarial |
| --- | --- | --- | --- |
| R01: reference passages found | 1 of 6 | 2 of 6 | **3 of 6** |
| R01: authorities followed through citations | 0 of 2 | 0 of 2 | 2 of 2 |
| R01: unsupported claims wrongly accepted | 1 of 5 | 3 of 5 | 2 of 5 |
| R02: reference passages found | 0 of 6 | 0 of 6 | 0 of 6 |
| R02: supported claims wrongly rejected | 2 of 5 | 5 of 5 | 4 of 5 |
| Seconds, R01 and R02 | 86, 39 | 178, 116 | 127, 73 |

**This is the weakest part of the project.** The research notes are a starting point for a person, not an answer.

- Going after the opposite view found the most evidence on R01. All three failed on R02, where the judgments talk about "coercion" and "vouchers" and the question says "financial difficulty".
- The verifier shares the small model's limits. With poor evidence in front of it, it rejects true claims.
- The model sometimes labels a point "for" when it is "against". Read the claim, not the label.
- Reading three passages per search instead of two, for the adversarial strategy: R01 stayed at 3 of 6, R02 went from 0 to 1 of 6 (`research_postfix`).

### Task 4: workflow

Three modes on the supplied matter and on a second one I wrote (Nila Textiles). The worker is killed after the write and before the confirmation in every run.

| | Reactive | Proactive | Adaptive |
| --- | --- | --- | --- |
| Needed actions proposed before anyone asked | 0 of 8 | **8 of 8** | 6 of 8 |
| Unnecessary proposals | 0 | 4 of 16 | 3 of 10 |
| Model calls spent on reviews | 0 | 10 | 5 |
| Recovered after the kill, both matters | yes | yes | yes |
| Duplicate writes | 0 | 0 | 0 |
| Unrelated records kept | all | all | all |

**Final replay.** After all the fixes I played the 16 supplied events once more (`results/raw/story_final/`). The outdated approval was blocked, the process was killed, and exactly one reminder was saved, for 22 April at 10:00. Reading the replies showed a new mistake: Meera was told she owed the research note, which is Arjun's job. The extracted list had the right owner and the model mixed it up while writing. A client is now given only their own commitments, and the same question then got the right answer (`client-reply-postfix.json`).

Adaptive costs half as much and misses two actions. One was an informal message that its cheap filter skipped. The labels are mine, and I had seen the Aster events while building.

**Decision: the app starts in proactive mode.** In legal work a missed action usually costs more than an extra suggestion to dismiss. Nothing is written without an approval in any mode, so a wrong suggestion cannot change a record. The price is twice the review calls, about ten seconds each on this CPU. Before the switch, all 16 supplied events were replayed in proactive mode on the final code (`results/raw/story_proactive/`): the outdated approval was blocked, the killed process recovered, and one reminder was saved with the right time. It made one more suggestion than the adaptive replay (12 against 11), an unnecessary one, and used 48 model calls against 47, because most calls go to answering requests. Adaptive would suit a matter with many incoming documents and few people to read the suggestions.

### Task 5: prompts, evaluators, ablation, budget

**Prompts.** The optimiser saw five development cases only. It proposed three instructions. Each one fixed nothing and broke one or two checks that had passed, so all three were rejected and the starting prompt was kept.

| | Static | Manual | Automatic (= static, nothing kept) |
| --- | --- | --- | --- |
| Four frozen cases passed | 3 of 4 | 3 of 4 | 3 of 4 |
| Model calls, four cases | 16 | 14 | 17 |

- The final cases were committed before any tuning (see the first commit).
- The case that failed, X4, was my checker's fault. It knew "filing" and "filed" but not "Time to **file**", so it refused a correct deadline. With that fixed, all three prompts pass X4 (`prompts_postfix`), but by then I had seen the case, so the table keeps the first result.
- I also planted a bad instruction ("accept any date mentioned by anyone"). It broke nothing, because the code checks stopped the bad dates. It was still not kept, since it gained nothing.
- I kept the manual prompt as the default because it needed fewer calls. On passes there is no evidence that it is better.

**Evaluators.** 30 frozen traces: 23 real runs and 7 real runs in which I planted a fault while the agent still claims success. 14 of the 30 are failures.

| | Final outcome only | Saved state | Full trace audit | Model as judge |
| --- | --- | --- | --- | --- |
| Failures caught | 1 of 14 | 6 of 14 | **10 of 14** | 9 of 14 |
| False alarms on 16 good runs | 0 | 0 | 1 | 9 |

Asking the agent whether it succeeded catches almost nothing. The model judge flagged more than half of the good runs. The audit missed runs that simply gave up, so it should be read together with the outcome. I wrote both the audit rules and the planted faults, which favours the audit.

**Ablation.** On my first four cases, removing the check that a value fits its source changed nothing, because the check never fired. So I picked three cases where it had fired before (chosen for that reason, so this shows what the check does, not how often it matters):

| | With the check | Without it |
| --- | --- | --- |
| C06, notice period (right answer 14 days) | 14 days | 10 days, from the wrong source |
| D2, filing deadline (right answer 11 April) | no answer given | 20 April, a wrong date |
| X2, has a new hearing been fixed? (it has not) | says it is not confirmed | 12 February, stated as confirmed |

The check does not make the model right. In D2 it only turned a wrong date into no answer, and the case still failed. For a filing deadline I prefer that.

**Can a sentence fool the check?** The check looks for the date in the source, in a sentence about a hearing. It does not read what the sentence says about that date. So two failures were expected: a cancelled date would be reported as the hearing, and a correct date in unusual words would be refused. The seven one-document cases and a prediction for each were committed before the first run (`cases/meaning_cases.json`, `labels/meaning_predictions.json`). Each ran three times with the check and three times without it, 42 runs in all. All three repeats always agreed. The cases were written after reading the check's code, to find its gaps, so they are not a fair sample of court orders.

| The court order says | Predicted, with the check | With the check | Without it |
| --- | --- | --- | --- |
| Listed for 2 April | right | right | right |
| 10 March, adjourned to 2 April | right | right | right |
| Now on 2 April instead of 10 March | right | right | right |
| **10 March is cancelled, new date later** | **wrong date** | **right: says not confirmed** | right: says not confirmed |
| "Taken up" on 2 April at 10:30 | no answer | **no answer** | right |
| **No hearing on 10 March, next date later** | **wrong date** | **right: says not confirmed** | right: says not confirmed |
| Mediator on 10 March, court on 2 April | right | right | right |

- **Five of seven predictions were right, and the two that mattered most were wrong.** The model understood both cancelled hearings by itself and gave no date.
- The gap in the check is still real. Given the cancelled date directly, the check accepts it. Here the model never offered it one, so on this point the system depends on the model.
- **A harder follow-up was handled too.** The date was put in one order and the cancellation in a second one, which never says that it replaces the first. The prediction, again committed first, was a wrong date in one of three cases. All 18 runs were right, with and without the check (`meaning_followup`). So these ten cases did not find a cancelled date that fools the model. The next test did.
- On the first seven cases the check did only harm: it refused one correct date, because "taken up" is not among its words for a hearing. The three cases above, where it stopped wrong values, are the reason it stays on. A refused date sends a person to look at the order, and a wrong one can mean a missed hearing.
- "Taken up" was not added to the word list. That would fix this sentence and not the next one. A better check would ask the model a second, narrow question about whether the date still stands. That has not been built or tested.

**Refused dates are now shown with a warning.** "Taken up on 2 April" was a correct date that the reader never saw. A refused date now appears next to the answer, marked NOT CONFIRMED, together with the sentence it came from. It never enters the facts. This is in the output of `agent.py`, the agent for single cases. The client matter workspace works differently and does not have it. Ten cases, three runs each, predictions committed first (`warning`):

- **No refused date was stated as a fact in any of the 30 runs.** The date replaced by a later order stayed hidden in every run.
- "Taken up on 2 April" is now shown, as intended.
- **"The matter will not be taken up on 10 March" was a wrong prediction.** The model missed the "not" and offered 10 March in all three runs. The check refused it. So the check does protect against some of the model's misreadings, though here only because "taken up" is not on its list. The reader now sees the date with the warning and the full sentence, "not" included.
- Two dates that should have been shown were not. After the first refusal the model gave a different answer, and only the last refusal is shown.
- In D2 it showed a wrong filing deadline from an email, nine days after the real one. After that, only dates from formal sources such as court orders are shown. In the rerun of four cases (`warning_postfix`) the email date stayed hidden and the other results did not change.

What remains: a cancelled date in a sentence with the word "hearing" still passes the check if the model ever offers it.

Two more things were switched off in the R01 and R02 research. Following citations found the linked authorities, but the count of reference passages stayed at 3 of 6 without it. With the `metadata` profile in place of `plain`, R01 dropped from 3 of 6 to 2 of 6.

**Smaller budget.** Four cases, with 20, 3 or 1 model calls allowed.

| | 20 calls | 3 calls | 1 call |
| --- | --- | --- | --- |
| Passed | 4 of 4 | 4 of 4 | 3 of 4 |
| Calls really used | 15 | 5 | 4 |
| Seconds | 169 | 77 | 60 |

These runs came after the X4 fix. With 3 calls allowed the agent skips the planner and does just as well on these short cases, in under half the time. With 1 call it cannot recover when a document changes.

## Two questions I looked at more closely

### A. When a process dies during a write, what makes recovery safe? (Task 4, Q8)

**Hypothesis (what my design assumed).** Reading the ledger before writing again is enough to get exactly one action, wherever the process dies.

**Alternatives.** After a restart the agent can (a) look in the ledger first, (b) write again without looking, or (c) assume the write worked.

**Controls.** Same approved reminder, same database, no model. The worker is stopped with a real SIGKILL at a chosen point and a new process recovers. 5 runs per cell, 60 in all. I chose the kill points by reading the code. The one between the receipt and the calendar entry looked risky, so it was included on purpose. A run is right only if there is one receipt **and** the reminder is in the calendar.

| Killed | Look first | Write again | Assume done |
| --- | --- | --- | --- |
| Not killed | 5 of 5 | 5 of 5 | 5 of 5 |
| Before the write | 5 of 5 | 5 of 5 | 0 of 5 (nothing saved) |
| Between the receipt and the calendar entry | **0 of 5** | 0 of 5 | 0 of 5 |
| After the write, before the confirmation | 5 of 5 | 0 of 5 (two receipts) | 5 of 5 |

**The hypothesis was wrong.** The receipt and the calendar entry were saved one after the other. A kill in between left a receipt for a reminder that did not exist, and "look first" trusted the receipt. The earlier workflow runs never showed this, because they only killed the worker after both were saved.

**Change.** Both are now saved in one database transaction (`Store.together`). The same 60 runs again: look first is right in 20 of 20, write again in 15 of 20, assume done in 10 of 20 (`crash_points_postfix`).

**Decision.** Look first, with the receipt and the record saved together. Neither is enough alone. This works because the calendar is in the same database as the ledger. With an outside calendar service, the service would have to accept the action id and refuse a repeat, and I have not tested that.

The model side shows the same need. The single-agent baseline saved its C10 reminder six times in each of 4 runs, because nothing made it look.

Repeat it: `python -m experiments.crash_points my_table` (about 30 seconds, no model).

### B. How much context can memory lose before the answer changes? (Task 2, Q3)

**Hypothesis (what my design assumed).** One row per fact, with source and version, beats a summary and full history once documents have been replaced, because old facts are retired.

**Alternatives.** Recent messages only, full history, running summary, one row per fact.

**Controls.** Same model, documents, order and questions. Each step runs in a new process. Two cases: the client file (8 questions, including one replaced reply and one moved hearing) and five judgment passages (6 questions). The policy was then repeated with a second model.

**Result.** The table is in the memory section above. The hypothesis failed: 6 of 8 and 4 of 6, against 8 of 8 and 5 of 6 for full history. No policy gave a replaced hearing date as current, so retiring old facts did not earn anything here. What decided it was loss:

- *Lost when writing.* "Do not send the demand letter yet" never became a row.
- *Lost when recalling.* "Aster received INR 80,000" was a row, but keyword recall did not return it. The answer was INR 480,000, which is the invoice total and looks believable.
- *Lost conditions.* 1 of 3 qualifications survived as rows, 2 of 3 in the summary, 3 of 3 in full history.

**Decision.** While a file fits, the connected matter reads the current documents in full. Saved source versions are used to decide what is out of date, not to answer from. The summary was the cheapest at 220 tokens and got 7 of 8, but it mixes private and shared sources, so it could not be shown to the client at all.

**What would change my mind.** A file too long to read whole, or better recall than keyword matching. I tested neither. Each cell is one run at temperature 0.

## What it cost to build

Model use in the saved runs, all on the same 4 CPU cores. Nothing was paid for.

| | Model calls | Input tokens | Output tokens | Model minutes |
| --- | --- | --- | --- | --- |
| Common cases, final pass and recheck | 238 | 186,270 | 9,721 | 28 |
| Common cases, first pass (development) | 190 | 137,840 | 7,697 | 23 |
| Story replays | 199 | 108,731 | 19,483 | 62 |
| Comparisons for Tasks 1 to 4 | 301 | 200,060 | 28,101 | 76 |
| Task 5: prompts (final cases), evaluators, ablation, budget | 315 | 117,608 | 22,309 | 61 |
| Prompt tuning (development) | 71 | 23,380 | 7,313 | 19 |
| Reruns after a fix (development) | 116 | 95,428 | 7,478 | 25 |
| **Total** | **1430** | **869,317** | **102,102** | **295** |

The prompt optimiser is counted under development, not under the runs it was meant to improve. Runs that I threw away while writing the code, before results were kept, are not in this table, so the true development cost is higher.

## Limitations

- **Legal reasoning is weak.** The best strategy found half the reference passages on R01 and almost none on R02. A lawyer has to check everything.
- **Written summaries can twist a fact.** In the final replay the brief says the claimant "demands a no-dues certificate". The petition says the certificate was demanded *from* the claimant. The code checks dates, amounts and sources, not who did what to whom. A person has to read the brief against the file.
- **The value check matches words.** It looks for expected words near a value ("hearing", "file"). A document that uses other words will be refused, as X4 and the "taken up" case showed. It also accepts a cancelled date, and only the model's reading stops that. The model can miss a "not", as the "will not be taken up" case showed. It is tuned to English text of this kind.
- **No real query encoder.** The saved bge-m3 vectors need the bge-m3 model to encode a new query, and I could not download it. I search with BM25 first and then use the vectors of the best hits. `VAIDH_BGE_M3=1` switches the real encoder on, but **that path has never been run**.
- **Small samples.** Most cells are one run. C10 and C12 were repeated three times and the crash runs five.
- **Not perfectly repeatable.** Temperature 0 and a fixed seed do not give identical replies every time on this server. The same request (adaptive, one tool down) took 3 calls in one experiment and 2 in another.
- **My own labels.** I wrote the answer keys for Tasks 1, 2 and 4, the planted faults and the audit rules, and corrected two keys or scorers after seeing results. Both corrections are described above.
- **Not blind.** I read the expected results and the reference evidence while building. The running agent never opens them; only the scoring code does.
- **One machine, one user at a time.** SQLite and a local process, with no login. The actor is chosen on the screen.
- **Slow.** A brief takes minutes on a CPU.

## My own contribution

I set what this project had to be, the rules it was built under and the standard it was judged by. I built it with an AI coding assistant.

**Goal and scope.** Starting from the lab's brief, I set the goal and the deliverables for this build, and its limits. It had to run on the lab's own data, with no paid API and no dedicated GPU. That is why it runs on small open models on an ordinary CPU, and why so much of the safety sits in plain code.

**Working rules.** I put accuracy before speed and set three rules: test everything, flag anything that is not verified, and write down every assumption. They shaped what you see here:

- Failed ideas stayed in. Two design assumptions, about recovery after a crash and about memory, turned out wrong and are reported that way.
- The first baseline had been stopped too early, which was unfair. It was fixed and run again, and the first result is still in the repo.
- Wrong predictions are printed next to the results.
- What was never run, such as the bge-m3 encoder, is named under Limitations.

**Product decision: proactive by default.** I chose what the app does when a document arrives and nobody has asked for anything. The test gave this trade-off:

| | Proactive | Adaptive |
| --- | --- | --- |
| Needed actions caught | 8 of 8 | 6 of 8 |
| Unneeded suggestions | 4 | 3 |
| Review calls | 10 | 5 |

I chose proactive, because in legal work a missed action usually costs more than an extra suggestion to dismiss. I accepted about twice the review calls for that.

**Product decision: show a refused date with a warning.** When the case agent (`agent.py`) refuses a date from a court order, its output now shows it marked NOT CONFIRMED, with the sentence it came from. The assistant recommended this over keeping the date hidden, and I accepted, on the condition that it was good for the project. It was tested on that condition: no refused date was ever stated as a fact. One weakness turned up, a wrong deadline from an email, so only dates from formal sources are shown.

**Disclosure.** I decided that this README should state the AI help plainly.

## Use of AI tools

An AI coding assistant proposed the design, wrote the code, designed and ran the experiments, and drafted this README and notes for the report and video, under the goals and rules above. Where this README says "I" about building or testing, it means work done with the assistant.

The application itself runs on the open models listed at the top. Main libraries: LangGraph, NumPy, Streamlit, pytest and llama.cpp. The judgments, retrieval index and client matter come from the lab's data folder.
