# The whole real-model plan: three pushes, jobs in parallel

One push of `handoff/haiku/trigger.txt` starts every job it lists, `parallel: N` at a time (at
most 10; default 6), each on its own runner (so Claude Code and Kimi Code never share a
machine). `matrix.py` checks the file strictly; the workflow's last job prints one table of
every job (stage | args | job | conclusion | spend | pass/total | rate-limit retries). The same
stage with the same args never runs twice at once; different ones do.

To test code that is not on main yet, add `--code <name>` to every `args:` line (`<name>` a
folder of `handoff/2026-12-20/` holding `*.patch`, applied on `MAIN_SHA`; each record says
`code`). Stage 3 and stage 8's S3 run on claude-agent-tools regardless.

Haiku only. Caps are runaway guards (`--cap N` replaces one, at most 60). Costs and minutes are
estimates (stage 7's real runs: $0.008 and about 25 s a run; r10's own cost for stage 4's part B;
a prompt over 100k tokens is charged 5 times). Each job is meant to stay under about 100 minutes.
The model's 429/529 answers are retried by each SDK itself (retry-after honoured); a run that
still ends on a rate limit is marked `rate_limited` and the next run waits (30 s, doubling to 4
min); each table says how many retries and waits there were.

Arm groups: **A** = `claude_agent_sdk,react,react-deep,langgraph,middleware`; **B** =
`kimi,graph,deepagents,openai_agents,openai-sandbox` (plus `function` where the stage has it).

## Wave 1: broad and quick (13 jobs, about 100 minutes at parallel 10; about $16)

```
parallel: 10
stage: 1
stage: 1b
stage: 2
stage: 3
stage: 5
stage: 4
args: --parts A
stage: 7
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 7
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox
stage: 8
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 8
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox
stage: 9
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 9
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox
stage: 7b
```

| job | est. USD | est. min |
|---|---|---|
| 1 | 0.6 | 20 |
| 1b (5 runs, a delivery class) | 1.1 | 40 |
| 2 | 0.7 | 20 |
| 3 | 0.3 | 10 |
| 5 | 1.3 | 45 |
| 4 part A | 0.9 | 30 |
| 7 A / B | 1.0 / 1.0 | 40 / 40 |
| 8 A (with S3) / B | 2 / 2 | 55 / 50 |
| 9 A / B (creating cases 5 runs, dates 3) | 1.2 / 1.2 | 50 / 50 |
| 7b (55 runnable cells x 3) | 3.3 | 100 |

## Wave 2: the large results, paths, long conversations (13 jobs, about 170 minutes; about $43)

```
parallel: 10
stage: 2b
args: --sizes medium --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 2b
args: --sizes medium --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function
stage: 2b
args: --sizes small --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 2b
args: --sizes small --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function
stage: 2b
args: --sizes large --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 2b
args: --sizes large --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function
stage: 6
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 6
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function
stage: 10
args: --cases M1,M2,M3,M4,M5 --arms claude_agent_sdk,react,react-deep
stage: 10
args: --cases M1,M2,M3,M4,M5 --arms kimi,middleware,deepagents
stage: 10
args: --cases M1,M2,M3,M4,M5 --arms langgraph,graph,openai_agents,openai-sandbox
stage: 10
args: --cases M6
stage: 10
args: --cases M1R
```

| job | est. USD | est. min |
|---|---|---|
| 2b medium A / B | 2 / 2 | 50 / 50 |
| 2b small A / B (results off is over 100k tokens: 5x) | 11 / 11 | 55 / 55 |
| 2b large A / B (results off overflows: its own outcome) | 1 / 1 | 55 / 55 |
| 6 A / B (5 rounds, a path class) | 1.6 / 1.7 | 85 / 85 |
| 10 M1-M5, three groups (3 runs) | 1 each | 70 each |
| 10 M6 (replaced: wave 4; this wave's M6 and M1R never came near the window, which is 1,000,000 tokens, not 200k) | - | - |
| 10 M1R (the 6 managed arms at their real window) | 5 | 70 |

## Wave 3: the r10 regression, part B in full, and two more runs of part A's three Claude pass -> fail cases (13 jobs, about 120 minutes; about $14)

```
parallel: 10
stage: 4
args: --parts A --arms claude --cases ask-missing-qty,shape-combine,extend-march --runs 2
stage: 4
args: --parts B --b-part 1of12
stage: 4
args: --parts B --b-part 2of12
stage: 4
args: --parts B --b-part 3of12
stage: 4
args: --parts B --b-part 4of12
stage: 4
args: --parts B --b-part 5of12
stage: 4
args: --parts B --b-part 6of12
stage: 4
args: --parts B --b-part 7of12
stage: 4
args: --parts B --b-part 8of12
stage: 4
args: --parts B --b-part 9of12
stage: 4
args: --parts B --b-part 10of12
stage: 4
args: --parts B --b-part 11of12
stage: 4
args: --parts B --b-part 12of12
```

(each share about 27 cases on every arm r10 ran them on,
about $1.15 and 60 minutes; r10 TEST faults are marked and not counted.)

## Wave 4: only what the rig fixes and the undelivered-files fix changed (11 jobs, about 170 minutes; about $15 to $60)

```
parallel: 6
stage: 6
args: --rounds 3 --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code fix-undelivered-files
stage: 6
args: --rounds 3 --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code fix-undelivered-files
stage: 5
args: --arms react,react-deep,openai_agents,openai-sandbox
stage: 5
args: --arms openai-sandbox --max-turns 0 --runs 3
stage: 7b
stage: 8
args: --cases S1,S2,H1,A6 --arms claude_agent_sdk,react,react-deep,langgraph,middleware
stage: 8
args: --cases S1,S2,H1,A6 --arms kimi,graph,deepagents,openai_agents,openai-sandbox
stage: 10
args: --cases M6,M6T,M6L --arms langgraph,graph,openai_agents,openai-sandbox --cap 40
stage: 10
args: --cases M1R --arms react,react-deep,middleware --cap 40
stage: 10
args: --cases M1R --arms deepagents,claude_agent_sdk,kimi --cap 40
stage: 4
args: --parts A --arms claude --cases extend-march,shape-combine --runs 3 --at-r10
```

| job | what | est. USD | est. min |
|---|---|---|---|
| 6 `--rounds 3 --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code fix-undelivered-files` | every case, the undelivered-files fix | 1 | 60 |
| 6 `--rounds 3 --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code fix-undelivered-files` | the same, the other arms | 1 | 70 |
| 5 `--arms react,react-deep,openai_agents,openai-sandbox` | the failing KPI cards printed; max_turns 60 | 0.6 | 30 |
| 5 `--arms openai-sandbox --max-turns 0 --runs 3` | the SDK's own limit of 10, to show its effect | 0.1 | 10 |
| 7b `-` | Docker pre-flight, first try = a run of the script, approvals answered | 2.5 | 100 |
| 8 `--cases S1,S2,H1,A6 --arms claude_agent_sdk,react,react-deep,langgraph,middleware` | Claude's background sub-agent waited for (and S3) | 0.6 | 50 |
| 8 `--cases S1,S2,H1,A6 --arms kimi,graph,deepagents,openai_agents,openai-sandbox` | the handoff specialists with the data tools | 0.6 | 50 |
| 10 `--cases M6,M6T,M6L --arms langgraph,graph,openai_agents,openai-sandbox --cap 40` | past the real 1,000,000-token window | 6 to 14 | 60 |
| 10 `--cases M1R --arms react,react-deep,middleware --cap 40` | each arm at its real threshold | up to 21 | 90 |
| 10 `--cases M1R --arms deepagents,claude_agent_sdk,kimi --cap 40` | the same | up to 21 | 90 |
| 4 `--parts A --arms claude --cases extend-march,shape-combine --runs 3 --at-r10` | at main and at r10's b4f6dc79 | 0.1 | 15 |

The real-window cases are over 5 USD an arm at worst: a request of up to 1,000,000 tokens costs up
to 0.50 USD uncached, M1R pastes about 37,500 tokens a turn until a compaction acts or the window
is passed, and M6T asks for twelve large results in one turn (each further model call of that turn
sends about 900,000 tokens again). M6's one refused message costs nothing.

## Wave 5: consolidated branch, every stage (29 jobs, about 3.5 to 4 hours at parallel 10; about $80 to $130)

The code under test is `handoff/2026-12-20/consolidated/*.patch` on `MAIN_SHA`. That folder must be
pushed first: run.sh refuses a `--code` whose folder holds no patch, before any call. Stage 3 and
stage 8's S3 run on the consolidated tree when it holds the claude-agent-tools change, else on
that patch alone; each record's `code` says which. Stage 4 is part A only (part B: wave 3 with
`--code consolidated` added to each args line, about $14).

```
parallel: 10
stage: 1
args: --code consolidated
stage: 1b
args: --code consolidated
stage: 2
args: --code consolidated
stage: 3
args: --code consolidated
stage: 4
args: --parts A --code consolidated
stage: 5
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 5
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code consolidated
stage: 2b
args: --sizes medium --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 2b
args: --sizes medium --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code consolidated
stage: 2b
args: --sizes small --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 2b
args: --sizes small --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code consolidated
stage: 2b
args: --sizes large --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 2b
args: --sizes large --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code consolidated
stage: 6
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 6
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function --code consolidated
stage: 7
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 7
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox --code consolidated
stage: 7b
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 7b
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox --code consolidated
stage: 8
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 8
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox --code consolidated
stage: 9
args: --arms claude_agent_sdk,react,react-deep,langgraph,middleware --code consolidated
stage: 9
args: --arms kimi,graph,deepagents,openai_agents,openai-sandbox --code consolidated
stage: 10
args: --cases M1,M2,M3,M4,M5 --arms claude_agent_sdk,react,react-deep --code consolidated
stage: 10
args: --cases M1,M2,M3,M4,M5 --arms kimi,middleware,deepagents --code consolidated
stage: 10
args: --cases M1 --arms langgraph,graph,openai_agents,openai-sandbox --code consolidated
stage: 10
args: --cases M6,M6T,M6L --arms langgraph,graph,openai_agents,openai-sandbox --cap 40 --code consolidated
stage: 10
args: --cases M1R --arms react,react-deep,middleware --cap 40 --code consolidated
stage: 10
args: --cases M1R --arms deepagents,claude_agent_sdk,kimi --cap 40 --code consolidated
```

| job | args (all with `--code consolidated`) | est. USD | est. min |
|---|---|---|---|
| 1 | - | 0.6 | 20 |
| 1b | - | 1.1 | 40 |
| 2 | - | 0.7 | 20 |
| 3 | - | 0.02* | 10 |
| 4 | `--parts A` | 0.5* | 30 |
| 5 | `--arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 4* | 45 |
| 5 | `--arms kimi,graph,deepagents,openai_agents,openai-sandbox,function` | 6* | 45 |
| 2b | `--sizes medium --arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 3.4* | 55 |
| 2b | `--sizes medium --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function` | 10.4* | 60 |
| 2b | `--sizes small --arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 6.8* | 55 |
| 2b | `--sizes small --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function` | 12 | 60 |
| 2b | `--sizes large --arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 11.9* | 55 |
| 2b | `--sizes large --arms kimi,graph,deepagents,openai_agents,openai-sandbox,function` | 0.5* | 60 |
| 6 | `--arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 0.5* | 85 |
| 6 | `--arms kimi,graph,deepagents,openai_agents,openai-sandbox,function` | 4.1* | 90 |
| 7 | `--arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 1 | 40 |
| 7 | `--arms kimi,graph,deepagents,openai_agents,openai-sandbox` | 1 | 40 |
| 7b | `--arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 0.9* | 55 |
| 7b | `--arms kimi,graph,deepagents,openai_agents,openai-sandbox` | 0.9* | 55 |
| 8 | `--arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 1.5* | 55 |
| 8 | `--arms kimi,graph,deepagents,openai_agents,openai-sandbox` | 1.5* | 50 |
| 9 | `--arms claude_agent_sdk,react,react-deep,langgraph,middleware` | 0.8* | 50 |
| 9 | `--arms kimi,graph,deepagents,openai_agents,openai-sandbox` | 0.8* | 50 |
| 10 | `--cases M1,M2,M3,M4,M5 --arms claude_agent_sdk,react,react-deep` | 0.9* | 70 |
| 10 | `--cases M1,M2,M3,M4,M5 --arms kimi,middleware,deepagents` | 0.9 | 70 |
| 10 | `--cases M1 --arms langgraph,graph,openai_agents,openai-sandbox` | 0.3* | 25 |
| 10 | `--cases M6,M6T,M6L --arms langgraph,graph,openai_agents,openai-sandbox --cap 40` | 6 to 14 | 60 |
| 10 | `--cases M1R --arms react,react-deep,middleware --cap 40` | up to 21 | 90 |
| 10 | `--cases M1R --arms deepagents,claude_agent_sdk,kimi --cap 40` | up to 21 | 90 |

`*`: from what the same stage spent on main (scaled to these runs and split over the arms); the
others are estimates, and every minute figure is one. 1,530 job-minutes in all, plus about 6
minutes of setup a job. `max-parallel` holds within one push; another push's jobs run beside it.

## Stage 11: four behaviours only scripted models had shown (4 jobs, about 15 minutes; about $0.10)

On main itself, no `--code`. A job a case: Kimi Code has its machine to itself.

```
parallel: 4
stage: 11
args: --cases X1 --cap 0.05
stage: 11
args: --cases X2 --cap 0.06
stage: 11
args: --cases X3 --cap 0.10
stage: 11
args: --cases X4 --cap 0.06
```

## The whole plan (waves 1 to 3)

About **$73** and about **6.5 hours** as three waves pushed one after another (each wave's jobs run
10 at a time; a wave is as long as its two slowest rounds of jobs). All 38 jobs in one push at
`parallel: 10` would take about 4 hours, at the price of reading nothing until the end. Raising
`parallel` past 10 is refused (the API key's rate limit); two pushes in flight do run together.

What cannot be split further: a stage's own repeats of one cell run in sequence inside one job
(Claude Code and Kimi Code each start a CLI per run, and their own isolation and the Details
assume one run at a time on a machine); stage 6's five rounds run in order (the summary reads
them as rounds); stage 4's Claude and Kimi cases are one process per case, as r10 ran them.
