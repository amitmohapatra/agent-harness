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
| 10 M6 (the 4 unmanaged arms past the 200k window) | 4 | 60 |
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

## The whole plan

About **$73** and about **6.5 hours** as three waves pushed one after another (each wave's jobs run
10 at a time; a wave is as long as its two slowest rounds of jobs). All 38 jobs in one push at
`parallel: 10` would take about 4 hours, at the price of reading nothing until the end. Raising
`parallel` past 10 is refused (the API key's rate limit); two pushes in flight do run together.

What cannot be split further: a stage's own repeats of one cell run in sequence inside one job
(Claude Code and Kimi Code each start a CLI per run, and their own isolation and the Details
assume one run at a time on a machine); stage 6's five rounds run in order (the summary reads
them as rounds); stage 4's Claude and Kimi cases are one process per case, as r10 ran them.
