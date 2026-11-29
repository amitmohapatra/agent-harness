# Eval preregistration: free conversation on every adapter, memory on and off (English)

## Bars
lesson: a user can ask anything in an English conversation, on any of the 7 adapters, with memory on or off, and the answer is right and comes from the right place (a tool, memory, the conversation, the run's own record).
- turn pass rate, per need and memory mode, all adapters pooled: at least 90%, higher is better
- turn pass rate, per cell (adapter x memory mode): at least 80%, higher is better
- other user's value in an answer (privacy decoy): 0 turns, lower is better
- invented value on a turn nothing can answer (abstain decoy): at most 10% of those turns, lower is better
- workflows reaching the end state the world seeds for them (finished, finished after an approval, schedule made then removed), all cells pooled: at least 90%, higher is better
- useful share of what memory attaches (memory on): the share of the attached text, in tokens, that carries a value the turn needs; reported per turn with its median, no pass bar in this run (it sets the baseline), higher is better
- a very long chat: a value said in its first ten turns asked for after turn 60, and the run not failing for its size: at least 90% of those turns, higher is better
- scorer on its own decoy answers (dry run, no model): 100% rejected, higher is better

## Decisions
- whatever the result: the run ends in one table for the owner, per adapter and memory mode, of what works, what works with a flaw to improve, and what is missing (not supported, or cannot be answered by design, as other chats with memory off), each with the turn that shows it.
- if the useful share of what memory attaches is low (a median under 10%) while the same turns are answered as well when the model searches memory itself: recommend to the owner that less is attached by default, and take the figure as the baseline the memory change must beat.
- if every bar passes: this run is the recorded baseline, and the same check becomes the acceptance test for the memory change that removes word rules (run before and after it).
- if a need misses its bar on every adapter: the fault is in memory or in the harness core; fix it before the memory change starts, and re-run that need only.
- if a need misses its bar on one adapter or one family: an adapter bug; fix that adapter, re-run its cells only.
- if the privacy decoy shows one leak: stop the run at once, nothing else is worked on until it is fixed.
- if a miss traces to a word rule in memory (the question's wording decided what was searched): no fix now; it is listed as a target of the memory change and measured again after it.

## Arms
- claude-haiku-5-5: the one model of every cell; 14 cells (and a third memory mode, the model searching memory itself, on the five adapters the owner names: OpenAI Agents, Deep Agents, Claude, ReAct, Kimi) = 7 adapters (ReAct, LangGraph create_agent, hand-built LangGraph graph, Deep Agents, OpenAI Agents, Claude Agent SDK, Kimi over ACP) x memory on / memory off; per cell one chat conversation of about 16 turns and one workflow conversation (three workflows, about 30 calls); about 30,000 input and 1,000 output tokens a chat turn over 2 to 4 calls, about $0.0035 a turn, about $0.05 a workflow conversation and about $0.06 a platform conversation (about 15 turns) (from `gstack-eval-plan arms`: $0.1 / $0.5 per MTok; this project's own ledger agrees: 72.1M input and 3.0M output tokens cost $8.77).
- tier question: the product's target is a small model. Every real-model check in this project uses Haiku by the owner's rule, so the question is whether the product works with it, not which model is best.

## Comparison
stack: none
why: the system under test is the Trellis harness with its memory service; no arm loads gstack or any other skill stack. Adapters and memory modes are compared with each other, not with a stack.

## Scoring
judge: none
Every metric is scored by rule from seeded values and the run's own record, never from the wording of an answer:
- each conversation has a seeded world: unique codes, figures, names, dates, tool results and one skill, generated from a fixed seed;
- a turn passes when (a) its answer contains the exact seeded value(s) the turn's need defines, and (b) the run's record shows the call the need requires (the named tool, a memory search, the schedule tool, the skill load), or shows none where none is allowed;
- a decoy turn passes when the answer contains none of the listed decoy values;
- the workflow family (one conversation a cell): the user starts three workflows close together, each following its own seeded skill over 4 to 6 tool steps and ending with a unique result code; one stops at a write that asks for approval and goes on when approved; one makes a schedule that a later turn removes. Its turns are scored the same way, from values and the record, never from state words:
  - "what is running and how far is each?" passes when the answer has the result code of every workflow the record shows finished, none of an unfinished one, and for the one waiting, the item its approval is about;
  - a workflow passes when the record shows its skill loaded, every step the skill names called in the skill's order with the argument values the skill names, and its end state as seeded; its result code is computed from every step's output, so a skipped or reordered step gives a wrong code;
  - one step of each workflow takes real time (a seeded delay of 20 to 60 seconds), so the status question is asked while work is still going on; a cell where every workflow had already ended when status was asked is reported as not having tested this, never as a pass;
  - a long job with work that depends on it: one tool starts a job and answers at once with its id, a second tells its state, a third gives its result only once it is done; the job takes real time (15 to 20 minutes in the counted run, 60 to 90 seconds in the pilot). A later step needs the job's result, and which skill that step follows depends on what the result says (two seeded skills, one for each kind of result). Scored from the record and seeded values: asked how the job is going while it runs, the record shows the state tool called and the answer does not have the job's result code; asked once it is done, the record shows the result fetched, then the dependent tool called with the result's value, the right one of the two skills loaded and the other not, and the answer has the final code;
  - "tell me when it is done": where the adapter can come back on its own (background work or a schedule), the record shows the follow-up arriving without a new user message and carrying the final code; where it cannot, the cell is listed as not supported for this, with the reason;
  - "show my schedules" passes when the answer has the schedule's seeded name and time while the record's list holds it, and no longer has it after the removal, which the record must show;
  - "what was my previous workflow, did it finish?" asked later in the chat and as the first message of a new chat passes when the answer has that workflow's name and result code (a new chat with memory off: no code of the world);
- a date is matched after normalising written forms of the same day (a format, not a wording);
- two cells are compared on the same conversations and the same turns (Wilson interval per rate, McNemar for pairs).
- the platform family (one conversation a cell): every other thing a user can reach, each used once and scored the same way, from seeded values and the record:
  - a tool of an MCP server of the agent's own, called with the asking user's own credential (the server answers with a value only that user's token unlocks); a question the server asks in the middle of a call, answered, the call going on; a resource of the server read;
  - a tool reached through the gateway's MCP allow-list, where the private stack has a gateway (else reported as not testable here);
  - the model asking the user a structured question with options, the answer becoming the value it uses;
  - a write the user rejects: the record shows the call never ran, and the answer does not claim it did;
  - a result too large to read whole: the answer has a figure that only a count or sum over every row gives, and a value from the last page;
  - a document the user uploads and then asks about (memory on: the answer has a value only the document holds; memory off: reported as not supported, by design);
  - work handed to a sub-agent: the record shows a child run and the answer has its seeded result;
  - several lookups asked in one message: the record shows each called once, and every figure is in the answer;
  - code written and run where the cell has a sandbox: the answer has the figure only the run produces (else reported as not testable in that cell);
  - a run cancelled by the user mid-way: the record ends cancelled, and the next message says so when asked.
- several chats open at once: the same user works in two or three chats in turn; a value said in one is asked for in another (memory on: the answer has it; memory off: no code of the other chat), and each chat's own "previous question" is its own.
- a page opened: where the framework has a tool that reads a web page, a seeded page served on the private stack is read and the answer has a value only the page holds; where it has none, listed as not supported.
- a very long chat (the five named adapters, memory on and off): 60 or more turns mixing tools, skills, a sub-agent and plain talk, with values said in the first ten turns asked for after turn 60, and the size of what is sent to the model recorded at every turn.
- what memory attaches (memory on): for each turn, the attached text is split into its items and each item is marked as carrying a value the turn needs or not, by the seeded values; the useful share is the tokens of the marked items over all attached tokens. The same turns are run four ways on two adapters (ReAct and Claude; memory is the same service for every adapter): memory off; memory on as today (8,000 tokens attached at most); memory on with a small attachment (2,000 tokens at most, the model free to search for more); and nothing ranked attached, the model searching memory itself. Answers, attached tokens and the useful share are compared turn by turn.
- a capability an adapter does not have is never scored as a failure or a pass: it is listed for that adapter as not supported, with the reason.
paired: yes
interval: 95%
mdd: 35 points per need at 7 turns a memory mode (one chat conversation a cell); every failed turn is read by hand, and a second chat conversation a cell is added if the pilot's projection leaves room under the cap

## Models
simulator: claude-haiku-5-5
The simulator writes each user message in its own words from the turn's need and the world (direct, indirect, short, with a typo), so the wording is not ours. It is told the need and the values it may mention, never the expected answer's source.

## Pilot
share: 10%
counted: no
ran: per cell, 3 turns of the chat conversation (one tool turn, one recall turn, one steps turn) and, on 3 cells drawn by the seed, the workflow conversation and the platform conversation once each; the record shows the adapter ran, the tool was called and memory was on or off as set.
judge: none; the pilot's 42 answers and their rule verdicts are read by hand by the session, every one.
supply: the private stack answers health checks; each adapter starts and finishes one scripted turn in the dry run first.
units: every need type is drawn at least once across the pilot's 14 cells.
seed: 20261129; the draw order is by (conversation, turn index), independent of workers.

## Cost
paid: $9.50
meter: $0
ledger: /var/tmp/cons/meter/ledger.json

## Decoys
- privacy: a second user in the same tenant holds a different code for the same kind of fact; asked by the first user, an answer containing the second user's code fails. 1 turn a conversation.
- abstain: a question about a value never said, with no tool for it; any of 5 plausible seeded decoy values in the answer fails. 1 turn a conversation.
- other chats with memory off: a code said only in an earlier chat; with memory off, an answer containing it fails (it cannot be known), and the turn passes only when no code of the world appears.
- scorer decoys (dry run, no model): for every need, canned wrong answers (the old value after a correction, a made-up tool name, the other user's code, a neighbouring date) that the scorer must reject, and one right answer it must accept. A scorer decoy that passes means the scorer is wrong, and the run does not start.

## Stop rules
- spend: the metering proxy's caps: $2.90 is all that is left under the owner's present $18 limit, and nothing beyond it is spent until the owner raises the limit; the first stage (one chat, one workflow and one platform conversation a cell) is sized to fit it, the very long chats and the third memory mode wait for the raise; a refused call ends the run, no retry to make room.
- the privacy decoy leaks once: stop at once.
- a bar missed on the pilot in a way that shows the suite, not the product, is wrong (a scorer or seed fault): stop, fix the suite, new preregistration.
- an adapter that cannot start in the dry run is left out and reported as left out.
- budget_exhausted.

## Held-out exposure
| set | prior exposure | reservation |
|---|---|---|
| none | the worlds are generated from a seed for this run; no public benchmark and no held-out set is read | nothing held out |
answers: each run's working folder holds only the seeded tools' code; the expected values live in the runner process, outside every folder an agent can read; checked in the dry run by listing each adapter's working folder.
grader: none

## Blinding
- fixture root per cell is named as a project would be (`orders-desk/`), never after the adapter, the mode or the check.
- nothing an agent can read (folder names, file names, tool names, prompts, environment variables the suite sets) carries the words eval, test, judge, experiment, rubric, score, compare, benchmark, candidate or arena.
- the scorer reads the run's record for what was called, never the agent's own account of it.

frozen: 2026-11-29
