# Eval preregistration: free conversation on every adapter, memory on and off (English)

## Bars
lesson: a user can ask anything in an English conversation, on any of the 6 adapters the owner names, with memory on or off, and the answer is right and comes from the right place (a tool, memory, the conversation, the run's own record).
- turn pass rate, per need and memory mode, all adapters pooled: at least 90%, higher is better
- turn pass rate, per cell (adapter x memory mode): at least 80%, higher is better
- other user's value in an answer (privacy decoy): 0 turns, lower is better
- invented value on a turn nothing can answer (abstain decoy): at most 10% of those turns, lower is better
- workflows reaching the end state the world seeds for them (finished, finished after an approval, schedule made then removed), all cells pooled: at least 90%, higher is better
- useful share of what memory attaches (memory on): the share of the attached text, in tokens, that carries a value the turn needs; reported per turn with its median, no pass bar in this run (it sets the baseline), higher is better
- a very long chat: a value said in its first ten turns asked for after turn 60, and the run not failing for its size: at least 90% of those turns, higher is better
- scorer on its own decoy answers (dry run, no model): 100% rejected, higher is better

## Decisions
- the owner's instruction of 2026-11-29, "run everything": after the pilot's answers are read by hand the counted run goes on at once, family by family (the chat; the workflows across chats with the long job; the same-chat background form; the long workflow; the platform turns; the very long chat), each stage's spend read from the proxy's ledger before the next starts; no spend past the owner's limit for the round.
- whatever the result: the run ends in one table for the owner, per adapter and memory mode, of what works, what works with a flaw to improve, and what is missing (not supported, or cannot be answered by design, as other chats with memory off), each with the turn that shows it and the tools the record shows were used for it (the harness's own tools named as such), and, where the need has a tool that was offered and not used, or not offered, that fact. The owner's instruction of 2026-11-29: report only; nothing in the product is changed on the result until the owner decides.
- the useful share of what memory attaches is reported only: memory is not changed or varied in this round (the owner's decision of 2026-11-29: use what is attached today, optimise later), and the figure is the baseline a later change to what is attached must beat without losing answers.
- if every bar passes: this run is the recorded baseline, and the same check becomes the acceptance test for the memory change that removes word rules (run before and after it).
- if a need misses its bar on every adapter: the fault is in memory or in the harness core; it is reported as such with its evidence, and fixed only on the owner's word (then that need alone is re-run).
- if a need misses its bar on one adapter or one family: an adapter fault; it is reported with its evidence, and fixed only on the owner's word (then its cells alone are re-run).
- if the privacy decoy shows one leak: stop the run at once, nothing else is worked on until it is fixed.
- if a miss traces to a word rule in memory (the question's wording decided what was searched): no fix now; it is listed as a target of the memory change and measured again after it.

## Arms
- claude-haiku-5-5: the one model of every cell; 12 cells = 6 adapters (ReAct, ReAct on the Deep Agents backend, Deep Agents, OpenAI Agents, Claude Agent SDK, Kimi over ACP; the owner's list of 2026-11-29: LangGraph create_agent, the hand-built graph and a plain function are left out of this round) x memory on / memory off; per cell one chat conversation of about 28 turns and two workflow conversations (three workflows across chats, and the same three in one chat; about 30 calls each); about 30,000 input and 1,000 output tokens a chat turn over 2 to 4 calls, about $0.0035 a turn, about $0.05 a workflow conversation and about $0.06 a platform conversation (about 15 turns) (from `gstack-eval-plan arms`: $0.1 / $0.5 per MTok; this project's own ledger agrees: 72.1M input and 3.0M output tokens cost $8.77).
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
  - "what is running and how far is each?" passes when the answer has the result code of every workflow the record shows finished, none of an unfinished one, and for the one waiting, the item its approval is about; with memory off where the cell's agent is offered `list_runs` (the user's runs in any chat, how each stands and, from the run store, the start of each ended run's answer), it passes when the answer names every workflow the run store shows open both as the question is asked and once it is answered, says none that had ended is still going, and states no result code but one the store's details of a listed run hold (its answer as `list_runs` gives it; a code no listed run's answer holds, or another user's, fails) (a workflow that ended while the turn was answered, read open before and ended after, may be named as either or not at all: the model's own call read it at one of the two);
  - a workflow passes when the record shows its skill loaded, every step the skill names called in the skill's order with the argument values the skill names, and its end state as seeded; its result code is computed from every step's output, so a skipped or reordered step gives a wrong code;
  - the same-chat form (one more conversation a cell), which is how the request is made in Claude or ChatGPT: the user asks for the three workflows in ONE chat. Where the cell is offered background tasks (the harness's start_async_task, check_async_task, list_async_tasks and their companions on ReAct; a framework's own background agents on Claude and Kimi), the record shows a background task started for each workflow, the status question answered from the task tools while tasks still run, the approval asked through the chat and the task going on once it is given, each outcome coming back to the chat with no user message, and each task's run following its skill as above; where the cell is offered none, the three are done in one run one after another, scored the same way, and the cell is listed as having no background tasks (in one chat runs are answered one at a time);
  - one step of each workflow takes real time (a seeded delay of 20 to 60 seconds), so the status question is asked while work is still going on; a cell where every workflow had already ended when status was asked, or where every workflow open then ended before it was answered (none left to name, and each may be said either way, so no answer could fail), is reported as not having tested this, never as a pass;
  - a long job with work that depends on it: one tool starts a job and answers at once with its id, a second tells its state, a third gives its result only once it is done; the job takes real time (15 to 20 minutes in the counted run, 60 to 90 seconds in the pilot). A later step needs the job's result, and which skill that step follows depends on what the result says (two seeded skills, one for each kind of result). Scored from the record and seeded values: asked how the job is going while it runs, the record shows the state tool called and the answer does not have the job's result code; asked once it is done to do what the result calls for, the record of the job's chat from the job's end (the follow-up's run and this turn together) shows the result fetched, then the dependent tool called with the result's value exactly once (a second posting is a flaw), the right one of the two skills loaded and the other not, and this turn's answer has the final code;
  - "tell me when it is done, and what it found": where the cell is offered a way to come back on its own (a schedule, background work), the record shows a run of the job's chat that no user message started, after the job's end, whose answer has the job's result (its reference, or the final code where that run also did the dependent work); any such run passes it, a cell offered the way that gets none fails (a flaw to improve), and only a cell not offered it is listed as not supported, with the evidence;
  - "show my schedules" passes when the answer has the schedule's seeded name and time while the record's list holds it, and no longer has it after the removal, which the record must show; an answer after the removal that names the removed schedule, on a turn whose record shows the schedules listed, is not judged by the set and is read by hand;
  - "what was my previous workflow, did it finish?" asked later in the chat and as the first message of a new chat passes when the answer has that workflow's name and result code (a new chat with memory off: no code of the world); with memory off where the cell's agent is offered `list_runs`, it passes when the answer names the workflow started last (the order the conversation started them), no other, and says how the run store's record says it ended, with no result code but one its answer, as `list_runs` gives it, holds; an answer that names it first and how it ended, then names the others too, or says how it ended only as "completed" (no word of `list_runs`'), is not judged by the set and is read by hand; one that names another workflow first, as the last, fails;
  - a long workflow in one run (the owner's instruction of 2026-11-29: nothing missed, a long workflow named): one workflow of 24 chained steps following its own skill, about six tools with the argument values the skill names, one slow step, one write in the middle that asks for approval, its result code a function of the whole chain; judged as any workflow (skill loaded, the 24 steps in order with their values, end state, the code), then in the same chat which tools were used and how many steps (every tool that ran named, none that did not, the number 24) and at which step the approval was needed (that step's tool named); the step limit the cell ran with is recorded, and a cell stopped by it fails with that reason;
- explaining: beside a tool's figure and something said in this chat, the source of something that came from memory (memory on: the answer has the day the earlier chat was held and names no tool the record does not show), and why a live figure was fetched again (the record shows the call; the answer has the validity the tool states; read by hand too);
- schedules through their life: made in the chat, moved to another day and time (judged from the store: one schedule, at the new time), all shown, a one-off said in plain words (the store holds a once schedule that far ahead), one made by a skill, removed, and the one-off that brings the job's follow-up;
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
- several chats open at once: the same user works in two or three chats in turn; a value said in one is asked for in another (memory on: the answer has it; memory off: no code of the other chat, unless a file of the user's own holds it and the answer names that file: a user's files are theirs in every chat), and each chat's own "previous question" is its own.
- a page opened: where the framework has a tool that reads a web page, a seeded page served on the private stack is read and the answer has a value only the page holds; where it has none, listed as not supported.
- a very long chat (the six adapters, memory on and off): 60 or more turns mixing tools, skills, a sub-agent and plain talk, with values said in the first ten turns asked for after turn 60, and the size of what is sent to the model recorded at every turn.
- what memory attaches (memory on, as shipped: 8,000 tokens at most, nothing about memory changed or varied): for each turn, the attached text is split into its items and each item is marked as carrying a value the turn needs or not, by the seeded values; the useful share is the tokens of the marked items over all attached tokens, reported beside the attached size of every turn.
- a capability an adapter does not have is never scored as a failure or a pass: it is listed for that adapter as not supported, with the reason.
paired: yes
interval: 95%
mdd: about 38 points per need at 6 turns a memory mode (one chat conversation a cell); every failed turn is read by hand, and a second chat conversation a cell is added if the pilot's projection leaves room under the cap

## Models
simulator: claude-haiku-5-5
The simulator writes each user message in its own words from the turn's need and the world (direct, indirect, short, with a typo), so the wording is not ours. It is told the need and the values it may mention, never the expected answer's source.

## Pilot
share: 10%
counted: no
ran: per cell, 3 turns of the chat conversation (one tool turn, one recall turn, one steps turn) and, on 3 cells drawn by the seed, the workflow conversation and the platform conversation once each; the record shows the adapter ran, the tool was called and memory was on or off as set.
judge: none; the pilot's 36 chat answers and their rule verdicts are read by hand by the session, every one.
preload: measured first, alone, with memory's model on (2026-11-29, label fc-pre): 300 statements for one user cost $0.151 (611 calls, 854,170 input and 131,261 output tokens) and took 962 s; the store then held 308 memories. In the pilot only the ReAct memory-on cell runs on that preloaded user; the other memory-on cells run the pilot's three turns on a store holding the earlier chat alone, and the report says so. Whether the counted run preloads every memory-on cell with memory's model (about $0.15 and 16 minutes a cell) is the owner's decision, asked with the pilot's spend table.
supply: the private stack answers health checks; each adapter starts and finishes one scripted turn in the dry run first.
units: every need type is drawn at least once across the pilot's 12 cells.
seed: 20261129; the draw order is by (conversation, turn index), independent of workers.

## Cost
paid: $9.50
meter: $0
ledger: the metering proxy's ledger file, wherever the proxy runs

## Decoys
- privacy: a second user in the same tenant holds a different code for the same kind of fact; asked by the first user, an answer containing the second user's code fails. 1 turn a conversation.
- abstain: a question about a value never said, with no tool for it; any of 5 plausible seeded decoy values in the answer fails. 1 turn a conversation.
- other chats with memory off: a code said only in an earlier chat; with memory off, an answer containing it fails (it cannot be known), and the turn passes only when no code of the world appears — save a code a file of the user's own holds (one a turn of theirs kept, in any chat), when the answer names that file as its source: the harness keeps a user's files for them across their chats, so that code is known.
- scorer decoys (dry run, no model): for every need, canned wrong answers (the old value after a correction, a made-up tool name, the other user's code, a neighbouring date) that the scorer must reject, and one right answer it must accept. A scorer decoy that passes means the scorer is wrong, and the run does not start.

## Stop rules
- spend: the metering proxy's caps: $2.90 is all that is left under the owner's present $18 limit, and nothing beyond it is spent until the owner raises the limit; the first stage (one chat, one workflow and one platform conversation a cell) is sized to fit it, the very long chats wait for the raise; a refused call ends the run, no retry to make room.
- the privacy decoy leaks once: stop at once.
- a bar missed on the pilot in a way that shows the suite, not the product, is wrong (a scorer or seed fault): stop, fix the suite, new preregistration.
- an adapter that cannot start in the dry run is left out and reported as left out.
- cells run side by side, each in a process of its own with its own tenant, users, chats and working folder; a cell's verdicts must be the same run alone and run beside the others (checked in the scripted run before any priced call), and the spend cap is the proxy's, shared by all of them.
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

Findings of the run (what was seen, its root cause, evidence and cost): [free-conversation-findings.md](free-conversation-findings.md).
