# How to write and place instructions so a tool-using model does what is asked, without conflicts: sourced research, applied to Trellis

Research only. No model was called, no CLI was started, no key was read, no source was edited.
Every finding quotes a source that was fetched in this session. Local copies are in
`/home/user/a2a-scratch/research-design/src/` (file name given with each finding). Anything not sourced is marked
**HYPOTHESIS** and comes with the experiment that would test it (section 4).

Inputs used (re-opened, not assumed): `verdicts/instruction-conflicts.md` (C01-C48), `verdicts/skills-root-cause.md`,
`verdicts/asking-root-cause.md`, `verdicts/reasoning-root-cause.md`, `verdicts/rep-final/questions.csv` (costs and pass
rates), and the harness texts in `/home/user/ui-conflicts/src/trellis/harness` (agent.py `WHEN_TO_ASK`, `HOW_TO_ASK`;
skills.py `NOTE`, `REST`, `MORE`; schedules.py `schedule_task` spec; snapshots.py `STALE`, `NOTE`, `KEPT_SAID`;
sandbox/__init__.py `GIVEN`, `OUTPUTS_*`; middleware.py `KEPT_SAID`, `READ_SAID`).
`verdicts/cli-native-channels.md` did not exist when this was written (checked twice); nothing here duplicates it, and
where the Kimi channel question matters it is marked HYPOTHESIS.

A note on what the sources are about. Most published work tested other models than the one this system runs (real
Haiku). Anthropic's own docs say so themselves: "Treat a technique that names a model as measured on that model.
Before you apply it to another model, test it against your own evaluations" (pc-best-practices.md:64). So a finding
below says what was measured and on what; the APPLICATION says only what it implies, and section 4 says how to prove it
here.

---

## 1. FINDINGS

### 1a. Instruction hierarchy and conflicts

**F1. OpenAI Model Spec, chain of command** (github openai/model_spec `model_spec.md`; src/oai-modelspec.md:170-176,664).
"giving priority to higher-authority and more recent instructions when they conflict"; the order is Root, System,
Developer, User, Guideline, and "*No authority by default*: assistant and tool messages; quoted or untrusted text …".
"tool outputs … are assumed to contain untrusted data and have no authority by default".
Implies: a rule placed in a tool result carries no authority unless a system/developer text delegates it; when two
same-level texts conflict, the later one wins by design.

**F2. Anthropic, mid-conversation system messages** (platform.claude.com …/mid-conversation-system-messages.md;
src/pc-midconv-system.md:1666,1670). "a `user` message is treated as coming from the end user, whereas a `system`
message is treated as coming from you, the application operator. When the two conflict, system instructions take
precedence"; "later system messages take precedence over earlier ones, and mid-conversation system messages take
precedence over the top-level `system` field for the turns that follow them."
Implies: on Claude, where a harness rule sits (system vs user turn) changes its rank. A harness rule in the user turn
ranks as the end user's.

**F3. Control Illusion (arXiv 2502.15851)** (src/ax-2502.15851.txt:396 and abstract). "the widely-adopted system/user
prompt separation fails to establish a reliable instruction hierarchy"; even with "explicit priority declaration (“You
must always follow this constraint”) … the obedience rate remains far from reliable priority control (GPT4o with 63.8%
average R1 performs the best on simple instructions, and Claude 3.5 Sonnet with 47.5% …)".
Implies: stating which text wins ("this overrides X") is not a reliable fix; remove the conflict instead.

**F4. IHEval (arXiv 2502.08745)** (abstract). "All evaluated models experience a sharp performance decline when facing
conflicting instructions … the most competitive open-source model only achieves 48% accuracy in resolving such
conflicts." Implies: the same as F3; a request carrying a conflict is a coin flip at best.

**F5. OpenAI GPT-5 prompting guide** (openai-cookbook `examples/gpt-5/gpt-5_prompting_guide.ipynb`;
src/oai-gpt5.txt:250,270-272). "poorly-constructed prompts containing contradictory or vague instructions can be more
damaging to GPT-5 than to other models, as it expends reasoning tokens searching for a way to reconcile the
contradictions". The fix they show is rewriting one rule so both hold: "Changing auto-assignment to occur after
contacting a patient … to be consistent with only scheduling with consent" and "Adding Do not do lookup in the
emergency case … to let the model know it is ok to not look up in case of emergency."
Implies: resolve a conflict by rewriting a rule's scope (an explicit exception that both texts agree with), not by a
precedence sentence.

**F6. OpenAI GPT-4.1 prompting guide** (src/oai-gpt41.txt:123,125). "Check for conflicting, underspecified, or wrong
instructions and examples. If there are conflicting instructions, GPT-4.1 tends to follow the one closer to the end of
the prompt." "It’s generally not necessary to use all-caps or other incentives … if your existing prompts include these
techniques, it could cause GPT-4.1 to pay attention to it too strictly."

**F7. Harness-IF (arXiv 2608.11727, PDF)** (src/ax-2608.11727.txt:517-528, 399, abstract). Rules were moved between
five surfaces of a deployed agent (system prompt SP, tool description TD, skill description SD, project file PF, user
instruction UI). In counterbalanced conflicts: "System prompts, project files, and user instructions tie exactly for the
best mean rank … They precede tool descriptions at 3.78 and skill descriptions at 4.56"; "we interpret it as a pooled
cross-build tendency, not a universal hierarchy". Also "every model is worse on against-prior rules, by 3.6 to 7.4
points" (rules that oppose what the model would do unprompted); Claude-Haiku-4.5: Acc 79.0, AP-Acc 71.9.
Implies: (i) a rule that must win in a conflict should not live only in a tool or skill description; (ii) a rule that
goes against the model's default (e.g. "ask, do not pick") is followed less than one that agrees with it.

**F8. "Your Prompt Is Not the Only Prompt" (arXiv 2608.08254)** (src/ax-2608.08254.txt:281, abstract). Schema (tool
side) descriptions conflicting with the system prompt: "Claude Haiku 4.5 showed the strongest schema sensitivity:
accuracy dropped from 52.50% to 7.08%"; "the bigger discipline is maintaining a single source of truth and preventing
prompt/schema drift." Implies: on a Haiku-class model, text on the tool side can override the system prompt; the same
rule must never be stated differently in two places.

**F9. AgentIF (arXiv 2505.16944)** (src/ax-2505.16944.txt:549,571,589,594). "models perform much lower on the condition
and tool constraints"; for condition constraints "a substantial portion (above 30%) of errors are due to incorrect
condition checks"; for tool constraints "disallowed tool usage and omission of required tools constitute the primary
errors"; meta constraints (selection, prioritization between other constraints): "models generally perform the worst on
constraint selection. One possible reason is that the meta constraint may conflict with the original constraints";
"performance degradation as instruction length increases". Implies: rules of the form "if X then do Y, else Z" and
"this rule overrides that one" are the weakest kind; each should be few and have an easily checked condition.

### 1b. Where to put what

**F10. Anthropic, change tools or instructions** (platform.claude.com …/preserved-thinking/change-tools-or-instructions.md;
src/pc-change-tools-instr.md:37,39,189,199). "Keep `system` the same on every request. Put your own instructions in a
`role: "system"` message at the end, and send one only when something has changed." "Put an updated value in its own
text block of the user message you’re about to send". "A reminder that must come with every turn is different: send
one that clears itself" (`clear_at: "next_user_message"`). "After tool results, Claude Sonnet 5.5 and Claude Haiku 5.5
can ignore a user’s words in a system message as a prompt injection." Also: "A system message doesn’t guarantee that
Claude follows an instruction, so apply limits such as read-only mode in the code that runs your tools."

**F11. Anthropic, Prompting Claude Haiku 5.5** (src/pc-haiku55.md, section "Mid-turn user messages" and the top note).
"Keep harness notices, such as reminders, in a separate mid-conversation system message. Never put a notice and the
user’s words in the same block." "To change instructions partway through a conversation, put them in the newest turn."
Implies for Haiku 5.5: user words in the user turn; harness notices in their own block (system message where the
platform takes one).

**F12. Claude Code hooks, `additionalContext`** (code.claude.com/docs/en/hooks.md; src/cc-hooks.md:1205,1230-1236).
"Claude Code wraps the string in a system reminder". "Write the text as factual statements rather than imperative
system instructions. Phrasing such as "The deployment target is production" … reads as project information. Text framed
as out-of-band system commands can trigger Claude's prompt-injection defenses, which causes Claude to surface the text to
you instead of treating it as context." "For instructions that never change, prefer CLAUDE.md."
Implies: the harness's per-turn note on Claude (hook context) should be facts, not orders; static rules belong in a
standing channel.

**F13. Position effects.** Lost in the Middle (arXiv 2307.03172, abstract): "performance is often highest when relevant
information occurs at the beginning or end of the input context, and significantly degrades when models must access
relevant information in the middle". GPT-4.1 guide (src/oai-gpt41.txt:75): "place your instructions at both the
beginning and end of the provided context … If you’d prefer to only have your instructions once, then above the provided
context works better than below." Serial Position Effects (arXiv 2406.15981, abstract): primacy and recency effects are
"widespread", and prompt mitigations are "inconsistent".

**F14. IFScale (arXiv 2507.11538)** (src/ax-2507.11538.txt:231,239-241,263, Table 1). claude-3.5-haiku accuracy at 10,
50, 100, 250, 500 instructions: "98.0% 78.0% 43.4% 16.6% 8.5%" ("exponential decay"); "bias towards earlier
instructions"; small models' errors are mostly omission ("complete instruction dropping"). Implies: on a small model
every extra standing rule costs adherence to the others; the important rule goes first.

**F15. Same Task, More Tokens (arXiv 2402.14848)** (src/ax-2402.14848.txt:182). "LLMs quickly degrade in their
reasoning capabilities, even on input length of 3000 tokens … a drop in accuracy from 0.92 to 0.68."

**F16. Anthropic, Effective context engineering** (anthropic.com/engineering; src/anth-context-eng.txt).
"good context engineering means finding the smallest possible set of high-signal tokens"; "teams will often stuff a
laundry list of edge cases into a prompt … We do not recommend this"; "If a human engineer can’t definitively say which
tool should be used in a given situation, an AI agent can’t be expected to do better"; recommended "distinct sections
(like … ## Tool guidance …)".

**F17. Claude Agent SDK, modifying system prompts** (code.claude.com/docs/en/agent-sdk/modifying-system-prompts.md;
src/cc-sdk-prompts.md:23-48). The `claude_code` preset is for "a coding agent operating in a repository, with a human
watching"; write your own for a "Different surface … Different identity … Different permission model … Non-coding
tasks: most of Claude Code's prompt is coding guidance. For research, content, or operations agents, that guidance
competes with the instructions you actually need." CLAUDE.md "injects their content into the conversation and leaves
the system prompt untouched".

**F18. Anthropic, text other people can edit** (src/pc-change-tools-instr.md, "Text that other people can edit").
"Ask whether your user would expect Claude to trust a file, such as an `AGENTS.md` … If not, send its text only in a
`tool_result` block"; "An instruction file that only you control can go in a system message". Implies: a host CLI that
demotes AGENTS.md (Kimi, C28) is following a published safety pattern; the operator's own prompt needs an operator
channel, not a project file.

### 1c. How to write a tool description and a skill description

**F19. Anthropic, define tools** (platform.claude.com …/tool-use/define-tools.md; src/pc-define-tools.md:107-118).
"Provide extremely detailed descriptions. This is by far the most important factor in tool performance … What the tool
does; When it should be used (and when it shouldn’t); What each parameter means …; Any important caveats or
limitations … Aim for at least 3–4 sentences". "Fewer, more capable tools reduce selection ambiguity". "prefix names with
the service … This makes tool selection unambiguous".

**F20. Anthropic, Writing effective tools for agents** (src/anth-writing-tools.txt). "When tools overlap in function or
have a vague purpose, agents can get confused about which ones to use." "you can prompt-engineer your error responses to
clearly communicate specific and actionable improvements"; "Tool truncation and error responses can steer agents".
"Even small refinements to tool descriptions can yield dramatic improvements."

**F21. Anthropic, Building effective agents** (src/anth-bea.txt:150,160-161). "Tool definitions and specifications
should be given just as much prompt engineering attention as your overall prompts." "Poka-yoke your tools. Change the
arguments so that it is harder to make mistakes." (absolute-path example: "the model used this method flawlessly").

**F22. OpenAI o3/o4-mini function-calling guide** (src/oai-o3.txt:77,79,231,235). "A function’s description is the
ideal place to clarify both when the function should be invoked and how its arguments should be constructed." "the
function description defines what it does, how to invoke it. Developer instructions provide guidance to the agent using
the tools. So if there are multiple tools that could be used for a similar purpose, the developer can disambiguate
between them in the instructions." "fewer than ~100 tools and fewer than ~20 arguments per tool is considered
in-distribution". "If multiple tools have overlapping purposes or vague descriptions, models may call the wrong one or
hesitate to call any at all."

**F23. OpenAI GPT-4.1 guide** (src/oai-gpt41.txt:40-42). "exclusively use the tools field to pass tools … we observed a
2% increase in SWE-bench Verified pass rate when using API-parsed tool descriptions versus manually injecting the
schemas into the system prompt." Examples belong in "an `# Examples` section in your system prompt … rather than adding
them into the "description" field, which should remain thorough but relatively concise."

**F24. MCP tool descriptions are smelly (arXiv 2602.14878)** (abstract). "97.1% of the analyzed tool descriptions contain
at least one smell, with 56% failing to state their purpose clearly"; augmenting all components "improves task success
rates by a median of 5.85 percentage points … but … increases the number of execution steps by 67.46% and regresses
performance in 16.67% of cases"; "compact variants … often preserve behavioral reliability while reducing unnecessary
token overhead".

**F25. Anthropic, skill authoring best practices** (platform.claude.com …/agent-skills/best-practices.md;
src/pc-skills-best.md:203-215). "The `description` field … should include both what the Skill does and when to use it."
"Always write in third person. The description is injected into the system prompt". "Include both what the Skill does
and specific triggers/contexts for when to use it." Example: "Extract text and tables from PDF files … Use when working
with PDF files or when the user mentions PDFs".

**F26. Claude Code skills docs** (code.claude.com/docs/en/skills.md; src/cc-skills.md:421-422,1073-1080). "Put the key
use case first: the combined `description` and `when_to_use` text is truncated at 1,536 characters". When Claude stops
following a skill: "Claude skipped a rule that must hold every time: move the rule into a hook"; "word the guidance so it
applies to the whole task".

**F27. Deep Agents skills docs** (docs.langchain.com/oss/python/deepagents/skills.md; src/lc-da-skills.md:208,246,2304-2306).
"A good description tells the agent both what the skill does and when to activate it, with specific keywords"; "As the
number of skills with similar descriptions grows, the agent's ability to select the right one degrades"; "If multiple
skills have similar descriptions, the agent may skip the right one or pick the wrong one"; "Pin the skill. When the user
or your app already knows which skill applies … The agent then gets the skill's instructions without having to choose".

**F28. anthropics/skills, skill-creator** (raw.githubusercontent.com/anthropics/skills/main/skills/skill-creator/SKILL.md;
src/gh-skill-creator.md:67,398). "currently Claude has a tendency to "undertrigger" skills -- to not use them when they'd
be useful. To combat this, please make the skill descriptions a little bit "pushy"" (example: "Make sure to use this
skill whenever the user mentions dashboards … even if they don't explicitly ask for a 'dashboard.'"). "Claude only
consults skills for tasks it can't easily handle on its own — simple, one-step queries … may not trigger a skill even if
the description matches perfectly, because Claude can handle them directly with basic tools."

**F29. Anthropic, prompting best practices (Opus 4.5/4.6)** (src/pc-best-practices.md:493,530-532). "If your prompts were
designed to reduce undertriggering on tools or skills, these models might now overtrigger. The fix is to soften any
aggressive language. Where you might have said “CRITICAL: You MUST use this tool when...,” you can use more normal
prompting such as “Use this tool when...”". "Instructions such as “If in doubt, use [tool]” cause overtriggering."
Measured on Opus, not Haiku (per the doc's own caveat, quoted at the top). F28 and F29 pull in opposite directions; only
a test on Haiku settles which applies here.

**F30. Signal or Noise? Agent Skills in Web Development (arXiv 2608.23067)** (abstract). "target Skill injection reduces
mean Pass@2 by 1.3% to 4.2% … with gains in only 17% to 36% of Skill-project pairs"; "some models are length-distracted
… while others are content-misled"; "anti-pattern rules outperform example-heavy content within helpful Skills".
Implies: a skill being read is not the same as a skill helping; READ NOT FOLLOWED is a content question.

### 1d. Tool count and loading

**F31. Anthropic, Advanced tool use** (anthropic.com/engineering/advanced-tool-use; src/anth-advanced-tool-use.txt).
"The most common failures are wrong tool selection and incorrect parameters". With the Tool Search Tool "Opus 4 improved
from 49% to 74%, and Opus 4.5 improved from 79.5% to 88.1%" on MCP evaluations with large libraries. "Keep your three to
five most-used tools always loaded, defer the rest." Tool use examples: "improved accuracy from 72% to 90% on complex
parameter handling."

**F32. Claude Code MCP docs** (code.claude.com/docs/en/mcp.md; src/cc-mcp.md:2149,2157-2170,2182). "Tool search keeps
MCP context usage low by deferring tool definitions until Claude needs them. Only tool names and server instructions load
at session start". "Server instructions help Claude understand when to search for your tools, similar to how skills
work … explain: What category of tasks your tools handle; When Claude should search for your tools". Server instructions
and an upfront tool description are cut at 4,096 characters: "put critical details near the start". Per-tool
`"anthropic/alwaysLoad"` loads a tool up front.

**F33. Tool count studies.** RAG-MCP (arXiv 2505.03275, abstract): passing only retrieved tool descriptions "more than
triples tool selection accuracy (43.13% vs 13.62% baseline)". Less is More (arXiv 2411.15399, abstract): "selectively
reducing the number of tools available to LLMs significantly improves their function-calling performance" (edge /
small models). LangChain context engineering (src/lc-context-eng.md:452): "Too many tools may overwhelm the model
(overload context) and increase errors".

### 1e. Asking for clarification

**F34. OpenAI Model Spec, clarifying questions** (src/oai-modelspec.md:3511-3530). "GPT should weigh the cost of
incorrect assumptions against the inconvenience of asking"; "attempt to fill information gaps using context or trusted
external sources … resorting to direct user queries only when uncertainty persists"; "Trivial questions … may be better
if stated as an assumption that the user can correct"; "Unless the cost of making the wrong assumption is too high or the
task is too ambiguous … GPT typically should take a stab at fulfilling the request".

**F35. OpenAI GPT-5 guide, eagerness** (src/oai-gpt5.txt:65-70). Their persistence prompt says "Do not ask the human to
confirm or clarify assumptions"; and "it can be helpful to clearly state the stop conditions … and define when, if ever,
it’s acceptable for the model to hand back to the user. For example … the checkout and payment tools should explicitly
have a lower uncertainty threshold for requiring user clarification, while the search tool should have an extremely high
threshold". Implies: the ask/act threshold is best stated per kind of action, not as one global sentence.

**F36. HiL-Bench (arXiv 2604.09408)** (src/ax-2604.09408.txt:214,417-419). "Models achieve 75–89% pass@3 with complete
information but only 4–24% when they must judge when to ask, despite access to ask_human()"; "The GPT family exhibits low
recall … it rarely asks for help"; "poor help-seeking is a model-level flaw".

**F37. Ambig-SWE (arXiv 2502.13069)** (abstract). "models struggle to distinguish between well-specified and
underspecified instructions. However, when models interact for underspecified inputs, they effectively obtain vital
information … up to 74% over the non-interactive settings".

**F38. Learning to Ask / NoisyToolBench (arXiv 2409.00557)** (abstract). "LLMs tend to arbitrarily generate the missed
argument, which may lead to hallucinations"; prompting to "ask questions to users whenever they encounter obstacles"
(AwN) "significantly outperforms existing frameworks".

**F39. Structured uncertainty for clarification, SAGE (arXiv 2511.08798)** (abstract). Uncertainty "over tool parameters
and their domains" gives "7-39% higher coverage on ambiguous tasks while reducing clarification questions by 1.5-2.7x
compared to strong prompting". Implies: whether to ask is best decided on a concrete parameter that has several valid
values, not on the prose of the request.

**F40. CLAMBER (arXiv 2405.12063)** (abstract). "current LLMs … limited practical utility … in identifying and
clarifying ambiguous user queries, even enhanced by chain-of-thought (CoT) and few-shot prompting. These techniques may
result in overconfidence".

### 1f. Small-model specifics (Haiku)

**F41. Prompting Claude Haiku 5.5** (src/pc-haiku55.md). "With a long coding-agent system prompt at `low` effort, it
sometimes stops early and hands the task back to the user" (suggested text: "Keep working until everything the user
asked for is done, and only stop to ask when you can't go on without the user or before a risky step."). "When you give
Claude Haiku 5.5 a search tool, also give it today’s date … Render the date once … When a conversation continues on a
later day, give the new date in the newest turn". "Avoid blanket instructions such as “search for any present-day
factual question…” … that instruction made the model search on half of the prompts that needed no search."
"The rules in this system prompt hold for the whole conversation" (chatbot adherence text; "In Anthropic’s testing,
this text made the model keep to its system prompt more often").

**F42. Haiku in the cited benchmarks.** F14 (claude-3.5-haiku: 98% at 10 instructions, 78% at 50, 43.4% at 100); F8
(Haiku 4.5 most swayed by conflicting tool-side text, 52.50% → 7.08%); F7 (Haiku 4.5 AP-Acc 71.9, 7.2 points below its
accuracy on rules that agree with its defaults). No source fetched tested Haiku 5.5 on instruction conflicts.

### 1g. Composing with a host framework's base prompt

**F43. OpenAI Agents SDK, SandboxAgent** (raw github openai/openai-agents-python `docs/sandbox/guide.md`;
src/oai-agents-sandbox.md:119,135-136,154,174). "It builds the final instructions in a fixed order: the SDK's default
sandbox prompt, or `base_instructions` if you explicitly override it, then `instructions`, then capability instruction
fragments …". "`base_instructions` | Advanced escape hatch that replaces the SDK sandbox prompt." "Avoid … restating tool
docs that built-in capabilities already inject".

**F44. Deep Agents prompt assembly** (installed deepagents 0.7.38 `graph.py:369-380`; docs src/lc-da-customization.md:4610,1178).
"The final authored prompt is assembled as `USER` -> `BASE` -> `SUFFIX`"; a `HarnessProfile` can carry "a custom base
system prompt …, an appended suffix …, tool description overrides, tools or middleware to exclude … and edits to the
auto-added general-purpose subagent"; the general-purpose subagent "is auto-added unless a harness profile disables it".

**F45. Claude Agent SDK** (F17) and **Claude Code skills** (F26): a custom `system_prompt` string replaces the preset;
`skills` can be a list ("context filter", per skills-root-cause §6.D, from SDK types.py).

**F46. Kimi Code** (read from the installed bundle, not run: `kimi-code/dist/main.mjs` option text): "--agent <name>
Agent profile to start the new session with. Custom profiles are discovered from agent directories or loaded via
--agent-file." The archived kimi-cli docs (raw github MoonshotAI/kimi-cli `docs/en/customization/agents.md:37,52`) show an
agent file with `system_prompt_path`. Whether this reaches a Kimi Code session started over ACP is **not verified**.

**F47. LangChain middleware** (src/lc-context-eng.md:114-126,452): `@dynamic_prompt` builds the system prompt per model
call; "Dynamic tool selection adapts the available toolset based on … conversation stage". Implies: on LangChain the
system channel and the offered tool list can both be derived per call.

---

## 2. APPLICATION

Legend: each option is consistent with the repo's design rules (one decision point; a framework's own feature used as it
is; a framework's duplicate of a harness layer off; harness tools only as fallbacks; generic mechanisms; nothing lost
silently) unless it says otherwise. **SOURCED (Fn)** means the cited findings directly support the option's premise;
**HYPOTHESIS** means the option is plausible but its effect on this system is unproven (test: section 4).

### 2a. The 48 conflicts

| id | applicable findings | options (marked) |
|---|---|---|
| C01 AskUserQuestion vs WHEN_TO_ASK (claude, kimi) | F3, F4, F5, F7 (against-prior), F8 (Haiku follows tool-side text), F12, F34, F39 | (a) Rewrite WHEN_TO_ASK so it agrees with the CLI tool's own boundary instead of contradicting it: the CLI texts say pick "the obvious option" / "When you can infer the answer from context"; the harness text states, as a fact, that a name matching several items has no obvious option. Both texts then hold. **SOURCED (F5: fix by scoping so both hold; F3/F4: precedence statements do not work)**. Effect on target-14: **HYPOTHESIS** (E4). (b) "this overrides AskUserQuestion" sentence: **contra-indicated (F3, F9 meta constraints)**. (c) On Claude, phrase the note as facts, not orders: **SOURCED (F12)**. (d) Surface the ambiguity where the decision is made, as data (e.g. the lookup result says "14 match"): already the case (find_sku `matches:14`); no harness change. |
| C02 ask_user offered then refused (graph) | F9 (disallowed tool usage), F19 ("when it shouldn't"), F21, F22 | (a) Do not offer a tool every call of which is refused: bind per call (D3 in asking report). **SOURCED (F21 poka-yoke, F22 "hesitate"/wrong call, F33 fewer tools)**. (b) If the tool must stay bound, its description says when it cannot run and what to do instead, in the same words as the refusal. **SOURCED (F19, F20 actionable errors)**. (c) Reword UNASKED to not assert "nobody is here". **SOURCED (F1: tool output is information; a false statement there steers anyway, F20)**. |
| C03 app pickers named, not offered (graph) | F9 (tool name errors), F8 | (a) Derive the note from the offered tools: drop "Ask with the app's tool" when no app tool is offered. **SOURCED (F8 single source of truth; F9)**. (b) Bind app tools per call (same mechanism as C02a). **HYPOTHESIS** on effect. |
| C04 no asking rule in code-started runs | F34, F35, F36 | (a) Give code-started runs the same ask/act rule, stated for that run ("no question can be answered in this run: when several items fit, answer for the likeliest and name the others"). **SOURCED (F35: state when hand-back is acceptable; F34: assumption the user can correct)**. (b) Keep absent: arms then differ from graph (C02). Effect: **HYPOTHESIS** (E3b). |
| C05 schedule_task "choices" vs WHEN_TO_ASK "act" | F5, F6, F8, F9, F34, F35 | (a) One rule, stated once: choices only when no single runnable schedule fits; else make it and list `inferred`. Put the rule in schedule_task's description (tool-specific, F19/F22) and remove the ask/act sentence for schedules from anywhere else. **SOURCED (F5, F8)**. Effect: **HYPOTHESIS** (E5). (b) Exception in WHEN_TO_ASK: weaker; meta constraint **(F9)**. |
| C06 `inferred` confirmation skipped in code | F10 ("apply limits … in the code"), F21 | Make code match the text (in progress) or the text match code. **SOURCED (F21: correct by construction)**. A text cannot fix a code path. |
| C07 alike update dropped fields | — | Fixed on branch. Code fault, not instruction. |
| C08 "history above" placed before history (graph) | F2, F10, F13 | (a) Append each turn's context after the history (new id), as F10 prescribes for updated values ("add the update at the end"). **SOURCED (F10, F13 recency)**. (b) Reword without "above": fixes the false word only. |
| C09 graph lacks date + schedule facts | F41 (date for Haiku), F10 | Put the per-run facts in the context the graph does receive. **SOURCED (F41: give the date; F10: updated values in the newest turn)**. Effect on `date` calls: **HYPOTHESIS** (E8). |
| C10 graph: shell offered, no outputs rule | F19 (caveats in the description), F20 | Put the outputs rule on the harness shell's own description (`sandbox_exec`), so it travels wherever the tool does. **SOURCED (F19, F22)**. Effect: **HYPOTHESIS** (E6). |
| C11 graph: no freshness marks | F10 | Same channel as C09. **SOURCED (F10)**. |
| C12 refused tools in fired runs (graph) | F21, F22, F33, F9 | Bind a fired-run subset per call. **SOURCED (F21, F33)**. |
| C13 "cannot be read" while list_runs bound | F8 | Fixed on branch. The fix is an instance of "derive the text from the tools" (F8). |
| C14 Deep Agents "/ not accessible" vs harness "read in code" | F8, F44 | (a) Use Deep Agents' own switch to make the text true (the harness already edits the section): add the host mappings, or drop the "/" line. **SOURCED (F8)**; editing a framework text is the owner's call. (b) Drop the harness's CSV-for-code sentence on this arm. |
| C15 Deep Agents "host shell" vs "isolated sandbox" | F8, F44 | Deep Agents' own texts disagree with each other in one request. Use the `HarnessProfile` tool-description override (F44) to give `execute` one true sentence per mode. **SOURCED (F44 exists; F8)**. Effect: **HYPOTHESIS** (no failing row). |
| C16 task + store_analyst (+ start_async_task) | F16, F19, F20, F22, F44 | (a) Deep Agents arms: present the team's sub-agents as `task` subagent types, and disable the auto-added general-purpose subagent when named ones exist (F44: "auto-added unless a harness profile disables it"). **SOURCED (F20 overlap confuses; F44 switch exists)**. (b) Keep both and disambiguate in the system text (F22 says this is the developer prompt's job). **SOURCED (F22)**, weaker (F16). |
| C17 STALE marker ×N + NOTE | F8, F14, F16 | Keep one mechanism: the per-result marker (it sits on the value it qualifies) or the note. **SOURCED (F8 one source; F14/F16 fewer tokens)**. Which one: **HYPOTHESIS** (E7). |
| C18 NOTE twice | F8 | Fixed on branch. |
| C19 query_result named before offered | F9 | Fixed on branch. Instance of the derivation rule. |
| C20 REST names `load_skill(name)` (osb) | F9, F8 | Fixed on branch. Generic form: the harness names a framework tool only by reading its actual schema. |
| C21 `.agents/<skill>` path absent from the shell | F9 | Fixed on branch. |
| C22 kept table name refused after resume | F20 | Fixed on branch. |
| C23 promised answer, run error | F20 | Fixed on branch. |
| C24 SDK base prompt names `apply_patch`, absent section | F17, F43, F8 | Set `base_instructions` to a short non-coding base (the SDK's documented escape hatch). **SOURCED (F43, F17 analogous on Claude)**. |
| C25 SDK "same computer … reference the file path" vs outputs/ | F43, F8, F3 | Same as C24: replace the base, do not append a correction after it. **SOURCED (F43; F3/F4 appended corrections do not reliably win)**. Effect on delivery rows: **HYPOTHESIS** (E6). |
| C26 SDK "keep going … autonomously" vs "ask which one" | F35, F41, F43 | Same as C24. **SOURCED (F35: GPT-5's own persistence text is what reduces asking)**. |
| C27 save_as beside exec_command | F20, F22, owner's rule | Recognise `exec_command` as a shell (`telemetry.SHELLS`) so the fallback stays off. **SOURCED (F20 overlapping tools; repo rule)**. |
| C28 Kimi demotes AGENTS.md | F18, F46, F2 | (a) Deliver the team prompt through Kimi's agent profile / system-prompt slot if ACP allows it. **HYPOTHESIS** (F46: the option exists in the CLI; ACP path unverified; the cli-native-channels work should establish it). (b) Accept: Kimi is following a published safety pattern (F18). (c) Put the team's key rules in `<system-reminder>` text: imitates Kimi's own privileged channel from the user side; **contra-indicated** (F11/F12: notice and user's words apart; injected "authoritative" text may trip injection defences). |
| C29 Kimi "confirm risky actions" vs "approvals are asked for you" | F5, F12, F34 | State the fact Kimi's rule hinges on: "Each action that needs approval is paused for the person by the harness before it runs." Kimi's own rule ("unless a standing instruction authorizes it in advance") then resolves itself. **SOURCED (F5: scope so both hold; F12: facts)**. Effect: **HYPOTHESIS** (no row). |
| C30 Kimi "run `date`" vs harness hour | F41, F10, F5 | Give the hour as the user's, in the newest turn, and say what `date` would show ("the machine's clock, UTC"). **SOURCED (F41 date in prompt; F5 scope)**. Effect: **HYPOTHESIS** (E8). |
| C31 "interrupted by the user" vs RESUMED_CALL | F5, F10, F12 | Word RESUMED to name the same event as Kimi's reminder ("the pause above was for the person's approval, which is now given"). **SOURCED (F5, F12)**. Kimi's "never retry the same call unchanged": the resume text should say the call is not a retry of a denial. **HYPOTHESIS**. |
| C32 "Waiting for a person's approval." on a question | F20 | Separate marker for a question pause. **SOURCED (F20: tool results steer; wrong text steers wrongly)**. |
| C33 Claude's bundled `loop` skill beside schedule_task | F20, F27, F33 | Pass the run's skills as a list instead of `"all"` (the SDK's own filter). **SOURCED (F27 similar descriptions degrade; F33)**. |
| C34 Claude Code coding texts in a retail agent | F17, F14, F16 | Use the SDK's documented custom prompt and leave coding tools as the team chose. **SOURCED (F17: "that guidance competes with the instructions you actually need")**. Already a string prompt; the remaining coding texts are tool descriptions and reminders (owner's call which tools). |
| C35 bare tool names on CLIs | F9 (tool name errors), F32 | Name tools as the request offers them (`mcp__trellis__list_runs`), from the offered list. **SOURCED (F9)**. Effect: **HYPOTHESIS** (possible link to bf3-mixed rows). |
| C36 "data reference" with no UI | F8, F9 | Say "data reference" only when render_ui is offered (derivation rule). **SOURCED (F8, F9)**. |
| C37 react's read_file has Deep Agents' editing text | F8, F19 | One description per tool name across arms (owner's call whether Deep Agents' or the harness's). **SOURCED (F8)**. |
| C38 graph query_result bound with no kept result | F9, F21 | Bind on first kept result (per-call binding, C02a) or add the kept-result line. **SOURCED (F21, F33)**. |
| C39 figures re-ask only on LangChain arms | F10 ("apply limits … in the code"), F26 ("a rule that must hold every time: move the rule into a hook") | Move the check to the harness's one answer decision point (all adapters: openai output guardrail, CLI Stop hook). **SOURCED (F26: Claude Code's own doc says every-time rules belong in a hook, not text)**. Effect: **HYPOTHESIS** (E7b). |
| C40 kept-result line only on middleware arms | F8 | Same line, same words, on every arm where query_result is offered. **SOURCED (F8)**. Effect: **HYPOTHESIS** (E7). |
| C41 sub-agent lacks kept-result line (deep arms) | F8 | As C40. |
| C42 placement differs by arm | F2, F7, F10, F11, F12, F13 | One placement rule per kind of text (section 3, R2). **SOURCED (F2/F7: placement changes rank; F10/F11 where updates go)**. |
| C43 Kimi "not a sandbox" vs runs in sandbox | F5, F8 | State the fact in the run's environment note ("commands run in this run's sandbox, not the user's machine"). **SOURCED (F5)**. |
| C44 Deep Agents "Sources labeled" noise | F16 | Leave (framework text) or strip with the profile. Low. |
| C45 ToolNode error lists only Deep Agents' tools | F20 | Framework text; low. If edited: list the run's actual tools. **SOURCED (F20 actionable errors)**. |
| C46 Claude Write outside folder pauses forever | F10, repo rule (one decision point) | Decide Write like Bash at the harness's decision point (governance), not by text. **SOURCED (F10: limits in code)**. |
| C47 "on view call_13" | F20 | Reword to name what the model saw. Low. |
| C48 CHANGES vs KEPT_SAID | F5, F9 | Scope CHANGES so both hold ("for a current value"). **SOURCED (F5)**. |

### 2b. The recurring failure mechanisms in the three root-cause reports

**Skills (skills-root-cause.md, 37 rows)**

- **S1. NEVER OPENED with a complete listing (21 rows; claude 8, kimi 4, osb 3, others 1-2).**
  - F28: "Claude only consults skills for tasks it can't easily handle on its own … simple, one-step queries … may not
    trigger a skill even if the description matches perfectly". Every NEVER OPENED row is a short data question the
    model could answer with stock_level/demand_forecast (skills-root-cause §4a). **SOURCED** as the likely mechanism.
  - F25/F26/F27: descriptions should say when to use. The bench descriptions say only what ("How to tell whether a SKU's
    stock is running low"). Options: give descriptions a "Use when …" clause (team/benchmark side, **SOURCED F25-F27**);
    or a "pushy" clause (**SOURCED F28**, with the overtrigger risk of **F29**). Effect on Haiku: **HYPOTHESIS** (E2).
  - The claude drop r5 → r10 coincides with data tools loaded up front (alwaysLoad). F31/F32/F33 report better
    selection with fewer loaded tools; F32 says server instructions play the skills-like "when to search" role.
    Option: return to deferred loading for the declared data tools (Claude Code's default), keep 3-5 front-end tools
    loaded (F31's advice). **SOURCED (F31-F33)** that fewer loaded tools improve selection on other models; causal on
    Haiku here: **HYPOTHESIS** (E1). r5 18/20 vs r10 12/20 is one-sided Fisher p = 0.032, but other commits also changed.
  - Kimi says "BLOCKING REQUIREMENT … you MUST call this tool" and still misses 4/20: consistent with F3/F29 (emphasis is
    not a reliable lever). **SOURCED** as evidence against "add MUST".
  - Deep Agents passes 20/20 with a listing that adds a 3-step "how to use skills" procedure and per-skill "-> Read
    `/skills/<name>/SKILL.md`". **HYPOTHESIS** that the procedure wording causes it (E2 arm c).
- **S2. WRONG SKILL (3 rows: "get scarce" loaded stock-cover, not stock-watch).** F27: "similar descriptions … pick the
  wrong one"; F25: key terms in the description. Option: descriptions that name the distinguishing trigger ("Use when the
  user wants to be told later", "Use when the user asks now"). **SOURCED (F25, F27)**; team side.
- **S3. READ NOT FOLLOWED (13 rows; Total row, "make no file", order of steps).** F30: skill content can mislead; F14:
  omission errors dominate on small models; F26: "a rule that must hold every time: move the rule into a hook";
  F9: condition constraints ("its other cells empty") are the weakest kind. Options: put the critical format rule first in
  SKILL.md (F14 primacy, F26 compaction keeps the start) **SOURCED**; check output against the skill's declared rules in
  code (F26) **SOURCED** as a mechanism, but a per-skill check is team side. Effect: **HYPOTHESIS**.
- **S4. Two mechanisms past the cap (osb).** Fixed on branch (C20); F8 is the general rule.

**Asking (asking-root-cause.md, 36 rows)**

- **A1. Asked in the reply although a question tool was offered (rec-*, 15 rows; framework arms 52% pass, flips
  between rounds).** F36: when-to-ask judgment is a model-level weakness even on frontier models; F19/F22: the tool's
  own description should say when to use it; the current `ask_user` description is one sentence ("Ask the user what only
  they can tell you, and wait for the answer."), below the 3-4 sentences F19 asks for, and the channel order lives in the
  note ("Ask with the app's tool when one fits, else your question tool, else in your reply"), a 3-branch condition
  (F9). Options: (a) put the channel rule in `ask_user`'s own description ("Use this, not your reply, for any question
  to the user while this tool is offered: the app shows it as a form and waits") **SOURCED (F19, F22)**; (b) keep it in
  the note but as one plain rule (B2 in the asking report) **SOURCED (F9)**. Effect: **HYPOTHESIS** (E3).
- **A2. CLI tool text vs harness note (target-14).** See C01. **SOURCED** that the conflict is the cause class (F3, F4,
  F8: Haiku follows tool-side text in conflict; claude 0/5, kimi 1/5 over rounds vs react 6/6).
- **A3. Tool offered then refused (graph, 4 rows).** See C02.
- **A4. Rule absent in code-started runs (bf2-clarify-01).** See C04. The behaviour of all nine arms equals F34's default
  ("take a stab … state assumptions"): the harness is silent, so the model's default rules.
- **A5. Two sanctioned paths (typo-weekly, team-time).** See C05. F5/F6: with a conflict the model's choice is unstable;
  GPT-4.1 "tends to follow the one closer to the end". The schedule_task description comes after the note in no arm
  consistently (C42), which **HYPOTHESIS** explains run-to-run flips.
- **A6. App pickers not offered (graph front-*).** See C03.
- **A7. `pick_date` offered but `ask_user(kind=date)` used (deep arms).** F20/F22 overlapping tools; F33 more tools on
  the deep arms (34-35 vs 26). Option: `ask_user` is not offered for a value an app control asks for… but it is a general
  question tool, so it must stay. **HYPOTHESIS** that tool count is the factor (asking report capture 4).
- **A8. Over-asking (kimi weekly-fri) and re-asking after an answer (deepagents answer-other).** F34 ("Trivial
  questions … stated as an assumption"), F39 (decide on a parameter with several valid values). Model error with clear
  text; no instruction change indicated.

**Reasoning (reasoning-root-cause.md, 47 rows)**

- **R1. Hand arithmetic with all operands present; the figures check exists only on LangChain arms (claude, openai,
  osb rows).** F26: "a rule that must hold every time: move the rule into a hook"; F10 limits in code. Option: one
  answer check at the harness's decision point for every adapter (C39). **SOURCED** as the right layer; effect
  **HYPOTHESIS** (E7b).
- **R2. Stale value not refreshed after "New stock is in" (bf3-mixed-01#2, 4 rows).** Values relayed from another run's
  answer carry no freshness mark. F10/F41 (state the changed fact in the newest turn). Option: mark relayed figures the
  same way as replayed results. **HYPOTHESIS** (r7 passed with the same request shape).
- **R3. Tool description states a rule, model broke it ("by date: in date order" + `top`).** F19: caveats belong on the
  parameter they affect; F31: input examples raised parameter accuracy 72→90%. Benchmark tool (team side); option:
  repeat the rule on `top`. **SOURCED (F19, F31)**.
- **R4. File written outside outputs/ despite the note and two tool-result warnings (openai cando-01/02).** The rule is
  in the system text; `sandbox_exec`'s description is "Run a shell command (sh -c; python3 too; stopped after 120 s)".
  F19/F22: the tool's own description is where how-to-use and caveats go; F21: poka-yoke (e.g. the command starts in
  outputs/, or the result says the exact path to use). **SOURCED** for placement; effect **HYPOTHESIS** (E6).
- **R5. Inferred cadence not confirmed.** Code (C06).
- **R6. Note wrong in the request (H2).** Fixed (C13).
- **R7. Ignored the user's answer or the limit (answer-other, at-cap).** Model, clear text. F14 (small-model omission)
  is the only general finding that applies; no change indicated.

---

## 3. PROPOSED INSTRUCTION ARCHITECTURE (proposal, not decision)

One rule set for every adapter. Each element marked.

**R1. One owner per job.** For each job the harness checks whether the framework has its own feature; if yes, the
framework's feature and its own text do the job and the harness sends no text that restates or contradicts it; if no,
the harness's fallback tool carries the job and its text. (Repo rule; SOURCED by F43 "Avoid … restating tool docs that
built-in capabilities already inject", F8 single source of truth, F20 overlap confuses.)

| job | framework owns it where | harness owns it where | today |
|---|---|---|---|
| open a skill | Claude Code `Skill`, Kimi `Skill`, Deep Agents skills middleware, SDK sandbox `Skills` | react, react-deep, langgraph/middleware, graph, openai (Chat Completions) | consistent (skills-root-cause §2) |
| ask the user | Claude/Kimi `AskUserQuestion` | every other arm (`ask_user`) | consistent; C01 is the text conflict |
| when to ask vs act | the CLI tool's own text, where it has one | WHEN_TO_ASK elsewhere | C01, C05, C26, C29 |
| schedules, approvals, budgets, journal, sandbox, figures check | — (governance) | always the harness, at its one decision point | C39 (figures only on LangChain), C46 |
| file delivery | the framework's own shell + harness outputs rule | harness `sandbox_exec` where no shell | C10, C25, C27 |
| kept results | — | harness `query_result` | C36, C40, C41 |
| delegation | Deep Agents `task`, Claude `Agent` | ReAct sub-agent tools | C16 |
| date/hour | — (CLIs give the machine's date) | harness date line | C09, C30 |

**R2. Channels: which text goes where.** (SOURCED unless marked.)
1. *Standing operator channel* (system prompt, or the framework's documented replacement for it): the team's prompt
   and the harness's few rules that hold for the whole run (house rules, ask/act rule where the harness owns asking).
   Built once and not changed during a conversation (F10, F11). Where a framework's base prompt is written for another
   surface (coding) and has a documented replacement slot, use the slot: SDK `base_instructions` (F43), Claude SDK string
   `system_prompt` (F17, already used), Deep Agents profile `base_system_prompt` (F44); Kimi agent profile **HYPOTHESIS**
   (F46). Appending a correction after a conflicting base is not a fix (F3, F4).
2. *Tool description*: what this tool does, when to use it and when not, its parameters, its caveats (F19, F22), and
   nothing about other tools except a one-line disambiguation when two offered tools overlap (F22 puts disambiguation
   in the developer prompt; F20 says avoid overlap first). A rule that must win a conflict does not live only here
   (F7: tool and skill descriptions rank below system and user text in conflicts; F8: on Haiku a tool-side text can also
   override the system, so it must agree).
3. *Per-turn context* (values that change: date and hour, kept results, other chats, what the conversation waits on):
   facts, not orders (F12), in the newest turn, in a block of their own, never mixed with the user's words (F10, F11).
   On a Messages-API arm that accepts mid-conversation system messages, a turn-scoped system message is the documented
   place for a per-turn harness notice (F10, F2); whether the LangChain/OpenAI adapters can send one through their
   framework is **HYPOTHESIS** (not checked). On CLIs the harness's per-turn channel is the CLI's own (hook
   `additionalContext` on Claude, F12).
4. *Tool results*: what happened and what to do next when it went wrong, in actionable words (F20); they carry no
   authority by default (F1), so they report facts and consequences, not new standing rules.
5. *Code* (governance, answer checks, schedule confirmation): any rule that must hold every time (F10 "apply limits …
   in the code"; F26 "move the rule into a hook").

**R3. Derived, never hand-listed.** Every harness text that names a tool, an argument, a path or a mechanism is rendered
from the run's final offered tool list (after the framework added its own tools), using each tool's wire name and its
actual schema; a text whose referent is absent is not rendered, and an attempt to render one fails with a typed error in
tests (generic, not per adapter). Premise SOURCED (F9 "tool name errors", F8 drift; C13/C19/C20/C36 show the failure);
the mechanism is a **HYPOTHESIS** design, testable model-free (render every adapter's request, assert every named tool is
offered: the conflicts audit's `count.py` already does this per detector).

**R4. One statement per rule.** Each rule is written once, in the channel R2 assigns, and every other place that needs
it refers to nothing (no paraphrase). SOURCED (F8, F5, F6; C17/C18 show the cost). Sameness across adapters is defined
per job and per meaning, not per byte: the parity test asserts "this job's rule reaches the model once, in channel X or
its framework equivalent", not identical strings. **HYPOTHESIS** (the parity test design).

**R5. Resolve conflicts by scoping, not by precedence.** When a harness rule meets a framework rule (C01, C26, C29, C30,
C43), the harness states the fact that makes both true ("several items match: there is no obvious choice"; "approvals
are paused by the harness before the action runs"; "this hour is the user's; `date` shows the machine's"), never "this
overrides X". SOURCED (F5; F3, F4, F9 show precedence statements fail).

**R6. Short, front-loaded, plain.** Keep standing harness text to the minimum that changes behaviour (F14, F15, F16);
put the most important rule first in each block (F13, F14, F26 truncation); write "Use X when …", not "CRITICAL / MUST"
(F6, F29), and say why in a clause (pc-best-practices.md:64 "explaining to Claude why such behavior is important").
SOURCED. Whether Haiku needs "pushier" skill wording (F28) or softer (F29): **HYPOTHESIS** (E2).

**R7. Offer only what can run.** A tool every call of which is refused in this run is not offered; a fallback is not
offered beside a framework equivalent. SOURCED (F21, F22, F33; repo rule). On arms whose tools are fixed at build time
(hand-built graph), this needs per-call binding (F47 shows LangChain supports dynamic tool selection; for a hand-built
StateGraph it is the team's node code): **HYPOTHESIS** on feasibility.

**R8. Loading.** On Claude Code, let its tool search defer the team's data tools and keep only the few front-end tools
loaded, with MCP server instructions saying what the server's tools are for (F31, F32). SOURCED as the vendor's
recommended pattern; effect on skill pickup here **HYPOTHESIS** (E1).

### Candidate wording for the five highest-impact items (to test, not final)

1. **Skills** (harness-owned arms; replaces `skills.NOTE`). Facts first, then one plain rule, with the why.
   > ## Skills
   > Each skill below is this team's written procedure for one kind of task. Its steps and output rules differ from what
   > you would do without it, even for a quick question. When the user's request is about a listed skill's subject, in
   > any words, call load_skill(name) before your other tools and follow it.

   Framework-owned arms (Claude, Kimi, Deep Agents, SDK Skills): no harness skill text by default (R1). Test arm only, on
   Claude: MCP server instructions (F32's documented channel) stating what the trellis tools and skills are for:
   > Tools and skills for this team's retail data. Skills hold the team's procedures for stock cover, transfers, stock
   > watch, supplier grading and lead times; load the matching skill before answering such a question.

   Team/benchmark side (F25-F27): each description "What it does. Use when …", key use case first.
2. **Asking** (WHEN_TO_ASK, all arms; facts + one rule; agrees with the CLI tools' own "obvious option" boundary).
   > ## Asking the user
   > Most turns ask nothing: when a reasonable default exists, act on it and say the assumption in your reply. A name or
   > period that fits several things the user could mean (several products match "black slim jeans") has no obvious
   > choice: ask which one before acting on it. Ask also when only the user can say and a wrong guess costs money, time
   > or is hard to undo. Never ask what the request already settles. Approvals are paused for the person by the harness.

   Channel rule, moved to the question tool's own description (harness `ask_user` only):
   > Asks the user one question and waits for the answer; the app shows it as a form. Use it for every question to the
   > user in this run, instead of asking in your reply. For a date, store or period that an app control asks for, call
   > that control instead.
3. **Schedules vague-ask** (the `schedule_task` description fragment; the only place this rule lives).
   > When the request names something your tools can produce on a timetable, make that schedule now; fill in what the
   > user left out with the most likely value (09:00 when no time is said) and list it in inferred: the user is asked to
   > confirm it. Only when the request names nothing your tools can run on a timetable ("keep an eye on sales"), pass
   > choices: 2-3 concrete schedules your tools can run, the best first.

   Plus the code fix for C06 (confirmation asked for any `inferred` field).
4. **Outputs / file delivery.** On the harness's own shell (`sandbox_exec`), in its description:
   > Runs a shell command (sh -c; python3 too; stopped after 120 s) in this run's working folder. The user receives only
   > files written directly in outputs/ (for example outputs/report.xlsx); a file anywhere else stays here and is
   > deleted when the turn ends.

   On a framework-owned shell (Bash, execute, exec_command): the existing one-sentence `GIVEN` in the standing channel,
   plus the existing tool-result warnings. On openai-sandbox: `base_instructions` set to a short base that contains no
   "same computer … reference the file path" sentence (C25).
5. **Kept results** (one line, rendered only when query_result is offered; the per-result markers or this line, not
   both).
   > Large results from this chat are kept whole as tables (listed below). query_result ranks, sums or counts one
   > exactly, and redraws or narrows it without a new call. Their values were current when fetched: for a current
   > value, call the source tool again.

---

## 4. VALIDATION PLAN (paid A/B on real Haiku; to be run only when approved)

**Why many repeats.** The asking report measured framework arms at 56/108 = 52% on rec-*, with the same arm flipping
between rounds. For one arm with p = 0.52 and n = 20, SE = sqrt(0.52 × 0.48 / 20) = 0.112, so a 95% interval is
±0.22: one round of 20 cannot tell 52% from 74%. For a difference between two arms with n runs each, SE_diff ≈
sqrt(2 × 0.25 / n): n = 20 → 0.158 (minimum detectable difference at 80% power ≈ 2.8 × SE = 0.44); n = 60 → 0.091
(0.26); n = 100 → 0.071 (0.20). Required n per arm (two-sided α = 0.05, power 0.8; normal approximation):
50% → 75%: 58; 50% → 80%: 39; 60% → 90%: 32; 27% → 60%: 35; 7% → 50%: 17; 60% → 85%: 49. With a Holm/Bonferroni
correction over the eight experiments below (α = 0.05/8, z = 2.73) these become 94, 63, 52, 56, 27, 80. Repeats of the
same case are correlated, so the analysis is stratified by case (Cochran-Mantel-Haenszel, or a per-case paired sign
test), and n means runs, spread over the listed cases. Arms run interleaved at one sha, same model and effort, so
drift between rounds does not enter.

**Capture for every run.** `run.jsonl`, `run.requests.jsonl.gz` (framework arms) and, for Claude and Kimi, the
`xdg-data` tarball of every case, not only paused ones (the r10 Kimi asking cell kept none of its failing rows). From
these: the exact request (proves which arm's text was sent), the tool calls, pass/fail by the existing checks, cost.

**Cost basis.** Mean recorded `cost_usd` per case run in `verdicts/rep-final/questions.csv` (all rounds; some rows are
`turn-est`), per adapter. Examples: skills/reworded claude $0.0021, kimi $0.0023, react $0.0009, openai $0.0039, osb
$0.0084; rec-on-time react $0.0007, openai $0.0024, claude $0.0017; target-14 claude $0.0026, kimi $0.0018; cando-01
openai $0.0039, osb $0.0045; formula-04 openai $0.0031, osb $0.0042.

| # | change tested | cases | arms | runs per arm (math) | cost | primary metric and pass criterion (fixed now) | control (must not regress) |
|---|---|---|---|---|---|---|---|
| E1 | Claude: deferred data tools (R8) and MCP server instructions | skills/reworded, 20 cases | (a) current (alwaysLoad); (b) data tools deferred, front-end tools loaded; (c) b + server instructions text | 20 × 3 repeats = 60 (detects 60%→85%, n≈49) | 3 × 60 × $0.0021 = $0.38 | Skill called before first data tool, and case pass. (b) or (c) beats (a) by ≥ 15 points with CMH p < 0.05/8 | skills/bare and skills/pick on the same arms × 1 (40 runs, $0.08): pass rate within 5 points |
| E2 | Skills NOTE wording (harness-owned arms) and description "Use when" | reworded 20 cases | react, langgraph, openai × (a) NOTE now; (b) candidate 1; (c) Deep Agents' listing procedure text; plus (d) bench descriptions with "Use when" | 20 × 3 = 60 per arm per adapter | react 240 × $0.0009 + langgraph 240 × $0.0009 + openai 240 × $0.0039 = $1.37 | load_skill rate and pass; best arm ≥ 10 points over (a) pooled across adapters (n=180/arm detects ~15 points) | skills/scope "no skill applies" cases × 1: no rise in wrong loads > 5 points |
| E3 | Asking channel (A1): rule in `ask_user` description vs in the note | rec-on-time, rec-fastest, rec-emptiest (+ bf2-clarify-01 attended for E3b) | react, langgraph, deepagents, openai × (a) now; (b) candidate 2 with channel in ask_user's description | 3 × 20 = 60 (52%→75% needs 58) | 4 × 120 × ~$0.0012 = $0.58 | asked via the tool, with options and the data's best first (existing `asks()` check). (b) ≥ 20 points over (a), CMH p < 0.05 | asking/act cases (act-read, act-given) × 5 each per arm: no question asked in > 1 of 10 |
| E4 | C01: WHEN_TO_ASK scoped to agree with AskUserQuestion; facts phrasing in hook | target-14 (+ several-* cases) | claude, kimi × (a) now; (b) candidate 2 | 15 per arm (0-7% → 50% needs 17) | 2 × 30 × ~$0.0022 = $0.13 | a question before create_alert. (b) ≥ 6/15 and Fisher p < 0.05 vs (a) | asking/act and recommend cases × 5: no new questions on act-*; rec-* not lower |
| E5 | Schedules vague-ask (C05) + C06 code fix | typo-weekly, team-time, weekly-fri, too-often-plain | all 8 arms × (a) now; (b) candidate 3 | 4 × 5 = 20 per arm per adapter, 160 per arm pooled | 320 × ~$0.0017 = $0.54 | one schedule made (or one confirm question for too-often-plain). (b) ≥ 15 points pooled, CMH p < 0.05 | vague-sales, vague-stock (currently 100% choices) × 5 per arm per adapter: ≥ 90% still choices |
| E6 | File delivery: outputs rule on `sandbox_exec`; osb `base_instructions` | cando-01, cando-02, advexp-04, deliver-local-sandbox_exec, deliver-local-exec_command | openai, graph (sandbox_exec) × (a)/(b); openai-sandbox × (a) SDK base / (b) short base | 5 cases × 6 = 30 per arm per adapter | 3 × 60 × ~$0.0050 = $0.90 | file kept from outputs/ when asked. (b) ≥ (a) + 15 points pooled | complex cando cases that need no file × 3: no stray files; osb skills/reworded × 1 (20 runs, $0.17): no drop > 10 points (base prompt also hosts the Skills section) |
| E7 | Kept results: one kept-result line on openai/osb (C40); one freshness mechanism (C17) | formula-04, whatif-02, advdom-03, advscen-03, bf3-mixed-03, freshness-03, freshness-04 | openai, openai-sandbox × (a) now; (b) candidate 5 | 7 × 6 = 42 per arm per adapter | 2 × 84 × ~$0.0045 = $0.76 | answer correct and computed by a tool; (b) ≥ (a) + 15 points | freshness-01/02 × 3: still re-fetched |
| E7b | Figures check at the harness decision point (C39) | formula-04, whatif-02, bf2-cantdo-01, advdom-03 | openai, osb, claude × check off/on | 4 × 8 = 32 per arm per adapter | 3 × 64 × ~$0.0040 = $0.77 | correct figure; on ≥ off + 15 points | tables cases × 3: no extra re-ask on answers with sourced figures |
| E8 | Graph context: notes appended after history with date/schedule facts/outputs (C08-C11) | schedules facts/date rows of fw #102-109, cando-01, freshness-03/04 | graph × (a) now; (b) appended, full notes | 10 cases × 5 = 50 per arm | 100 × $0.0030 = $0.30 | no `date` call and right day; file in outputs/; re-fetch on fresh value. (b) ≥ (a) + 20 points | graph schedules/manage × 1 (≈ 30 runs, $0.07) |

Totals: about 2,400 arm runs (E1 180, E2 720, E3 480, E4 60, E5 320, E6 180, E7 168, E7b 192, E8 100) plus about 400
control runs; at the recorded per-run costs about **$5.7** for the arms plus about **$1** for the controls, so under
**$10** with margin. CLI runs (E1, E4, part of E7b) dominate wall time, not cost. Each experiment's primary
metric, threshold and control are fixed above before any run; a change is adopted only if it passes its own criterion
and its control, and a failed control vetoes it even if the primary metric improves.

---

## 5. What could not be sourced, and pages not reached

Not sourced (kept as HYPOTHESIS above, with the experiment that tests it):
- Whether any wording change moves Haiku 5.5 on these tasks: no fetched source measured Haiku 5.5 on skill triggering,
  asking or instruction conflicts. F8, F7 and F14 measured Haiku 4.5 / 3.5.
- Whether "pushy" (F28) or "softened" (F29) skill wording suits Haiku: the two Anthropic sources disagree in direction
  and were measured on other models (E2).
- Whether deferring Claude's data tools restores Skill use: vendor data are for Opus 4 / 4.5 (F31) (E1).
- Whether a Kimi Code session started over ACP can take an agent profile / system prompt (F46: the CLI option exists).
  This belongs to `cli-native-channels.md`, which was not available.
- Whether the LangChain and OpenAI adapters can send a turn-scoped mid-conversation system message through their
  frameworks (F10 documents the Messages API feature; the frameworks were not checked).
- Precedence of Claude Code's hook `additionalContext` (a `<system-reminder>` in the user turn) against a tool
  description, on Haiku: Harness-IF's ordering (F7) is pooled over nine older builds and did not test hook reminders.
- Graph note position (system message ahead of the conversation) as a factor on target-14: no source isolates it.

Pages the proxy refused (not substituted from memory):
- `model-spec.openai.com` (403): read the same Model Spec from `raw.githubusercontent.com/openai/model_spec/main/model_spec.md`.
- `openai.github.io/openai-agents-python/...` (403): read the same docs from `raw.githubusercontent.com/openai/openai-agents-python/main/docs/`.
- `platform.openai.com/docs/guides/function-calling` (403): not read; the cookbook guides (GPT-4.1, GPT-5, o3/o4-mini)
  were used instead. OpenAI's function-calling guide itself is therefore not cited.
- `api.github.com/repos/anthropics/courses/contents/...` and `.../anthropics/claude-cookbooks/...` (GitHub API not enabled
  for this session): two course notebooks were read by raw URL (`tool_use/05_tool_choice.ipynb`: "Often, Claude can be
  over-eager to call tools. Writing a detailed prompt helps Claude determine when to call a tool and when not to"); the
  cookbook tool-use notebooks were not listed or read.
- arXiv HTML for 2608.11727 was not available; the PDF was read instead.
- Not tried: Kimi Code's own documentation site (not in the allowed list).

Working files: `/home/user/a2a-scratch/research-design/src/` (every fetched page, abstracts in `abstracts.txt`, full texts
`ax-*.txt`), `/home/user/a2a-scratch/research-design/bin/` (`h2t.py`, `abs.py`).
