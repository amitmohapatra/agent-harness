## gstack (REQUIRED — global install)

**Before doing ANY work, verify gstack is installed:**

```bash
_GS=""
for _D in "${GSTACK_ROOT:-}" "$HOME/.claude/skills/gstack" "$HOME/.codex/skills/gstack" "$HOME/.factory/skills/gstack" "$HOME/.kiro/skills/gstack" "$HOME/.config/opencode/skills/gstack" "$HOME/.slate/skills/gstack" "$HOME/.cursor/skills/gstack" "$HOME/.openclaw/skills/gstack" "$HOME/.hermes/skills/gstack" "$HOME/.gbrain/skills/gstack" "$HOME/.gstack/repos/gstack"; do
  [ -z "$_GS" ] && [ -n "$_D" ] && [ -d "$_D/bin" ] && _GS="$_D"
done
[ -n "$_GS" ] && echo "GSTACK_OK: $_GS" || echo "GSTACK_MISSING"
```

If GSTACK_MISSING: STOP. Do not proceed. Tell the user:

> gstack is required for all AI-assisted work in this repo.
> Install it:
> ```bash
> git clone --depth 1 https://github.com/garrytan/gstack.git ~/.claude/skills/gstack
> cd ~/.claude/skills/gstack && ./setup --team
> ```
> Then restart your AI coding tool.

Do not skip skills, ignore gstack errors, or work around missing gstack.

Using gstack skills: After install, skills like /qa, /ship, /review, /investigate,
and /browse are available. Use /browse for all web browsing (Aside first, the bundled gstack browser as fallback).
Use the resolved install path above for gstack file paths
(default: ~/.claude/skills/gstack).

## Skill routing

When the user's request matches an available skill, invoke it via the Skill tool. When in doubt, invoke the skill.

Key routing rules:
- Product ideas/brainstorming → invoke /office-hours
- Strategy/scope → invoke /plan-ceo-review
- Architecture → invoke /plan-eng-review
- Design system/plan review → invoke /design-consultation or /plan-design-review
- Full review pipeline → invoke /autoplan
- Bugs/errors → invoke /investigate
- QA/testing site behavior → invoke /qa or /qa-only
- Code review/diff check → invoke /review
- Visual polish → invoke /design-review
- Ship/deploy/PR → invoke /ship or /land-and-deploy
- Save progress → invoke /context-save
- Resume context → invoke /context-restore
- Author a backlog-ready spec/issue → invoke /spec

## Agent skills

Matt Pocock's engineering skills are enabled via the `mattpocock-skills` plugin (`.claude/settings.json`); invoke them namespaced, e.g. `/mattpocock-skills:tdd`, so they don't collide with gstack's `/review` and `/retro`.

### Issue tracker

Issues live in this repo's GitHub Issues, via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Development principles

These apply to every change in this repo, by a person or an agent.

1. **Think before coding.** State assumptions explicitly and ask rather than guess. When a request has more than one reading, present the readings instead of silently picking one. Push back when a simpler approach exists. When confused, stop and name what is unclear.
2. **Simplicity first.** Write the minimum code that solves the problem; nothing speculative. No features beyond what was asked, no abstraction for single-use code, no unrequested configurability, no handling of impossible errors. If a senior engineer would call it overcomplicated, simplify it.
3. **Surgical changes.** Touch only what the change needs. Do not improve adjacent code, comments or formatting, and match the existing style. Remove imports, variables and functions your change orphaned; mention other dead code instead of deleting it. Every changed line traces to the request.
4. **Goal-driven execution.** Turn each task into a verifiable goal: a test that reproduces the fault and fails, then passes. Loop until verified. Never report something inferred as done.

Harness design rules these serve:

- The harness owns governance (policy, approvals, hooks, budgets), runs, the journal and the sandbox boundary on every adapter. Every tool call is decided exactly once, at one shared decision point; adapters only translate.
- A framework's own feature is used as it is. A framework's duplicate of a harness-owned layer stays off.
- Harness helper tools are fallbacks, offered only where the framework has no equivalent of its own.
- Fixes are generic mechanisms, not per-case or per-adapter patches. Nothing is lost silently: fail with a typed error.
- Harness source changes are named to the owner, with the reason, before they reach `main`.
