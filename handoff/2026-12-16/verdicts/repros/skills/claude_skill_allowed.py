"""Model-free: what the Claude adapter does to options carrying skills.claude(src), and what
the SDK then puts on the CLI's --allowedTools (no CLI started)."""
from claude_agent_sdk import ClaudeAgentOptions
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from trellis import skills
from trellis.harness.adapters.claude import ClaudeAdapter, CLAUDE_ASKS

src = skills.directory("/tmp/claude-0/-home-user/dce2e0ac-5a20-555f-aac7-8b600b986a51/scratchpad/repro/skills")
opts = ClaudeAgentOptions(system_prompt="x", setting_sources=[], plugins=[skills.claude(src)])
given = ClaudeAdapter().give_skills(opts, src)
print("skills after give_skills:", given.skills, "| setting_sources:", given.setting_sources)
t = SubprocessCLITransport(prompt="", options=given)
allowed, sources = t._apply_skills_defaults()
print("effective allowed_tools:", allowed, "sources:", sources)
print("CLAUDE_ASKS:", sorted(CLAUDE_ASKS))
