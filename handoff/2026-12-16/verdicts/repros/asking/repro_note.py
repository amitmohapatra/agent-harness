"""Model-free: the asking note as composed for a run offered ask_user (True) and for a run whose
question tool is the framework's own (False: Claude's/Kimi's AskUserQuestion)."""
from trellis.harness import agent as A
for offered in (True, False):
    n = A.asking_note(offered)
    print(offered, "WHEN_TO_ASK" if A.WHEN_TO_ASK in n else "-", "HOW_TO_ASK" if A.HOW_TO_ASK in n else "-")
