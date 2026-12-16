"""Model-free: Kimi's working folder in a sandbox given as the remote double (shares this disk)."""
import asyncio, os, posixpath, shlex, tempfile
from pathlib import Path
from tests.support.remote_sandbox import RemoteSandboxes
from trellis.harness.adapters.acp import LINKED_WORK
from trellis.harness.sandbox.base import SandboxRef, SandboxSpec

async def main():
    tmp = Path(tempfile.mkdtemp(prefix="judge-remote-"))
    service = RemoteSandboxes(tmp / "service")
    box = await service.create(SandboxRef(provider="remote", id="r1", labels={}), SandboxSpec())
    work = str(tmp / "trellis-acp" / "x" / "work")
    if os.environ.get("PREMADE","1")=="1": Path(work).mkdir(parents=True)  # RunHome._made()
    made = await box.exec(LINKED_WORK.format(work=shlex.quote(work), parent=shlex.quote(posixpath.dirname(work))))
    print("LINKED_WORK exit", made.exit_code, "| work is a link:", os.path.islink(work))
    await box.exec(f"cd {shlex.quote(work)} && mkdir -p outputs && echo x > outputs/top20.xlsx")
    pwd = (await box.exec("pwd")).stdout.strip()
    print("sandbox start dir:", pwd)
    print("sandbox outputs/ holds:", sorted(os.listdir(os.path.join(pwd, "outputs"))) if os.path.isdir(os.path.join(pwd, "outputs")) else "nothing")
    print("this machine's work/outputs holds:", sorted(os.listdir(os.path.join(work, "outputs"))))

asyncio.run(main())
