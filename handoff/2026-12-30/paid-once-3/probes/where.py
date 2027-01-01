"""sync_nodes_worker with a trace of who waits for the run's one save as it hangs: counts saves asked at once, per attempt."""
import asyncio, sys, collections
from trellis.harness.runtime import Runtime
seen = collections.Counter(); real = Runtime.progress
async def progress(self, *, now):
    root = self.root()
    if self.parent is None and root._saving.locked(): seen[("waits beside another loop's save", "attempt", root.attempt)] += 1
    return await real(self, now=now)
Runtime.progress = progress
import atexit, os
ex = os._exit
def bye(c): print(dict(seen)); sys.stdout.flush(); ex(c)
os._exit = bye
src = open("/tmp/rev16/p/sync_nodes_worker.py").read(); exec(compile(src, "x", "exec"))
