"""sync_nodes_worker, telling the admission limit at each run's end. env FIXED=1: the limit does not follow the machine."""
import os, sys, collections
from trellis.harness import admission
if os.environ.get("FIXED"): admission.ADMISSION = admission.Admission()
src = open("/tmp/rev16/p/sync_nodes_worker.py").read()
src = src.replace("async def main():", "LIM = collections.Counter()\nfrom trellis.harness import admission\nasync def main():").replace("        k=s+(", "        LIM[(s, 'limit', admission.ADMISSION.limit)] += 1\n        k=s+(").replace("    print(dict(c));", "    print(dict(c)); print('   limits', dict(LIM));")
exec(compile(src, "snw", "exec"))
