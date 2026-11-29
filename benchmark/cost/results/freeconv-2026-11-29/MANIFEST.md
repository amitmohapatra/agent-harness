# Manifest: freeconv-2026-11-29 raw outputs

The free-conversation set's priced stages (`benchmark/cost/freeconv.py`; plan
[docs/eval/free-conversation.md](../../../../docs/eval/free-conversation.md), findings
[docs/eval/free-conversation-findings.md](../../../../docs/eval/free-conversation-findings.md)).
The raw files are on the orphan branch **`data/research-archive`** of this repository, at the
paths below (one commit per batch of stages). To get them back:

```bash
git fetch origin data/research-archive
git restore --source=origin/data/research-archive -- benchmark/cost/results/freeconv-2026-11-29
```

| stage | ran from | what |
|---|---|---|
| 1, the chat pilot (3 turns a cell) | `fb8c278` (the two Claude cells again from `fb8c278`, ANTHROPIC_BASE_URL on their labels) | report, rows, per-cell files; its request logs were the first request only and were overwritten by stage 2 |
| 2, the whole chat | `39ec625` | report, rows, per-cell files, every model request per cell (`requests.tar.xz`) |
| a, the schedule turns alone | `ed62b50` | report, rows, per-cell files, every model request per cell (filed as `.chat.jsonl` by that commit) |

| path | bytes | sha256 |
|---|---|---|
| `benchmark/cost/results/freeconv-2026-11-29/stage-1-pilot/fc-pilot.json` | 33,531 | `e587d1f599b1b6907df9ab1fa86f559e8ebca188af2e12c7638ee6996bf49039` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-1-pilot/fc-pilot.md` | 5,927 | `775d0b1750d848f03cb2cef5739799db2279c8d6657609cbb779d48aadb05925` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-1-pilot/raw.tar.xz` | 14,324 | `66227d2a7980bacce11aa9b97c9ef32fa65d35f096348b1c6faafef91fbb5c18` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-2-chat/fc-chat.json` | 84,436 | `d41ee1318344f126d64eeb436e92db00cabff1c0eda713bd8ad2dc7a9511b086` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-2-chat/fc-chat.md` | 13,322 | `a3a0a6103cfaf29ebdd61bda7e3eb5a8eae314e99379e75c9b05f8429b74cc29` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-2-chat/raw.tar.xz` | 55,508 | `d5277cef6605b1f2a4ff67366365e6c851d41216682e7e88c0c79b6b1b863740` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-2-chat/requests.tar.xz` | 72,700 | `e891c7dc7d62d8b792a420ec126db3a43c4dcc8b0349bad05d470aeaa11457b3` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-a-schedules/fc-sched.json` | 29,149 | `daae7d7fb44a051fc86050cf851e8da2b3167819e43a670e68fecdf9290348fd` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-a-schedules/fc-sched.md` | 5,833 | `9d06366cefb4785730b8a7cf581c553bd3b400d2a28a4e56035d827d43fe91b4` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-a-schedules/raw.tar.xz` | 12,564 | `41954cbf55f716a3560cdd2016e0542f5066edc7cae2ae5cb86af8927f98d096` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-a-schedules/requests.tar.xz` | 13,724 | `4698a45080d9fd6729b63e16cb87f06f395d4c756f5097d0ae1ef1a506cfd70c` |
