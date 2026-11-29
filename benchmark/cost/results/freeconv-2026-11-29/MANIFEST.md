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
| b, the 24-step workflow | `ed62b50` | report, rows, per-cell files, every model request per cell |
| g, OpenAI Agents with the SDK's session (memory off) | `ed62b50` | report, rows, the cell's files and requests |
| e, the platform turns, memory off | `45d488b` | report, rows, per-cell files, every model request per cell (its six pf-elicit verdicts: the set's fault, fixed in 7fdb42e) |
| d, the background form, memory off (first run) | `7fdb42e` | broken by the set: a question answered with an approval, no turn scored; kept as it ran |
| d, the background form, memory off (second run) | `1bac007` | report, rows, per-cell files, every model request per cell; its bg-task and bg-status verdicts are the set's fault (fixed in 4f695cd) |
| d, the background form, memory off (third run) | `25c0126` | report, rows, per-cell files, every model request per cell (the claude and kimi logs are empty) |

In all three stage-d runs the rows labelled claude/memory-off and kimi/memory-off were the harness's ReAct on the same model, not the Claude or Kimi adapter: the set's fault, fixed in fdc382f. They say nothing about Claude or Kimi.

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
| `benchmark/cost/results/freeconv-2026-11-29/stage-b-longflow/fc-longflow.json` | 30,280 | `356463cd58c5fac351065624b36626f8badb3932371a45fa43cdf515449fef06` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-b-longflow/fc-longflow.md` | 5,756 | `db95ba71e8dc4df8dcab2723a73a077855e8dc4b095890060cb0c094fed158f8` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-b-longflow/raw.tar.xz` | 14,092 | `95afd16ad4ed4b17f062e2cde153c475249cb6564b2da8f8273ae6b2af9c420f` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-b-longflow/requests.tar.xz` | 26,084 | `10fc1f56542ab81ef9fbb5d71211a5d0241952fb31f800e7cfb4730149ab8560` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-g-session/fc-session.json` | 11,267 | `cc0eff535c24710dad5af11f09be6018cd338e5f7cc9817a106b55cb411af600` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-g-session/fc-session.md` | 4,182 | `99a85d270658158125ed4bb01b77673bb5cb36a1de1d2635763d1cdc50a1ce37` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-g-session/raw.tar.xz` | 15,504 | `33a9318bba768da9a979fdad5272dbc90b23e93be4df31c7b03de5b1e21cc1e9` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-g-session/requests.tar.xz` | 26,552 | `3034570aec97d51d34bda058241f46c5100c038ec64dd64a3997cb06bbc62339` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-e-platform-off/fc-platform-off.json` | 39,816 | `636fe5a1b3dc4c546ba634dafe7d546e898f8f471f74fc84a157c462c143d182` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-e-platform-off/fc-platform-off.md` | 7,291 | `fa3e9e1217469f3d4274744d8bbf7c93b6a771b0d270fffaca647f7b4f26906c` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-e-platform-off/raw.tar.xz` | 13,332 | `a97657580657113c41fd049cf6eeac5c95b5349891aef118bf2a5e1b9fe6d5a0` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-e-platform-off/requests.tar.xz` | 14,300 | `baced5cd5819aafd077bb4f5029bcf9e6241c3fab0511840aa1cbac80f864533` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off/fc-bg-off.json` | 6,537 | `1dd719498e4aa5869f8bcb8eb16e24dec9b32f7fe7fef7896351b0665187a5eb` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off/fc-bg-off.md` | 2,393 | `df00cc316be2efbf922bd4107576db9e239695528a5394ea15db7fa24e8bf9f0` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off/raw.tar.xz` | 3,320 | `6f543af55b47616cd2c7aaf3d518c6a58cfd01b405fe04f8cb0ad173d9dd7018` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off2/fc-bg-off2.json` | 12,006 | `76ad7f230665fdfb0b46484f757affa0b1ed36f15a30891cffc86865bdb284d8` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off2/fc-bg-off2.md` | 3,332 | `ec1fa2ca7cb1c7f2453fa3a582c62c6bf4b5ca8f44ea71c9d101c0574301db13` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off2/raw.tar.xz` | 9,028 | `74901926f6873e055288e1c7b19f214a0687c9d27f4d7f57a1a4983d8b5c48fc` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off2/requests.tar.xz` | 10,628 | `7dfcbf2066a880a14f6f295927a4cc1392ef9eb1f0e7355007987d1a5b5c7da4` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off3/fc-bg-off3.json` | 12,040 | `88c564ecb8d29911f9173f3073c62f68310e528b1e0cca9b5cbb9014a47f8813` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off3/fc-bg-off3.md` | 3,365 | `da3403a2b088a951340ee69307e167f05c0de077695da8b500b63b324512eb58` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off3/raw.tar.xz` | 10,004 | `dae0acf1c288c01392227743684f1dc7c68aa43a19fa6a812e619cce1e40b0de` |
| `benchmark/cost/results/freeconv-2026-11-29/stage-d-fc-bg-off3/requests.tar.xz` | 7,992 | `1b42e8b018ac360b44e57fd1b817e07dab381a42b0c0e437ba10654a62b11fda` |
