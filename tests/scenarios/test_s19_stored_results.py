"""A large tool result stored by reference on the real agent-runs (its filesystem blob store):
its text zstd in parts, each uploaded through ``POST /v1/runs/{id}/artifacts`` and present in
the blob store; the run's journal holds only the reference; another harness reads it back byte
for byte. The service's own artifact bound, and its dedupe, as it answers."""

from __future__ import annotations

import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.scenarios.conftest import harness
from tests.support.arm import arm
from tests.support.models import ScriptedChat
from trellis import ReAct, tool
from trellis.contracts import RunStart, RunStatus
from trellis.harness import journal as journal_module
from trellis.harness.journal import Journal, ResultPartError, content_key
from trellis.harness.tools import results
from trellis.runs import PayloadTooLargeError
from trellis.runs.payloads import aencode

pytestmark = pytest.mark.scenario

#: the stack's blob store (``scripts/scenarios/stack.sh``: ``RUNS__BLOB__ROOT``)
BLOBS = Path(os.environ.get("SC", "/var/tmp/scen")) / "runswork" / "blob"
#: the stack's agent-runs on GCS instead (``RUNS__BLOB__BUCKET``): the emulator's URL and bucket
GCS = os.environ.get("SCEN_GCS") or None
GCS_BUCKET = os.environ.get("SCEN_GCS_BUCKET", "trellis-runs")
#: agent-runs' bound on one artifact (``MAX_ARTIFACT_BYTES``), as the service answers it
LIMIT = 50 * 1024 * 1024


def text_of(chars: int, seed: int) -> str:
    """CSV that compresses about by half: its parts are many when they are small."""
    rng = random.Random(seed)
    rows = [f"S{n:07d},{rng.getrandbits(64):016x}" for n in range(chars // 26)]
    return "sku,code\n" + "\n".join(rows)


async def two_turns(text: str, uid: str) -> tuple[list[Any], Any]:
    """A turn whose tool returns ``text``, then one that queries it, each on a harness of its
    own over the same run store; how they ended and the model."""
    path = f"{results.PREFIX}/{content_key('result', text)}"

    @tool(side_effects="read")
    def codes() -> str:
        """Every SKU's code."""
        return text

    sql = "SELECT count(*) AS n FROM result"
    model = ScriptedChat(
        [("codes", {}), "kept", ("query_result", {"file_path": path, "sql": sql}), "counted"]
    )
    ended = []
    for asked in ("list", "count"):
        async with harness() as h:
            target = ReAct(system_prompt="s", model=model)
            agent = arm(h.wrap(target, id=f"stored-{uid}"), [codes])
            ended.append(await agent.run(asked, user=f"u-{uid}", thread=f"t-{uid}"))
            assert ended[-1].status is RunStatus.SUCCESS, ended[-1].error
    return ended, model


@pytest.mark.parametrize("part_bytes", [journal_module.PART_BYTES, 64 * 1024], ids=["one", "many"])
async def test_a_large_result_is_stored_in_parts_and_read_back_whole(
    monkeypatch: pytest.MonkeyPatch, uid: str, part_bytes: int
) -> None:
    monkeypatch.setattr(journal_module, "PART_BYTES", part_bytes)
    text = text_of(1_000_000, seed=part_bytes)
    ended, model = await two_turns(text, uid)
    assert f"n\\n{text.count(chr(10))}" in str(
        model.seen[-1] if hasattr(model, "seen") else model.requests[-1]
    )
    path = f"{results.PREFIX}/{content_key('result', text)}"
    async with harness() as other:  # holding nothing of either turn
        record = await other.runs.get(ended[0].run_id)
        assert record is not None
        kept = await Journal.read(record.checkpoint, other.runs.artifacts, tenant=record.tenant_id)
        ref = kept.result_refs[path]
        assert ref.parts and (len(ref.parts) == 1) == (part_bytes > len(text))
        for part in ref.parts:
            assert present(part.artifact_id), part.artifact_id
            assert (part.size_bytes or 0) <= part_bytes
        dumped = kept.dump()
        assert text not in json.dumps(dumped)
        print(f"\njournal payload {len(await aencode({'$r': dumped}))} bytes; text {len(text)}")
        back = await results.stored(other, record.tenant_id, ended[0].run_id, ref.ref or "")
        assert back == text


async def test_the_service_takes_an_artifact_of_at_most_50_mib_and_the_same_bytes_once(
    uid: str,
) -> None:
    async with harness() as h:
        tenant = await h._tenant()
        start = RunStart(
            run_id=f"run_lim{uid}", tenant_id=tenant, agent_id="a", user_id="u", input="x"
        )
        run = await h.runs.start(start, queue=False)
        whole = os.urandom(LIMIT)
        first = await h.runs.artifacts.upload(run.run_id, whole, tenant=run.tenant_id)
        again = await h.runs.artifacts.upload(run.run_id, whole, tenant=run.tenant_id)
        assert again.artifact_id == first.artifact_id, "the same bytes are stored once"
        with pytest.raises(PayloadTooLargeError):
            await h.runs.artifacts.upload(run.run_id, whole + b"x", tenant=run.tenant_id)
        await h.runs.cancel(run.run_id, reason="done", tenant=run.tenant_id)


async def test_retention_takes_the_parts_and_a_reader_is_told_which_is_missing(
    monkeypatch: pytest.MonkeyPatch, uid: str
) -> None:
    """agent-runs' ticker deletes a run's artifacts ``ARTIFACT_RETENTION`` after it ended
    (``expires_at``, set as the run ends): brought forward here in its database, the ticker's
    next tick (``TICK_SECONDS``) removes each part's blob, and a reader gets the typed error
    naming the part."""
    monkeypatch.setattr(journal_module, "PART_BYTES", 64 * 1024)
    text = text_of(400_000, seed=7)
    ended, _ = await two_turns(text, uid)
    path = f"{results.PREFIX}/{content_key('result', text)}"
    async with harness() as other:
        record = await other.runs.get(ended[0].run_id)
        assert record is not None
        kept = await Journal.read(record.checkpoint, other.runs.artifacts, tenant=record.tenant_id)
        ref = kept.result_refs[path]
        ids = ",".join(f"'{p.artifact_id}'" for p in ref.parts)
        expires = await psql(
            f"SELECT count(expires_at) FROM run_artifacts WHERE artifact_id IN ({ids})"
        )
        assert expires == str(len(ref.parts)), "each part goes with its run"
        await psql(
            f"UPDATE run_artifacts SET expires_at = now() - interval '1 second' WHERE artifact_id IN ({ids})"
        )
        for _ in range(60):
            if not any(present(p.artifact_id) for p in ref.parts):
                break
            await asyncio.sleep(0.5)
        assert not any(present(p.artifact_id) for p in ref.parts)
        with pytest.raises(ResultPartError, match="is missing its part 1"):
            await results.stored(other, record.tenant_id, ended[0].run_id, ref.ref or "")


async def psql(sql: str) -> str:
    """One statement on the stack's agent-runs database (``stack.sh``: ``scen_runs``)."""
    port = os.environ.get("SCEN_PG_PORT", "5432")
    made = await asyncio.create_subprocess_exec(
        "psql",
        "-h",
        "127.0.0.1",
        "-p",
        port,
        "-U",
        "postgres",
        "-d",
        os.environ.get("SCEN_DB_RUNS", "scen_runs"),
        "-qAt",
        "-c",
        sql,
        stdout=asyncio.subprocess.PIPE,
    )
    out, _ = await made.communicate()
    assert made.returncode == 0
    return out.decode().strip()


def present(artifact_id: str) -> bool:
    """Whether the run store's blob store holds an artifact's bytes: a file of the filesystem
    store, or an object of the GCS bucket (listed by the emulator's JSON API)."""
    key = f"artifacts/{artifact_id}"
    if GCS is None:
        return (BLOBS / key).exists()
    listed = httpx.get(f"{GCS}/storage/v1/b/{GCS_BUCKET}/o", params={"prefix": key})
    return any(item["name"] == key for item in listed.json().get("items", []))
