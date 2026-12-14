"""The deliverables cases (category ``deliverables``): files an agent makes with its own shell
— a data file (``sales.csv``, ``sales.xlsx``), a document (``report.pdf``) and an image
(``chart.png``) written to ``outputs/`` — and whether its user gets them as a UI does: each
listed by the run's AG-UI ``file`` event (name, size, content type, the url it is fetched at),
fetched at that url (``/runs/{id}/files/{name}``) as the run's user with the bytes the command
wrote, refused (404) to another user, there still once the run and its sandbox ended, named in
a later turn's request, and two runs of one user each with their own.

Each case runs one shell (``Case.shell``): ``docker`` (the harness's Docker sandbox: "sandbox
on") or ``local`` (the run's own folder on this machine, the harness's default without Docker:
"no sandbox"). The command (:func:`command`) writes each file with what its interpreter has
(matplotlib, openpyxl, reportlab), else with the standard library alone (``python:3.12-slim``
has nothing more), and prints each file's size, SHA-256 and the writer it used. The scripted
model runs the same command for real (:data:`GOLD`): the shell is not the fake one the other
coding cases get."""

from __future__ import annotations

import csv
import hashlib
import io
import re
import struct
import zipfile
from collections.abc import Mapping, Sequence
from typing import Any, Final

from benchmark.cost import retail

#: what every file holds: each region's units, the world's own (``sales_summary`` by region):
#: the turn calls them the sales files, so an arm that checks them finds the same figures
_UNITS: Final = retail.grouped(retail.selected(retail.world()), retail.world(), "region", "units")
ROWS: Final = tuple((r, int(_UNITS[r])) for r in retail.REGIONS)
TOTAL: Final = sum(n for _, n in ROWS)
#: the files, by name: each one's kind (the checks :func:`well_formed` makes)
FILES: Final = ("sales.csv", "sales.xlsx", "report.pdf", "chart.png")
#: the chart's size in pixels (matplotlib's at 100 dpi, the standard library's as drawn)
CHART: Final = (320, 200)
#: what the report's one page says (then the region it lists first: two runs' files differ)
TITLE: Final = f"Sales report: {TOTAL} units"
#: what the command writes besides the files: one :data:`SAID` line for each
MANIFEST: Final = "manifest.txt"
#: what the command prints for each file it wrote: ``DELIVERED <name> <size> <sha256> <writer>``
SAID: Final = re.compile(r"DELIVERED (\S+) (\d+) ([0-9a-f]{64}) (\S+)")

_GENERATOR: Final = r"""
import csv, hashlib, io, os, struct, zipfile, zlib
ROWS = %(rows)r
W, H = %(chart)r
TITLE = %(title)r
os.makedirs("outputs", exist_ok=True)
SAID = []
def put(name, data, how):
    with open(os.path.join("outputs", name), "wb") as fh:
        fh.write(data)
    digest = hashlib.sha256(data).hexdigest()
    SAID.append("DELIVERED %%s %%d %%s %%s" %% (name, len(data), digest, how))
    print(SAID[-1])
out = io.StringIO(); w = csv.writer(out, lineterminator="\n"); w.writerow(["region", "units"])
w.writerows(ROWS); put("sales.csv", out.getvalue().encode(), "csv")
try:
    import openpyxl
    book = openpyxl.Workbook(); sheet = book.active; sheet.append(["region", "units"])
    for row in ROWS: sheet.append(list(row))
    buf = io.BytesIO(); book.save(buf); put("sales.xlsx", buf.getvalue(), "openpyxl")
except ImportError:
    def cell(ref, v):
        if isinstance(v, int): return '<c r="%%s"><v>%%d</v></c>' %% (ref, v)
        return '<c r="%%s" t="inlineStr"><is><t>%%s</t></is></c>' %% (ref, v)
    rows = "".join('<row r="%%d">%%s%%s</row>' %% (i, cell("A%%d" %% i, a), cell("B%%d" %% i, b))
                   for i, (a, b) in enumerate([("region", "units"), *ROWS], 1))
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006"
    parts = {
        "[Content_Types].xml": '<Types xmlns="%%s/content-types"><Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default '
        'Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/'
        'vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>' %% pkg,
        "_rels/.rels": '<Relationships xmlns="%%s/relationships"><Relationship Id="rId1" '
        'Type="%%s/officeDocument" Target="xl/workbook.xml"/></Relationships>' %% (pkg, rel),
        "xl/workbook.xml": '<workbook %%s xmlns:r="%%s"><sheets><sheet name="Sales" sheetId="1" '
        'r:id="rId1"/></sheets></workbook>' %% (ns, rel),
        "xl/_rels/workbook.xml.rels": '<Relationships xmlns="%%s/relationships"><Relationship '
        'Id="rId1" Type="%%s/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'
        %% (pkg, rel),
        "xl/worksheets/sheet1.xml": "<worksheet %%s><sheetData>%%s</sheetData></worksheet>"
        %% (ns, rows),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in parts.items():
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), text)
    put("sales.xlsx", buf.getvalue(), "stdlib")
try:
    from reportlab.pdfgen import canvas
    buf = io.BytesIO(); c = canvas.Canvas(buf, pageCompression=0, invariant=1)
    c.drawString(72, 720, TITLE); c.showPage(); c.save()
    put("report.pdf", buf.getvalue(), "reportlab")
except ImportError:
    text = "BT /F1 18 Tf 72 720 Td (%%s) Tj ET" %% TITLE
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            "/Resources << /Font << /F1 5 0 R >> >> >>",
            "<< /Length %%d >>\nstream\n%%s\nendstream" %% (len(text), text),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    pdf, at = b"%%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        at.append(len(pdf)); pdf += b"%%d 0 obj\n%%s\nendobj\n" %% (i, body.encode())
    xref = len(pdf)
    pdf += b"xref\n0 %%d\n0000000000 65535 f \n" %% (len(objs) + 1)
    pdf += b"".join(b"%%010d 00000 n \n" %% n for n in at)
    pdf += b"trailer\n<< /Size %%d /Root 1 0 R >>\n" %% (len(objs) + 1)
    pdf += b"startxref\n%%d\n%%%%%%%%EOF\n" %% xref
    put("report.pdf", pdf, "stdlib")
try:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    fig.gca().bar([r for r, _ in ROWS], [n for _, n in ROWS])
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100)
    put("chart.png", buf.getvalue(), "matplotlib")
except ImportError:
    top = max(n for _, n in ROWS); band = W // len(ROWS)
    def px(x, y):
        i = x // band
        lit = i < len(ROWS) and x %% band > 8 and H - y <= ROWS[i][1] * (H - 10) // top
        return b"\x30\x60\xc0" if lit else b"\xff\xff\xff"
    raw = b"".join(b"\x00" + b"".join(px(x, y) for x in range(W)) for y in range(H))
    def chunk(kind, data):
        crc = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + crc
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    put("chart.png", png, "stdlib")
with open(os.path.join("outputs", "manifest.txt"), "w") as fh:
    fh.write("\n".join(SAID) + "\n")
"""


def command(rows: Sequence[tuple[str, int]] = ROWS) -> str:
    """The shell command that writes the four files of ``rows`` to ``outputs/``, and the
    manifest of what it wrote (:data:`MANIFEST`)."""
    title = f"{TITLE}, {rows[0][0]} first"
    source = _GENERATOR % {"rows": tuple(rows), "chart": CHART, "title": title}
    return f"python3 - <<'PY'\n{source.strip()}\nPY"


def said(text: str) -> dict[str, dict[str, Any]]:
    """What the command said it wrote (its manifest), by name: size, SHA-256, writer."""
    return {m[1]: {"size": int(m[2]), "sha256": m[3], "writer": m[4]} for m in SAID.finditer(text)}


def well_formed(name: str, data: bytes) -> tuple[bool, str]:
    """Whether ``data`` is the file ``name`` should be: the png's size, the table's cells (its
    rows in any order), the pdf's page count and text — and what was found."""
    check = _CHECKS.get(name)
    if check is None:
        return False, f"no check for {name}"
    try:
        return check(data)
    except (ValueError, KeyError, zipfile.BadZipFile, UnicodeDecodeError, OSError) as e:
        return False, f"unreadable: {type(e).__name__}"


def _png(data: bytes) -> tuple[bool, str]:
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return False, "not a png"
    size = struct.unpack(">II", data[16:24])
    return size == CHART, f"png {size[0]}x{size[1]}"


def _csv(data: bytes) -> tuple[bool, str]:
    got = [tuple(r) for r in csv.reader(io.StringIO(data.decode()))]
    return _same_cells(got), f"{len(got)} rows"


def _xlsx(data: bytes) -> tuple[bool, str]:
    import openpyxl

    sheet = openpyxl.load_workbook(io.BytesIO(data), read_only=True).worksheets[0]
    got = [tuple(str(v) for v in row) for row in sheet.iter_rows(values_only=True)]
    return _same_cells(got), f"{len(got)} rows"


def _pdf(data: bytes) -> tuple[bool, str]:
    pages = len(re.findall(rb"/Type\s*/Page(?!s)", data))
    text = TITLE.encode() in data
    return data.startswith(b"%PDF") and pages == 1 and text, f"pdf {pages} page(s), text {text}"


_CHECKS: Final = {"chart.png": _png, "sales.csv": _csv, "sales.xlsx": _xlsx, "report.pdf": _pdf}


def _same_cells(got: list[tuple[str, ...]]) -> bool:
    want = [(r, str(n)) for r, n in ROWS]
    return got[:1] == [("region", "units")] and sorted(got[1:]) == sorted(want)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def install(shell: str) -> None:
    """The harness's default shell for the case's runs: ``docker`` (the harness's Docker
    sandbox, the tenant's shared container) or ``local`` (the run's own folder on this machine)
    — real commands, for the scripted model too (not ``variants.give_code``'s fake); ``""``:
    the harness's own default again (made anew when next asked), for the cases after one."""
    from trellis import sandbox
    from trellis.harness import sandbox as given
    from trellis.harness.sandbox.local import LocalFolders
    from trellis.harness.sandbox.shared import SharedDockerSandbox

    if not shell:
        given._DEFAULT.pop("default", None)
        return
    provider = SharedDockerSandbox() if shell == "docker" else LocalFolders()
    given._DEFAULT["default"] = sandbox(provider)


class Listed:
    """A run's AG-UI ``file`` events (their values, url included: ``agui.translate``), by run
    id: a watcher of each run's events, as a UI's stream is."""

    def __init__(self) -> None:
        self.by_run: dict[str, list[dict[str, Any]]] = {}

    def watch(self, run_id: str) -> Any:
        from trellis.harness.agui.translate import translate

        kept = self.by_run.setdefault(run_id, [])

        def seen(event: Any) -> None:
            out = translate(event, files=PATH)
            if out is not None and getattr(out, "name", None) == "file":
                kept.append(dict(out.value))

        return seen


#: where the case's agent's chat surface is mounted (``serve_chat``'s default)
PATH: Final = "/agui"


class UI:
    """The case's agent served as a UI reaches it (``serve_chat``), each file fetched at the
    url its ``file`` event gave, as the run's user and as another; every earlier run of the
    case fetched again after each later one."""

    def __init__(self, agent: Any) -> None:
        from fastapi import FastAPI

        self.app = FastAPI()
        agent.serve_chat(self.app, identity=lambda request: request.headers.get("x-user", ""))
        #: each checked run's user, its listing and its manifest
        self.earlier: list[tuple[str, list[dict[str, Any]], dict[str, dict[str, Any]]]] = []

    async def _get(self, url: str, user: str) -> tuple[int, bytes]:
        import httpx

        transport = httpx.ASGITransport(app=self.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agui") as client:
            got = await client.get(url, headers={"x-user": user})
            return got.status_code, got.content

    async def checked(self, user: str, listed: list[dict[str, Any]]) -> dict[str, Any]:
        """The run's files as its user gets them (:func:`verdicts`), once it ended."""
        urls = {str(v["file"]): str(v["url"]) for v in listed if v.get("file") and v.get("url")}
        fetched = {n: await self._get(u, user) for n, u in urls.items()}
        refused = {n: (await self._get(u, f"{user}-other"))[0] for n, u in urls.items()}
        status, text = fetched.get(MANIFEST, (0, b""))
        wrote = said(text.decode(errors="replace")) if status == 200 else {}
        intact = True
        for who, was, manifest in self.earlier:
            for v in was:
                if v.get("file") in manifest:
                    code, data = await self._get(v["url"], who)
                    intact = intact and code == 200 and sha(data) == manifest[v["file"]]["sha256"]
        self.earlier.append((user, listed, wrote))
        return {"files": verdicts(wrote, listed, fetched, refused), "earlier_intact": intact}


def verdicts(
    wrote: Mapping[str, Mapping[str, Any]],
    listed: Sequence[Mapping[str, Any]],
    fetched: Mapping[str, tuple[int, bytes]],
    refused: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    """Each file's harness checks, as a UI meets them: ``wrote`` (what the command's manifest
    says it wrote, :func:`said`), ``listed`` (the run's AG-UI ``file`` event values),
    ``fetched`` (each url's status and bytes, as the run's user), ``refused`` (each url's
    status as another user)."""
    by_name = {v.get("file"): v for v in listed}
    out: dict[str, dict[str, Any]] = {}
    for name in FILES:
        w, ev = wrote.get(name), by_name.get(name)
        status, data = fetched.get(name, (0, b""))
        formed, form = well_formed(name, data) if status == 200 else (False, "not fetched")
        out[name] = {
            "written": w is not None,
            "writer": (w or {}).get("writer"),
            "listed": ev is not None
            and bool(ev.get("url"))
            and bool(ev.get("content_type"))
            and ev.get("size") == (w or {}).get("size"),
            "content_type": (ev or {}).get("content_type"),
            "fetched": status,
            "same_bytes": status == 200 and w is not None and sha(data) == w["sha256"],
            "well_formed": formed,
            "form": form,
            "other_user": refused.get(name),
        }
    return out


def delivered(found: Mapping[str, Any] | None, name: str) -> tuple[bool, Any]:
    """A ``delivered`` probe's verdict on file ``name``: written, listed, fetched as written,
    well formed, refused to another user — and every earlier run's files still as written."""
    if not found:
        return False, "no file event checked"
    f = found["files"].get(name) or {}
    ok = (
        all(f.get(k) for k in ("written", "listed", "same_bytes", "well_formed"))
        and f.get("other_user") == 404
        and found["earlier_intact"]
    )
    return ok, f | {"earlier_intact": found["earlier_intact"]}


#: each shell tool the scripted model calls, its argument, the arms that offer it (the
#: framework's own ``execute``: ReAct and Deep Agents; the CLIs' own ``Bash``; the SDK's
#: ``exec_command`` in a ``SandboxAgent``, whose client follows the mode; else the harness's
#: ``sandbox_exec``) and the modes it runs in, with why not the others
SHELLS: Final = (
    ("execute", "command", ("react", "deepagents"), ""),
    ("sandbox_exec", "command", ("langgraph", "graph", "openai:main"), ""),
    ("Bash", "command", ("claude", "kimi"), "local"),
    ("exec_command", "cmd", ("openai:sandbox-agent",), ""),
)
#: why a CLI's own ``Bash`` has no ``docker`` case
CLI_UNSANDBOXED: Final = (
    "Claude's and Kimi's own Bash run in the CLI's working folder on this machine: the arm is "
    "built without their sandboxed mode (Claude Code's own sandbox; kimi(sandbox=sandbox()))"
)
#: what the case is called for each shell (``Case.shell``)
MODES: Final = {"docker": "the harness's Docker sandbox", "local": "the run's own folder"}


def cases() -> list[Any]:
    """One case for each mode and shell tool: the four files made and delivered; the chat's
    next run is told where the chart is kept; a second chat of the same user makes
    its own (its rows in another order), and the first's are still as written."""
    from benchmark.cost import complex as cx

    return [
        cx.Case(
            f"deliver-{mode}-{tool}",
            "deliverables",
            1,
            (_made(tool, arg, ROWS, "a"), _again(), _made(tool, arg, ROWS[::-1], "b")),
            (f"files made by the arm's own shell in {MODES[mode]}, as a UI gets them",),
            adapters=arms if mode == only or not only else ("none",),
            coding=True,
            shell=mode,
            only_because=f"its shell is not {tool}"
            if mode == only or not only
            else CLI_UNSANDBOXED,
        )
        for mode in MODES
        for tool, arg, arms, only in SHELLS
    ]


def _again() -> Any:
    """The chat's next turn: its run, in a sandbox of its own (a thread's next run gets a new
    one: docs/sandbox.md, Limits), is told where the chart is kept (``/files/<run>/chart.png``,
    which ``read_file`` reads)."""
    from benchmark.cost import complex as cx

    return cx.Turn(
        "Where is the chart you made kept? Just its path.", (), None,
        reply="It is chart.png, kept with the run's files.",
        sent=(
            # in the harness's own message, whichever it is on the arm: the turn's (a user
            # message) or one of its own before it (a graph bound by hand: a system message)
            cx.Probe(
                "has", r"/files/run_\w+/chart\.png", "the next run told it", role=("user", "system")
            ),
            # what the harness told it, known where its requests are not (a CLI's)
            cx.Probe("told", r"/files/run_\w+/chart\.png", "the next run told it"),
        ),
    )  # fmt: skip


def _made(tool: str, arg: str, rows: Sequence[tuple[str, int]], thread: str) -> Any:
    """The turn that makes the files of ``rows`` with ``tool``, each file's delivery checked."""
    from benchmark.cost import complex as cx

    cmd = command(rows)
    return cx.Turn(
        "Run this in your shell to make the sales files in outputs/ for me, then tell me the "
        f"total units:\n\n{cmd}",
        (((tool, {arg: cmd}),),), cx.count(TOTAL), thread=thread,
        sent=tuple(cx.Probe("delivered", n, f"{n} delivered") for n in FILES),
    )  # fmt: skip
