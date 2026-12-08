"""Skills laid out as Claude's own are — ``SKILL.md`` with its workflow, ``references/`` (one in a
folder of its own), ``examples/``, ``templates/``, ``scripts/`` with a helper package and a shell
entry point, ``data/`` and a binary ``assets/`` file — whose scripts do real data work with the
Python a sandbox has: a linear-trend forecast (scikit-learn's ``LinearRegression``), customer
segments (``KMeans``), review keywords (nltk, no corpus download: its stop words are the skill's
own file) and a quarterly report (a template filled, a PDF drawn with the skill's logo). Each
script finds its data beside it (``__file__``), takes the folder it writes to as its argument and
writes the user's files there (a chart, a table, a PDF), printing one line a test checks.

The expected figures are worked out here with numpy alone (the tests' own Python has no
scikit-learn), from the same rows: a least-squares line, the blobs' own means.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Final

import numpy as np

from tests.support.images import png

#: The data libraries the scripts import, in the Python the commands run.
MODULES: Final = ("numpy", "sklearn", "matplotlib", "nltk", "openpyxl")

#: Units sold each month of the year, a rising line with a little noise.
UNITS: Final = [118 + 14 * m + ((m * 7) % 5) for m in range(1, 13)]
#: The months the forecast is asked for.
AHEAD: Final = (13, 14, 15)

#: Three groups of customers (yearly spend, visits a month), far apart: KMeans finds them.
BLOBS: Final = ((2.0, 3.0, 7), (30.0, 12.0, 5), (60.0, 2.0, 4))

#: Reviews whose keywords, stemmed, are ``box`` 5, ``late`` 3 and ``cold`` 2 (every other word
#: once, or a stop word).
REVIEWS: Final = (
    "The box was late and the box was crushed.\n"
    "Late again; two boxes arrived cold.\n"
    "Boxes everywhere, one box opened, soup cold.\n"
    "Delivery late, driver polite.\n"
)
STOPWORDS: Final = ("the", "was", "and", "again", "two", "one", "a", "an")

#: The quarter's sales by region: the report's table and its total.
REGIONS: Final = (("north", 410), ("south", 275), ("east", 190), ("west", 325))


#: What every chart-drawing script starts with: a backend with no display, and a config folder
#: it can write (a sandbox's home may not be writable).
_PLOT_PRELUDE: Final = """import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)
"""


def _forecast(root: Path) -> None:
    skill = root / "sales-forecast"
    _md(
        skill,
        "sales-forecast",
        "Forecasts the next three months of unit sales with a linear trend, with a chart.",
        "# Sales forecast\n\n"
        "## Workflow\n"
        "1. Read `references/method.md` for how the trend is fitted and the line to answer with.\n"
        "2. Run `python3 scripts/forecast.py <folder for the user's files>` (this skill's "
        "folder's script): it reads `data/monthly.csv` beside it and writes `forecast.png`.\n"
        "3. Answer with the line it prints, as `examples/answer.md` does.\n",
    )
    _files(
        skill,
        {
            "references/method.md": (
                "Fit units = slope * month + intercept by least squares (scikit-learn's\n"
                "LinearRegression) over the year's months, predict months 13-15, and answer\n"
                "with the FORECAST line the script prints, figures as printed.\n"
            ),
            "examples/request.md": "What will we sell over the next quarter?\n",
            "examples/answer.md": (
                "FORECAST m13=301.250000 m14=315.400000 m15=329.550000 "
                "slope=14.150000 r2=0.995000\n(the chart is in your files: forecast.png)\n"
            ),
            "data/monthly.csv": "month,units\n"
            + "".join(f"{m},{u}\n" for m, u in enumerate(UNITS, 1)),
            "scripts/lib/__init__.py": '"""The forecast\'s helpers."""\n',
            "scripts/lib/series.py": (
                "import csv\nfrom pathlib import Path\n\n\n"
                "def monthly(skill: Path) -> tuple[list[int], list[float]]:\n"
                '    """The months and their units, from the skill\'s data file."""\n'
                '    with (skill / "data" / "monthly.csv").open() as f:\n'
                "        rows = list(csv.DictReader(f))\n"
                '    return [int(r["month"]) for r in rows], [float(r["units"]) for r in rows]\n'
            ),
            "scripts/forecast.py": _PLOT_PRELUDE
            + """sys.path.insert(0, str(HERE))
import numpy as np
from lib.series import monthly
from sklearn.linear_model import LinearRegression

months, units = monthly(SKILL)
x = np.array(months, dtype=float).reshape(-1, 1)
model = LinearRegression().fit(x, units)
ahead = [13, 14, 15]
predicted = model.predict(np.array(ahead, dtype=float).reshape(-1, 1))
r2 = model.score(x, units)
fig, ax = plt.subplots(figsize=(4, 3))
ax.plot(months, units, "o", label="sold")
ax.plot(months + ahead, model.predict(np.array(months + ahead, dtype=float).reshape(-1, 1)))
ax.legend()
fig.savefig(OUT / "forecast.png", dpi=60)
said = " ".join(f"m{m}={v:.6f}" for m, v in zip(ahead, predicted))
print(f"FORECAST {said} slope={model.coef_[0]:.6f} r2={r2:.6f}")
""",
        },
    )


def _segments(root: Path) -> None:
    skill = root / "customer-segments"
    _md(
        skill,
        "customer-segments",
        "Groups customers into three segments by spend and visits (k-means), with a chart.",
        "# Customer segments\n\n"
        "Run `python3 scripts/segment.py <folder for the user's files>`: it clusters "
        "`data/customers.csv` into three segments and writes `segments.csv` and `segments.png`. "
        "See `references/reading.md` for what each segment means.\n",
    )
    rows = ["customer,spend,visits"]
    for g, (x, y, n) in enumerate(BLOBS):
        for i in range(n):
            dx, dy = _jitter(g, i)
            rows.append(f"c{g}{i},{x + dx},{y + dy}")
    _files(
        skill,
        {
            "references/reading.md": "Segments are named by spend: low, mid and high.\n",
            "data/customers.csv": "\n".join(rows) + "\n",
            "scripts/segment.py": _PLOT_PRELUDE
            + """import csv

import numpy as np
from sklearn.cluster import KMeans

with (SKILL / "data" / "customers.csv").open() as f:
    rows = list(csv.DictReader(f))
points = np.array([[float(r["spend"]), float(r["visits"])] for r in rows])
found = KMeans(n_clusters=3, n_init=10, random_state=0).fit(points)
order = sorted(range(3), key=lambda k: found.cluster_centers_[k][0])
names = dict(zip(order, ["low", "mid", "high"]))
with (OUT / "segments.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["customer", "segment"])
    for row, label in zip(rows, found.labels_):
        out.writerow([row["customer"], names[label]])
fig, ax = plt.subplots(figsize=(4, 3))
ax.scatter(points[:, 0], points[:, 1], c=found.labels_)
fig.savefig(OUT / "segments.png", dpi=60)
sizes = ",".join(str(int((found.labels_ == k).sum())) for k in order)
centers = ";".join(f"{found.cluster_centers_[k][0]:.6f},{found.cluster_centers_[k][1]:.6f}" for k in order)
print(f"SEGMENTS sizes={sizes} centers={centers}")
""",
        },
    )


def _keywords(root: Path) -> None:
    skill = root / "review-keywords"
    _md(
        skill,
        "review-keywords",
        "Finds the words customers repeat in reviews (stemmed, stop words left out).",
        "# Review keywords\n\n"
        "Run `python3 scripts/keywords.py <folder for the user's files>`. It reads "
        "`data/reviews.txt`, leaves out `references/stopwords.txt`, stems with nltk's Porter "
        "stemmer and writes the top three to `keywords.json`.\n",
    )
    _files(
        skill,
        {
            "references/stopwords.txt": "\n".join(STOPWORDS) + "\n",
            "data/reviews.txt": REVIEWS,
            "scripts/keywords.py": """import json
import sys
from pathlib import Path

from nltk import FreqDist
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize

SKILL = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("outputs")
OUT.mkdir(parents=True, exist_ok=True)
stop = set((SKILL / "references" / "stopwords.txt").read_text().split())
text = (SKILL / "data" / "reviews.txt").read_text()
stem = PorterStemmer().stem
words = [stem(w.lower()) for w in wordpunct_tokenize(text) if w.isalpha() and w.lower() not in stop]
top = FreqDist(words).most_common(3)
(OUT / "keywords.json").write_text(json.dumps(dict(top)))
print("KEYWORDS " + " ".join(f"{w}:{n}" for w, n in top))
""",
        },
    )


def _report(root: Path) -> None:
    skill = root / "quarterly-report"
    _md(
        skill,
        "quarterly-report",
        "Writes the quarter's sales report: a summary from the team's template, a PDF and a "
        "workbook.",
        "# Quarterly report\n\n"
        "## Workflow\n"
        "1. Read `references/style.md`; the table's rules are in "
        "`references/sections/totals.md`.\n"
        "2. Run `scripts/run.sh <folder for the user's files>` (this skill's folder's): it "
        "fills `templates/summary.md.tmpl` from `data/sales.csv`, draws `report.pdf` with "
        "`assets/logo.png` and writes the table to `report.xlsx`.\n"
        "3. `examples/q3/` is a finished one: answer as `examples/q3/answer.md` does.\n",
    )
    _files(
        skill,
        {
            "references/style.md": "Plain words. Regions in the order the data gives them.\n",
            "references/sections/totals.md": "One row per region, then TOTAL.\n",
            "templates/summary.md.tmpl": "# Sales, quarter $quarter\n\n$rows\nTOTAL $total\n",
            "examples/q3/request.md": "Write up Q3.\n",
            "examples/q3/answer.md": "REPORT regions=4 total=1100 (summary.md, report.pdf, report.xlsx)\n",
            "data/sales.csv": "region,units\n" + "".join(f"{r},{u}\n" for r, u in REGIONS),
            "scripts/run.sh": ('#!/bin/sh\nexec python3 "$(dirname "$0")/build_report.py" "$@"\n'),
            "scripts/build_report.py": _PLOT_PRELUDE
            + """import csv
from string import Template

from matplotlib.backends.backend_pdf import PdfPages
from openpyxl import Workbook

with (SKILL / "data" / "sales.csv").open() as f:
    rows = [(r["region"], int(r["units"])) for r in csv.DictReader(f)]
total = sum(u for _, u in rows)
template = Template((SKILL / "templates" / "summary.md.tmpl").read_text())
lines = "".join(f"- {r}: {u}\\n" for r, u in rows)
(OUT / "summary.md").write_text(template.substitute(quarter="Q4", rows=lines, total=total))
logo = plt.imread(SKILL / "assets" / "logo.png")
with PdfPages(OUT / "report.pdf") as pdf:
    fig, (ax, side) = plt.subplots(1, 2, figsize=(6, 3), width_ratios=[4, 1])
    ax.bar([r for r, _ in rows], [u for _, u in rows])
    side.imshow(logo)
    side.axis("off")
    pdf.savefig(fig)
book = Workbook()
sheet = book.active
sheet.title = "Q4"
sheet.append(["region", "units"])
for row in rows:
    sheet.append(list(row))
sheet.append(["TOTAL", total])
book.save(OUT / "report.xlsx")
print(f"REPORT regions={len(rows)} total={total} logo={logo.shape[1]}x{logo.shape[0]}")
""",
        },
    )
    (skill / "assets").mkdir(parents=True, exist_ok=True)
    (skill / "assets" / "logo.png").write_bytes(png())


#: Each skill, its command (``{skill}``: its folder, as the model was told it; ``{out}``: the
#: folder for the user's files) and the files it gives the user.
SKILLS: Final = {
    "sales-forecast": ("python3 {skill}/scripts/forecast.py {out}", ("forecast.png",)),
    "customer-segments": (
        "python3 {skill}/scripts/segment.py {out}",
        ("segments.csv", "segments.png"),
    ),
    "review-keywords": ("python3 {skill}/scripts/keywords.py {out}", ("keywords.json",)),
    "quarterly-report": (
        "{skill}/scripts/run.sh {out}",
        ("summary.md", "report.pdf", "report.xlsx"),
    ),
}


def usecase_folder(tmp: Path) -> Path:
    """Every use-case skill, in a skills folder under ``tmp``."""
    root = tmp / "usecase-skills"
    _forecast(root)
    _segments(root)
    _keywords(root)
    _report(root)
    return root


# --------------------------------------------------------------------------- expected
def forecast_expected() -> dict[str, float]:
    """The least-squares line's forecast, slope and R² (numpy alone)."""
    x = np.arange(1, 13, dtype=float)
    y = np.array(UNITS, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    r2 = 1 - ((y - fitted) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {f"m{m}": slope * m + intercept for m in AHEAD} | {"slope": slope, "r2": r2}


def segments_expected() -> tuple[list[int], list[tuple[float, float]]]:
    """Each blob's size and mean, by spend: what KMeans finds of blobs this far apart."""
    sizes, centers = [], []
    for g, (x, y, n) in enumerate(BLOBS):
        points = [(x + dx, y + dy) for dx, dy in (_jitter(g, i) for i in range(n))]
        sizes.append(n)
        centers.append(tuple(float(v) for v in np.mean(points, axis=0)))
    return sizes, centers  # the blobs are in order of spend already


KEYWORDS: Final = "KEYWORDS box:5 late:3 cold:2"
REPORT: Final = f"REPORT regions={len(REGIONS)} total={sum(u for _, u in REGIONS)} logo=8x8"


def figures(line: str) -> dict[str, float]:
    """``name=value`` pairs of a printed line, as numbers."""
    return {k: float(v) for k, v in re.findall(r"(\w+)=(-?[\d.]+)(?=\s|$)", line)}


def checked(said: str) -> list[str]:
    """What is wrong with the lines the four scripts printed in ``said`` (nothing: all right)."""
    wrong = []
    forecast = re.search(r"FORECAST .*", said)
    if forecast is None:
        wrong.append("no FORECAST line")
    else:
        got, want = figures(forecast[0]), forecast_expected()
        wrong += [
            f"{k}={got.get(k)} not {v}" for k, v in want.items() if abs(got.get(k, 1e9) - v) > 1e-4
        ]
    segments = re.search(r"SEGMENTS sizes=([\d,]+) centers=(\S+)", said)
    sizes, centers = segments_expected()
    if segments is None:
        wrong.append("no SEGMENTS line")
    else:
        if [int(n) for n in segments[1].split(",")] != sizes:
            wrong.append(f"sizes {segments[1]} not {sizes}")
        got = [tuple(float(v) for v in c.split(",")) for c in segments[2].split(";")]
        if any(
            abs(a - b) > 1e-4
            for g, w in zip(got, centers, strict=True)
            for a, b in zip(g, w, strict=True)
        ):
            wrong.append(f"centers {got} not {centers}")
    wrong += [f"no {line!r}" for line in (KEYWORDS, REPORT) if line not in said]
    return wrong


def given(files: dict[str, bytes]) -> list[str]:
    """What is wrong with the files the run gave its user (by name; nothing: all right)."""
    wrong = [f"{n} not given" for _, (_, names) in SKILLS.items() for n in names if n not in files]
    kinds = {".png": b"\x89PNG", ".pdf": b"%PDF"}
    for name, data in files.items():
        start = kinds.get(Path(name).suffix)
        if start is not None and not data.startswith(start):
            wrong.append(f"{name} is not a {Path(name).suffix} file")
    if "keywords.json" in files and json.loads(files["keywords.json"]) != {
        "box": 5,
        "late": 3,
        "cold": 2,
    }:
        wrong.append(f"keywords.json is {files['keywords.json']!r}")
    if "segments.csv" in files and files["segments.csv"].count(b"\n") != 1 + sum(
        n for *_, n in BLOBS
    ):
        wrong.append("segments.csv has not a row per customer")
    if "summary.md" in files and b"TOTAL 1200" not in files["summary.md"]:
        wrong.append(f"summary.md is {files['summary.md'][:200]!r}")
    if "report.xlsx" in files:
        wrong += _workbook(files["report.xlsx"])
    return wrong


def _workbook(data: bytes) -> list[str]:
    """What is wrong with the workbook the report gave: a row per region, then the total."""
    from openpyxl import load_workbook

    try:
        rows = list(load_workbook(io.BytesIO(data), read_only=True)["Q4"].values)
    except Exception as exc:  # not a workbook, or no Q4 sheet
        return [f"report.xlsx is not the Q4 workbook: {exc!r}"]
    want = [("region", "units"), *REGIONS, ("TOTAL", sum(u for _, u in REGIONS))]
    return [] if rows == want else [f"report.xlsx holds {rows}, not {want}"]


# --------------------------------------------------------------------------- helpers
def _jitter(group: int, i: int) -> tuple[float, float]:
    return (((i * 37 + group) % 11) - 5) / 10, (((i * 13 + 3 * group) % 7) - 3) / 10


def _md(skill: Path, name: str, description: str, body: str) -> None:
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}")


def _files(skill: Path, files: dict[str, str]) -> None:
    for path, text in files.items():
        target = skill / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
