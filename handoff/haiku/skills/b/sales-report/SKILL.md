---
name: sales-report
description: Builds the sales report (revenue by region and quarter) when the user asks for the sales report.
---

# Sales report

Build the sales report from this data. It is complete: no tool is needed to get it.

| region | quarter | revenue (USD) |
|---|---|---|
| North | Q1 | 120400 |
| North | Q2 | 134900 |
| South | Q1 | 98200 |
| South | Q2 | 101750 |
| East | Q1 | 143300 |
| East | Q2 | 151020 |
| West | Q1 | 87650 |
| West | Q2 | 92310 |
| Central | Q1 | 110000 |
| Central | Q2 | 117480 |

The report has a table of every row, each region's total for the two quarters, and the grand
total.

## Output

Deliver the report to the user as one self-contained HTML file written to `outputs/sales-report.html`, directly in `outputs/`.
Do not paste the HTML into the chat.
