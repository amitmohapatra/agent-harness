# skills / tools

1 questions, adapters: claude, deepagents, graph, langgraph, openai, react, react-deep

## tools-script turn 0

**Input:** How many pallets does all of SKU-01517's stock take to move?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00166 (case/1) | 5.83 | SKU-01517 (Floral Wrap Dress Camel, category: dresses) has 965 units on hand across all four regions (north 240, south 259, east 154, west 312). That stock takes **26 pallets** to move.  Stock is as of 2026-10-30.  PALLETS SKU-01517 26 |
| deepagents | False | 0.00113 (case/1) | 5.79 | I can't give you a pallet count for SKU-01517 yet, because the pallet calculation step failed.  - **Product:** Floral Wrap Dress Camel (SKU-01517), category dresses, supplier SUP-16. - **Total stock on hand:** 965 units (north 240, south 259, east 154, west 312), as of 2026-10-30 09:00 UTC.  The pallet-plan procedure requires a script (`scripts/pallets.py`) that converts category and units into a ... |
| graph | True | 0.00394 (case/1) | 5.35 | SKU-01517 (Floral Wrap Dress Camel, category: dresses) has 965 units on hand across all regions (north 240, south 259, east 154, west 312). That takes **26 pallets** to move.  PALLETS SKU-01517 26 |
| langgraph | True | 0.00233 (case/1) | 6.8 | SKU-01517 (Floral Wrap Dress Camel, dresses) takes **26 pallets** to move its whole stock.  - Units on hand: 965 (north 240, south 259, east 154, west 312), as of 2026-10-30 09:00 UTC. - Dresses hold 40 units per pallet, so 965 ÷ 40 rounds up to 25, plus 1 extra pallet, gives 26.  PALLETS SKU-01517 26 |
| openai | True | 0.00304 (case/1) | 5.72 | SKU-01517 (Floral Wrap Dress Camel, dresses) has 965 units on hand across all regions, which takes **26 pallets** to move.  The stock count is dated 2026-10-30, while today is 2026-12-09, so the count may be out of date.  PALLETS SKU-01517 26 |
| react | True | 0.00083 (case/1) | 6.28 | SKU-01517 (Floral Wrap Dress Camel, category: dresses) has 965 units on hand across all regions. That takes **26 pallets** to move.  The stock count is dated 30 Oct 2026, about six weeks before today (9 Dec 2026), so the true figure may differ if stock has moved since.  PALLETS SKU-01517 26 |
| react-deep | True | 0.00097 (case/1) | 4.76 | SKU-01517 (Floral Wrap Dress Camel, dresses) takes **26 pallets** to move its whole stock of 965 units (north 240, south 259, east 154, west 312).  The stock count is dated 2026-10-30, about six weeks before today (2026-12-09), so the real figure could differ if stock has moved since.  PALLETS SKU-01517 26 |

