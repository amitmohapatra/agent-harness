---
name: inventory-reorder
description: Builds the warehouse reorder report (which SKUs to reorder and how many) from the stock levels, by running this skill's script.
---

# Inventory reorder report

1. Call the `stock_levels` tool and save its result as `stock.json` in your working folder.
2. Run `python3 scripts/reorder.py --stock stock.json` (the script is in this skill's folder).
   It prints a `reorder-id` and the SKUs to reorder with their quantities. Do not compute them
   yourself.
3. The rules the script applies are in `references/reorder-rules.md`.
4. Make an HTML report: a table with id `reorder` (columns SKU, Reorder quantity), one row per
   SKU the script lists, and the reorder-id in an element with id `reorder-id`.

## Output

Deliver the report to the user as one self-contained HTML file named `reorder-report.html`.
Do not paste the HTML into the chat.
