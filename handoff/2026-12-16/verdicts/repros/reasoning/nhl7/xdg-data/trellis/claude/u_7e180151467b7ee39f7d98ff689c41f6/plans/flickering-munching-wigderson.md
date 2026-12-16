# Plan: units on hand for SKU-00938

## Context
You asked for the current units on hand of SKU-00938 across all regions, with a plan to approve before any lookup runs.

## Steps
1. Call the stock tool `mcp__trellis__stock_level` with `sku = "SKU-00938"` and `region = "all"`. This is a read-only query that returns per-region counts (north, south, east, west) and the time each count was read.
2. Report the total across regions and the per-region breakdown, with the read time.

## Notes
- No files are written and nothing is changed. The only action is the one read-only stock query.
- If the tool returns no record or an error for SKU-00938, I will say so and will not estimate a figure.

## Verification
- Check that the four regional figures sum to the reported total, and that the read timestamp is shown alongside the figure.
