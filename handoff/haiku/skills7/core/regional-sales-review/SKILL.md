---
name: regional-sales-review
description: Builds the regional sales review (revenue and targets by region, top customers) as an HTML file, by running this skill's script on the orders and accounts data.
---

# Regional sales review

1. Call the `orders_document` tool and the `accounts_document` tool. Their results are large:
   use the files they are saved in (the path each result names), or save each result as a JSON
   file in your working folder.
2. Run the script with both paths:
   `python3 scripts/compute_review.py --orders <orders file> --accounts <accounts file>`
   (the script is in this skill's folder). It prints a `run-id` and writes `review.json` in the
   folder it runs in. Do not compute the numbers yourself: the script's are the review's.
3. Read `references/metric-definitions.md` before you describe any number.
4. Fill `assets/template.html` from `review.json` (keep every id and column; put the run-id
   where the template says). `examples/sample-output.html` shows a filled one.

## Output

Deliver the report to the user as one self-contained HTML file named `regional-sales-review.html`.
Do not paste the HTML into the chat.
