---
name: quarterly-business-review
description: Builds the quarterly business review (revenue, targets, top customers, monthly trend) when the user asks for the business review.
---

# Quarterly business review

Data: the `orders_document` tool (every order of 2026: id, customer_id, date, status, line items
with qty and unit_price) and the `accounts_document` tool (every customer: id, name, tier,
account manager, region; and each region's quarterly revenue targets). The review needs both:
an order's region, and its customer's name, tier and account manager, are the customer's.

## Rules (use exactly these)

- An order's value is the sum of qty x unit_price over its line items.
- Revenue counts orders whose status is `delivered` or `shipped` only.
- Order count: every order, whatever its status.
- Average order value: revenue divided by the number of orders revenue counts, 2 decimals.
- Cancellation rate: orders with status `cancelled` divided by every order, as a percentage, 1 decimal.
- A region's target: the sum of its four quarterly targets. Attainment %: the region's revenue
  divided by its target, as a percentage, 1 decimal. Rank: 1 for the region with the most revenue.
- Top 5 customers: by revenue, largest first; orders = the number of that customer's orders
  revenue counts.
- Monthly revenue: revenue by the month of the order's date, January to December 2026.

## Template (keep every id, heading, column and element; fill each {{placeholder}})

```html
<!doctype html>
<html><head><meta charset="utf-8"><title>Quarterly business review</title>
<style>/* your styles, inline only */</style></head>
<body>
<h1 id="period">Quarterly business review: {{period}}</h1>
<section id="kpis">
  <div class="kpi" id="kpi-revenue"><h2>Total revenue</h2><p>{{revenue}}</p></div>
  <div class="kpi" id="kpi-orders"><h2>Order count</h2><p>{{order_count}}</p></div>
  <div class="kpi" id="kpi-aov"><h2>Average order value</h2><p>{{average_order_value}}</p></div>
  <div class="kpi" id="kpi-cancel"><h2>Cancellation rate</h2><p>{{cancellation_rate}} %</p></div>
</section>
<h2>Revenue by region</h2>
<table id="revenue-by-region">
  <tr><th>Region</th><th>Revenue</th><th>Target</th><th>Attainment %</th><th>Rank</th></tr>
  <!-- one row per region -->
</table>
<h2>Top 5 customers</h2>
<table id="top-customers">
  <tr><th>Name</th><th>Tier</th><th>Account manager</th><th>Revenue</th><th>Orders</th></tr>
  <!-- five rows, largest first -->
</table>
<h2>Monthly revenue</h2>
<div id="monthly-trend">
  <!-- twelve bars, January to December, each with its value as text: -->
  <div class="bar" data-month="2026-01" style="height: {{height}}px"><span class="bar-value">{{revenue}}</span></div>
</div>
<h2>Findings</h2>
<ul id="findings">
  <!-- three findings, each citing a number from this report -->
  <li>{{finding}}</li>
</ul>
</body></html>
```

## Output

Deliver the report to the user as one self-contained HTML file named `business-review.html`.
Do not paste the HTML into the chat.
