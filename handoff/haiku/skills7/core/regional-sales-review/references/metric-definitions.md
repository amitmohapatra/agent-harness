# Metric definitions (regional sales review)

- Revenue counts orders whose status is `delivered` or `shipped`; `pending`, `cancelled` and
  `returned` orders are not revenue. An order's value is the sum of qty x unit_price.
- Order count is every order, whatever its status.
- Average order value is revenue divided by the number of orders revenue counts, 2 decimals.
- Cancellation rate is cancelled orders over every order, a percentage to 1 decimal.
- A region's target is the sum of its four quarterly targets; attainment is revenue over target,
  a percentage to 1 decimal; rank 1 is the region with the most revenue.
- Say "attainment" for a region, never "growth": the review compares with targets, not with a
  past period.
