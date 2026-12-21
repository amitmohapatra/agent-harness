# The churn rule

A customer has churned when all three hold:

1. their tier is `gold` or `platinum` (other tiers are not tracked for churn);
2. they have at least 2 counted orders in 2026 (counted: status `delivered` or `shipped`);
3. none of their counted orders is dated on or after 2026-10-01.
