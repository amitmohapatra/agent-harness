---
name: customer-churn-brief
description: Briefs on customer churn - how many customers churned and who - from the orders and the accounts.
---

# Customer churn brief

1. Call `accounts_document` (tiers) and `orders_document` (orders with dates and statuses).
2. Apply the churn rule in `references/churn-rule.md` exactly: it is this company's rule, and it
   differs from the usual "stopped ordering" one.
3. Reply in the chat: the number of churned customers first, then their names (at most 10).
