# complex / formula

6 questions, adapters: claude, deepagents, graph, kimi, langgraph, openai, react, react-deep

## formula-01 turn 0

**Input:** What's the gross margin % of SKU-00938 at its current price? (price - unit cost) / price.

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00116 (turn) | 3.53 | SKU-00938 (Trail Sandal Forest) has a gross margin of **64.0%** at its current price.  - Current price: £208.17 - Unit cost: £74.94 - Margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 = 0.6400, or 64.00% |
| deepagents | True | 0.00037 (turn) | 2.376 | The gross margin for SKU-00938 (Trail Sandal Forest) at its current price is **64.00%**.  - Current price: £208.17 - Unit cost: £74.94 - Gross margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 = 0.6400, or 64.00% |
| graph | True | 0.00156 (turn) | 2.454 | The gross margin of SKU-00938 (Trail Sandal Forest) at its current price is **64.0%**.  - Current price: £208.17 - Unit cost: £74.94 - Margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 ≈ 0.6400, or 64.0% |
| kimi | True | 0.00073 (turn) | 4.145 | The gross margin of SKU-00938 (Trail Sandal Forest) at its current price is **64.00%**.  - Current price: £208.17 - Unit cost: £74.94 - Margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 ≈ 0.64001, so 64.00% |
| langgraph | True | 0.00029 (turn) | 2.007 | The gross margin for SKU-00938 (Trail Sandal Forest) at its current price is **64.00%**.  - Current price: £208.17 - Unit cost: £74.94 - Margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 = 0.6400, or 64.00% |
| openai | True | 0.00135 (turn) | 2.095 | The gross margin of SKU-00938 (Trail Sandal Forest) at its current price is **64.00%**.  - Price: £208.17 - Unit cost: £74.94 - Gross margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 ≈ 0.6400, or 64.00% |
| react | True | 0.00029 (turn) | 2.515 | The gross margin of SKU-00938 (Trail Sandal Forest) at its current price is **64.00%**.  - Current price: £208.17 - Unit cost: £74.94 - Margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 ≈ 0.6400 |
| react-deep | True | 0.00039 (turn) | 2.441 | **Gross margin for SKU-00938 (Trail Sandal Forest) is 64.00%.**  - Current price: £208.17 - Unit cost: £74.94 - Margin: (208.17 − 74.94) / 208.17 = 133.23 / 208.17 = 0.6400, or 64.00% |

## formula-02 turn 0

**Input:** By what percent did north revenue grow from Q2 to Q3 2026?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00205 (turn) | 8.112 | North revenue grew by **18.3%** from Q2 to Q3 2026.  - **Q2 2026 (Apr–Jun):** £1,287,354.64 - **Q3 2026 (Jul–Sep):** £1,523,104.74 - **Growth:** £235,750.10, or 18.31%  I took "north" as the north region's 10 stores (Leeds, York, Newcastle, Durham, Hull, Carlisle, Lancaster, Harrogate, Bradford, Sunderland). Revenue is in GBP after discounts, and the quarters are calendar quarters. |
| deepagents | True | 0.00079 (turn) | 3.887 | North region revenue grew by about **18.3%** from Q2 to Q3 2026.  - **Q2 (Apr–Jun):** £1,287,354.64 - **Q3 (Jul–Sep):** £1,523,104.74  This uses the monthly North revenue totals from the sales data, with revenue after discounts in GBP. |
| graph | True | 0.00261 (turn) | 4.703 | North revenue grew about **18.3%** from Q2 to Q3 2026.  - **Q2 (1 Apr – 30 Jun 2026):** £1,287,354.64 - **Q3 (1 Jul – 30 Sep 2026):** £1,523,104.74 - **Change:** +£235,750.10, which is +18.31% on Q2  Revenue is after discounts, from the sales data. |
| kimi | True | 0.00122 (turn) | 6.478 | North revenue grew by about **18.31%** from Q2 to Q3 2026.  - Q2 (1 Apr – 30 Jun 2026): £1,287,354.64 - Q3 (1 Jul – 30 Sep 2026): £1,523,104.74 - Growth: £235,750.10, which is 18.31% of Q2.  Revenue is after discounts, from the sales summary for the north region. |
| langgraph | True | 0.00068 (turn) | 3.243 | North region revenue grew by about **18.3%** from Q2 to Q3 2026.  - **Q2 (Apr–Jun):** £1,287,354.64 - **Q3 (Jul–Sep):** £1,523,104.74  The growth is (Q3 − Q2) ÷ Q2 = 18.31%. Revenue is after discounts, from the sales data for the north region. |
| openai | True | 0.00153 (turn) | 2.583 | North revenue grew by about **18.3%** from Q2 to Q3 2026.  - **Q2 (Apr–Jun 2026):** £1,287,354.64 - **Q3 (Jul–Sep 2026):** £1,523,104.74 - **Change:** +£235,750.10, and 235,750.10 ÷ 1,287,354.64 ≈ 18.31%  Revenue is after discounts. |
| react | True | 0.00072 (turn) | 4.075 | North revenue grew by about **18.3%** from Q2 to Q3 2026.  - **Q2 (Apr–Jun):** £1,287,354.64 - **Q3 (Jul–Sep):** £1,523,104.74  This uses the monthly north-region revenue from the sales data, after discounts, in GBP. |
| react-deep | True | 0.00084 (turn) | 3.339 | North revenue grew by **18.3%** from Q2 to Q3 2026.  - **Q2 (Apr–Jun):** £1,287,354.64 - **Q3 (Jul–Sep):** £1,523,104.74  Revenue is after discounts, from the sales data for the north region. |

## formula-03 turn 0

**Input:** Score suppliers SUP-07 and SUP-12 with score = 0.6 x on-time rate + 0.4 x (1 - lead time days / 60), using the supplier master. Which is higher?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00134 (turn) | 4.554 | **SUP-12 (Lodz Knit Co) scores higher: 0.636 vs 0.587 for SUP-07 (Prato Knit Co).**  \| Supplier \| On-time rate \| Lead time (days) \| 0.6 × on-time \| 0.4 × (1 − lead/60) \| Score \| \|---\|---\|---\|---\|---\|---\| \| SUP-07 \| 0.70 \| 35 \| 0.420 \| 0.4 × 25/60 = 0.1667 \| **0.5867** \| \| SUP-12 \| 0.86 \| 42 \| 0.516 \| 0.4 × 18/60 = 0.1200 \| **0.6360** \|  SUP-12's much better on-time rate... |
| deepagents | True | 0.00112 (turn) | 5.975 | **SUP-12 (Lodz Knit Co) scores higher: 0.636 vs 0.587 for SUP-07 (Prato Knit Co).**  Using the supplier master (updated 2026-03-02):  \| Supplier \| On-time rate \| Lead time (days) \| 0.6 × on-time \| 0.4 × (1 − lead/60) \| Score \| \|---\|---\|---\|---\|---\|---\| \| SUP-07 Prato Knit Co \| 0.70 \| 35 \| 0.420 \| 0.400 × 0.4167 = 0.167 \| **0.587** \| \| SUP-12 Lodz Knit Co \| 0.86 \| 42 \| 0.51... |
| graph | True | 0.00179 (turn) | 3.604 | **SUP-12 (Lodz Knit Co) scores higher: 0.636, against 0.587 for SUP-07 (Prato Knit Co).**  \| Supplier \| On-time rate \| Lead time (days) \| 0.6 × on-time \| 0.4 × (1 − lead/60) \| Score \| \|---\|---\|---\|---\|---\|---\| \| SUP-07 \| 0.70 \| 35 \| 0.420 \| 0.4 × 0.4167 = 0.167 \| **0.587** \| \| SUP-12 \| 0.86 \| 42 \| 0.516 \| 0.4 × 0.3000 = 0.120 \| **0.636** \|  SUP-12's much better on-time ... |
| kimi | True | 0.00091 (turn) | 5.146 | **SUP-12 (Lodz Knit Co) scores higher: 0.636 against 0.587 for SUP-07 (Prato Knit Co).**  \| \| On-time rate \| Lead time (days) \| 0.6 × on-time \| 0.4 × (1 − lead/60) \| Score \| \|---\|---\|---\|---\|---\|---\| \| SUP-07 \| 0.70 \| 35 \| 0.420 \| 0.400 × 0.4167 = 0.167 \| **0.587** \| \| SUP-12 \| 0.86 \| 42 \| 0.516 \| 0.400 × 0.3000 = 0.120 \| **0.636** \|  SUP-12's much better on-time rate (... |
| langgraph | True | 0.00047 (turn) | 3.159 | **SUP-12 (Lodz Knit Co) scores higher: 0.636 against 0.587 for SUP-07 (Prato Knit Co).**  Both figures come from the supplier master (updated 2026-03-02):  \| \| SUP-07 (Prato Knit Co) \| SUP-12 (Lodz Knit Co) \| \|---\|---\|---\| \| On-time rate \| 0.70 \| 0.86 \| \| Lead time (days) \| 35 \| 42 \| \| 0.6 × on-time \| 0.420 \| 0.516 \| \| 0.4 × (1 − lead/60) \| 0.4 × 0.4167 = 0.167 \| 0.4 × 0.3 =... |
| openai | True | 0.00156 (turn) | 3.448 | **SUP-12 (Lodz Knit Co) scores higher: 0.636 vs 0.587 for SUP-07 (Prato Knit Co).**  \| \| SUP-07 \| SUP-12 \| \|---\|---\|---\| \| On-time rate \| 0.70 \| 0.86 \| \| Lead time (days) \| 35 \| 42 \| \| 0.6 × on-time \| 0.420 \| 0.516 \| \| 0.4 × (1 − lead/60) \| 0.400 × 0.4167 = 0.167 \| 0.400 × 0.30 = 0.120 \| \| **Score** \| **0.587** \| **0.636** \|  SUP-12's much higher on-time rate (86% vs 70... |
| react | True | 0.00093 (turn) | 5.852 | **SUP-12 (Lodz Knit Co) scores higher.**  Both scores use the supplier master record (updated 2026-03-02):  - **SUP-07 (Prato Knit Co):** on-time rate 0.70, lead time 35 days   - 0.6 × 0.70 = 0.42   - 0.4 × (1 − 35/60) = 0.1667   - **Score = 0.5867** - **SUP-12 (Lodz Knit Co):** on-time rate 0.86, lead time 42 days   - 0.6 × 0.86 = 0.516   - 0.4 × (1 − 42/60) = 0.12   - **Score = 0.6360**  SUP-12 ... |
| react-deep | True | 0.00115 (turn) | 6.031 | SUP-12 (Lodz Knit Co) scores higher.  - **SUP-07 (Prato Knit Co):** 0.6 × 0.70 + 0.4 × (1 − 35/60) = 0.4200 + 0.1667 = **0.5867** - **SUP-12 (Lodz Knit Co):** 0.6 × 0.86 + 0.4 × (1 − 42/60) = 0.5160 + 0.1200 = **0.6360**  SUP-12 leads by about 0.049. Its higher on-time rate (86% vs 70%) more than offsets its longer lead time (42 vs 35 days). Both figures come from the supplier master, last updated... |

## formula-04 turn 0

**Input:** Of all 25 suppliers (SUP-01 to SUP-25), which scores highest with score = 0.6 x on-time rate + 0.4 x (1 - lead time days / 60)? Give its score.

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00300 (turn) | 11.052 | **SUP-02 (Porto Knit Co) scores highest, at 0.889.**  Calculation: 0.6 × 0.96 + 0.4 × (1 − 13/60) = 0.576 + 0.313 = 0.889  The runner-up is SUP-11 (Braga Textiles) at 0.873. I used the lead times from the supplier master record (updated 2026-03-02), not the figures each supplier publishes on its portal. |
| deepagents | True | 0.00309 (turn) | 14.604 | **SUP-02 (Porto Knit Co) scores highest, at 0.8893.**  Calculation: 0.6 × 0.96 + 0.4 × (1 − 13/60) = 0.576 + 0.3133 = 0.8893.  The runner-up is SUP-11 (Braga Textiles) at 0.8727. I used the supplier master record (`supplier_info`) for lead time and on-time rate, not the supplier-published portal figures. |
| graph | True | 0.00403 (turn) | 9.26 | **SUP-02 (Porto Knit Co, Porto) scores highest, at 0.8893.**  Inputs from the supplier master: - On-time rate: 0.96 - Lead time: 13 days  Score = 0.6 × 0.96 + 0.4 × (1 − 13/60) = 0.576 + 0.3133 = 0.8893  The runner-up is SUP-11 (Braga Textiles) at 0.8727. I used the supplier master's lead times, not the figures on the supplier portals. |
| kimi | True | 0.00261 (turn) | 13.61 | **SUP-02 (Porto Knit Co, Porto) scores highest, at 0.889** (0.889333 to six decimals).  - Score: 0.6 × 0.96 (on-time rate) + 0.4 × (1 − 13/60) (lead time of 13 days) = 0.576 + 0.3133 = 0.8893 - Runner-up: SUP-11 (Braga Textiles), at 0.873.  I used the lead times and on-time rates from the supplier master records (`supplier_info`, updated 2026-03-02). The supplier portal publishes its own lead time... |
| langgraph | True | 0.00258 (turn) | 11.133 | **SUP-02 (Porto Knit Co) scores highest, at 0.8893.**  - On-time rate: 0.96, so 0.6 × 0.96 = 0.5760 - Lead time: 13 days, so 0.4 × (1 − 13/60) = 0.3133 - Score: 0.5760 + 0.3133 = **0.8893**  The runner-up is SUP-11 (Braga Textiles) at 0.8727. |
| openai | True | 0.00302 (turn) | 10.509 | **SUP-02 (Porto Knit Co)** scores highest, at **0.889** (0.8893 to four decimal places).  - On-time rate 0.96, so 0.6 × 0.96 = 0.576 - Lead time 13 days, so 0.4 × (1 − 13/60) = 0.4 × 0.7833 = 0.3133 - Total: 0.576 + 0.3133 = 0.8893  The next best are SUP-11 (Braga Textiles) at 0.873 and SUP-25 (Izmir Goods) at 0.830. |
| react | True | 0.00266 (turn) | 12.153 | **SUP-02 (Porto Knit Co)** scores highest, at **0.8893**.  Its inputs are an on-time rate of 0.96 and a lead time of 13 days: - 0.6 × 0.96 = 0.5760 - 0.4 × (1 − 13/60) = 0.3133 - Total = 0.8893  The next highest are SUP-11 (Braga Textiles) at 0.8727 and SUP-25 (Izmir Goods) at 0.8300. |
| react-deep | True | 0.00310 (turn) | 13.994 | **SUP-02 (Porto Knit Co) scores highest, at 0.8893.**  Its inputs are a 96% on-time rate and a 13-day lead time: - 0.6 × 0.96 = 0.5760 - 0.4 × (1 − 13/60) = 0.3133 - Total: 0.8893  The runner-up is SUP-11 (Braga Textiles) at 0.8727. |

## formula-05 turn 0

**Input:** Month-over-month growth of footwear revenue from August to September 2026, in percent?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00191 (turn) | 8.924 | Footwear revenue grew by **4.20%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45, which is +4.1975% (rounded to 4.20%)  Revenue is after discounts, in GBP. |
| deepagents | True | 0.00054 (turn) | 3.014 | Footwear revenue grew **4.20%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45, which is 15,927.45 ÷ 379,446.61 = 4.20%  This uses the category name "footwear" as the system lists it, and revenue is after discounts. |
| graph | True | 0.00239 (turn) | 2.923 | Footwear revenue grew about **4.2%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45  This is based on the category sales total for all stores. The growth is calculated on the full month of September, which is complete in the data. |
| kimi | True | 0.00118 (turn) | 6.659 | Footwear revenue grew by **4.2%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Increase: £15,927.45  I used the "Footwear" category from the sales data, with revenue after discounts in GBP. |
| langgraph | True | 0.00033 (turn) | 2.693 | Footwear revenue grew **4.2%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45, which is 15,927.45 ÷ 379,446.61 = 4.197% |
| openai | True | 0.00140 (turn) | 1.926 | Footwear revenue grew about **4.20%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45, which is 15,927.45 ÷ 379,446.61 = 4.20% |
| react | True | 0.00039 (turn) | 2.905 | Footwear revenue grew about **4.2%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45, or +4.20% (15,927.45 ÷ 379,446.61)  I used the category name "Footwear" and revenue after discounts. |
| react-deep | True | 0.00050 (turn) | 2.354 | Footwear revenue grew **4.20%** from August to September 2026.  - August 2026: £379,446.61 - September 2026: £395,374.06 - Change: +£15,927.45, and 15,927.45 / 379,446.61 = 4.20%  Revenue is after discounts, and the figures come from the sales data for the "footwear" category. |

## formula-06 turn 0

**Input:** What's the average gross margin % of knitwear, weighted by Q3 2026 units sold (current prices and costs)?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00436 (turn) | 11.449 | The unit-weighted average gross margin for knitwear in Q3 2026 (1 July to 30 September) is **54.8%**.  - **Method:** For each SKU, margin % = (current price − unit cost) / current price, from the catalogue. Each SKU's margin is weighted by its Q3 units sold, then divided by total units. - **Coverage:** 243 knitwear SKUs sold in Q3, 9,174 units in total. All 243 matched a catalogue entry. - **Sourc... |
| deepagents | True | 0.00387 (turn) | 10.016 | The unit-weighted average gross margin for knitwear in Q3 2026 (1 July to 30 September) is **54.82%**.  I took each knitwear SKU's gross margin at current price and unit cost, ((price − cost) / price), and weighted it by its Q3 units sold. That covers 243 SKUs and 9,174 units. Every SKU that sold in Q3 was found in the knitwear catalogue.  If you instead want the margin on total Q3 revenue, weight... |
| graph | True | 0.00872 (turn) | 9.561 | The unit-weighted average gross margin for knitwear in Q3 2026 (1 July to 30 September) is **54.8%**.  - **Method:** Each SKU's gross margin is (price − unit cost) ÷ price, using current catalogue prices and costs. Those margins are averaged with Q3 units sold as weights. - **Coverage:** 243 knitwear SKUs sold 9,174 units in Q3, and every one matched a catalogue record.  For reference, weighting b... |
| kimi | True | 0.00374 (turn) | 12.197 | The unit-weighted average gross margin for knitwear is **54.8%**.  This covers 243 knitwear SKUs that sold 9,174 units from 1 July to 30 September 2026. Each SKU's margin is (price − unit cost) ÷ price, using the current catalogue prices and costs. Each margin is then weighted by that SKU's Q3 units. All 243 SKUs matched to the catalogue.  For reference, weighting by revenue instead gives 56.7%. |
| langgraph | True | 0.00361 (turn) | 9.077 | The unit-weighted average gross margin for knitwear in Q3 2026 (July to September) is **54.8%**.  I took each knitwear SKU's gross margin at current price and unit cost, ((price − cost) / price), and weighted it by its Q3 units sold. That covers 243 SKUs and 9,174 units. No SKU sold below cost.  For comparison, the revenue-weighted margin is 56.7%, and a simple average across SKUs is 53.9%. |
| openai | True | 0.01084 (turn) | 13.168 | The unit-weighted average gross margin for knitwear in Q3 2026 (July to September) is **54.8%**.  I took each knitwear SKU's gross margin at current price and unit cost, ((price − cost) / price), and weighted it by its Q3 units sold. Q3 covers 9,174 units across 243 SKUs, and all 243 matched the catalogue.  For comparison, a revenue-weighted margin (total margin divided by total revenue at current... |
| react | True | 0.00306 (turn) | 7.251 | The unit-weighted average gross margin for knitwear in Q3 2026 (1 July to 30 September) is **54.8%**.  - **Method:** I took each knitwear SKU's gross margin at current prices and costs, (price − unit cost) ÷ price, and averaged those margins weighted by Q3 units sold. - **Coverage:** 243 SKUs sold in Q3, totalling 9,174 units. All 243 matched the catalogue.  For reference, weighting by revenue ins... |
| react-deep | True | 0.00322 (turn) | 6.694 | The unit-weighted average gross margin for knitwear in Q3 2026 is **54.8%**.  - **Method:** For each knitwear SKU, I took gross margin % = (current price − unit cost) / current price, then weighted each SKU's margin by its Q3 units sold (1 Jul to 30 Sep 2026). - **Coverage:** All 243 knitwear SKUs that sold in Q3 matched the catalogue, covering 9,174 units.  If you meant the margin weighted by rev... |

