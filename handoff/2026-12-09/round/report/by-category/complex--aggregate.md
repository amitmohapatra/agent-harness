# complex / aggregate

8 questions, adapters: claude, deepagents, graph, kimi, langgraph, openai, react, react-deep

## aggregate-01 turn 0

**Input:** What was total revenue in the north region in Q3 2026 (Jul-Sep)?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00128 (turn) | 3.083 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |
| deepagents | True | 0.00033 (turn) | 1.347 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |
| graph | True | 0.00152 (turn) | 2.256 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |
| kimi | True | 0.00068 (turn) | 4.948 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |
| langgraph | True | 0.00024 (turn) | 1.707 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |
| openai | True | 0.00130 (turn) | 3.031 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74** (after discounts). |
| react | True | 0.00025 (turn) | 1.769 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |
| react-deep | True | 0.00035 (turn) | 1.685 | Total revenue for the north region in Q3 2026 (1 July to 30 September) was **£1,523,104.74**, after discounts. |

## aggregate-02 turn 0

**Input:** List the top 5 knitwear SKUs by revenue in August 2026.

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00176 (turn) | 5.724 | The top 5 knitwear SKUs by revenue in August 2026 (1–31 August, GBP after discounts) are:  \| Rank \| SKU \| Revenue (£) \| \|---\|---\|---\| \| 1 \| SKU-00108 \| 46,435.28 \| \| 2 \| SKU-00189 \| 24,873.41 \| \| 3 \| SKU-00034 \| 22,236.58 \| \| 4 \| SKU-00234 \| 18,874.34 \| \| 5 \| SKU-00048 \| 17,642.44 \|  Knitwear was 201 SKUs with August sales. Knitwear as a category brought in £346,485.16 ... |
| deepagents | True | 0.00063 (turn) | 3.413 | The top 5 knitwear SKUs by revenue in August 2026 (1–31 August, after discounts) are:  \| Rank \| SKU \| Revenue (GBP) \| \|---\|---\|---\| \| 1 \| SKU-00108 \| 46,435.28 \| \| 2 \| SKU-00189 \| 24,873.41 \| \| 3 \| SKU-00034 \| 22,236.58 \| \| 4 \| SKU-00234 \| 18,874.34 \| \| 5 \| SKU-00048 \| 17,642.44 \|  The category filter matched 201 knitwear SKUs with August sales. I can look up product na... |
| graph | True | 0.00174 (turn) | 2.426 | The top 5 knitwear SKUs by revenue in August 2026 (1 to 31 August, after discounts, GBP):  \| Rank \| SKU \| Revenue (£) \| \|---\|---\|---\| \| 1 \| SKU-00108 \| 46,435.28 \| \| 2 \| SKU-00189 \| 24,873.41 \| \| 3 \| SKU-00034 \| 22,236.58 \| \| 4 \| SKU-00234 \| 18,874.34 \| \| 5 \| SKU-00048 \| 17,642.44 \|  Knitwear had 201 SKUs with sales in August, so these five are the leaders from that gro... |
| kimi | True | 0.00271 (turn) | 7.481 | Top 5 knitwear SKUs by revenue in August 2026 (1–31 Aug, GBP after discounts):  \| Rank \| SKU \| Product \| Revenue \| \|---\|---\|---\|---\| \| 1 \| SKU-00108 \| Cotton Crew Sweater Forest \| £46,435.28 \| \| 2 \| SKU-00189 \| Wool-Blend Vest Charcoal \| £24,873.41 \| \| 3 \| SKU-00034 \| Merino Vest Cream \| £22,236.58 \| \| 4 \| SKU-00234 \| Chunky Vest Cream \| £18,874.34 \| \| 5 \| SKU-00048... |
| langgraph | True | 0.00081 (turn) | 3.967 | The top 5 knitwear SKUs by revenue in August 2026 (1–31 August, GBP, after discounts):  \| Rank \| SKU \| Product \| Revenue (£) \| \|---\|---\|---\|---\| \| 1 \| SKU-00108 \| Cotton Crew Sweater Forest \| 46,435.28 \| \| 2 \| SKU-00189 \| Wool-Blend Vest Charcoal \| 24,873.41 \| \| 3 \| SKU-00034 \| Merino Vest Cream \| 22,236.58 \| \| 4 \| SKU-00234 \| Chunky Vest Cream \| 18,874.34 \| \| 5 \| S... |
| openai | True | 0.00252 (turn) | 3.507 | Here are the top 5 knitwear SKUs by revenue in August 2026 (1–31 August, revenue after discounts):  \| Rank \| SKU \| Product \| Revenue (GBP) \| \|---\|---\|---\|---\| \| 1 \| SKU-00108 \| Cotton Crew Sweater Forest \| 46,435.28 \| \| 2 \| SKU-00189 \| Wool-Blend Vest Charcoal \| 24,873.41 \| \| 3 \| SKU-00034 \| Merino Vest Cream \| 22,236.58 \| \| 4 \| SKU-00234 \| Chunky Vest Cream \| 18,874.3... |
| react | True | 0.00084 (turn) | 3.586 | Here are the top 5 knitwear SKUs by revenue in August 2026 (1–31 August, revenue after discounts):  \| Rank \| SKU \| Product \| Revenue (GBP) \| \|---\|---\|---\|---\| \| 1 \| SKU-00108 \| Cotton Crew Sweater Forest \| 46,435.28 \| \| 2 \| SKU-00189 \| Wool-Blend Vest Charcoal \| 24,873.41 \| \| 3 \| SKU-00034 \| Merino Vest Cream \| 22,236.58 \| \| 4 \| SKU-00234 \| Chunky Vest Cream \| 18,874.3... |
| react-deep | True | 0.00101 (turn) | 6.32 | The top 5 knitwear SKUs by revenue in August 2026 (1–31 Aug, after discounts, GBP):  \| Rank \| SKU \| Product \| Revenue (£) \| \|---\|---\|---\|---\| \| 1 \| SKU-00108 \| Cotton Crew Sweater Forest \| 46,435.28 \| \| 2 \| SKU-00189 \| Wool-Blend Vest Charcoal \| 24,873.41 \| \| 3 \| SKU-00034 \| Merino Vest Cream \| 22,236.58 \| \| 4 \| SKU-00234 \| Chunky Vest Cream \| 18,874.34 \| \| 5 \| SKU-... |

## aggregate-03 turn 0

**Input:** What was the gross profit of denim in Q2 2026 — revenue minus units x unit cost, over every sales line?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00634 (turn) | 13.833 | Denim gross profit for Q2 2026 (1 April to 30 June) was **£338,816.10**.  - Revenue: £638,896.78 - Cost of units sold (units × catalogue unit cost): £300,080.68 - Gross profit = revenue − cost = £338,816.10  This covers all 237 denim SKUs with sales in the quarter. Each one matched a catalogue entry, so none were left out. Because revenue and units were summed per SKU, the result equals the sum ov... |
| deepagents | True | 0.00579 (turn) | 12.723 | Denim gross profit for Q2 2026 (1 April to 30 June) was **£338,816.10**.  - Revenue: £638,896.78 - Cost (units × unit cost): £300,080.68 across 6,997 units - Gross margin: 53.0%  I grouped sales by SKU for the quarter, multiplied each SKU's units by its catalogue unit cost, and summed. All 237 denim SKUs that sold in the quarter had a cost on file.  The unit costs are the current catalogue values,... |
| graph | True | 0.01402 (turn) | 8.292 | Denim gross profit for Q2 2026 (1 April to 30 June 2026) was **£338,816.10**.  - Revenue: £638,896.78 across 1,974 sales lines - Cost (units × catalogue unit cost): £300,080.68 - Gross profit: £638,896.78 − £300,080.68 = £338,816.10  Every line matched a denim SKU in the catalogue, so none were left out. Unit costs are the current catalogue values, since the sales data has no cost history. Duplica... |
| kimi | True | 0.00353 (turn) | 9.683 | Denim gross profit for Q2 2026 (1 April to 30 June) was **£338,816.10**.  - Revenue: £638,896.78 - Cost (units × unit cost): £300,080.68 - Units sold: 6,997 across 1,974 sales lines  Every sales line matched a denim SKU in the catalogue, so none were left out. The unit costs are the current catalogue figures, not the cost at the time of each sale, so if costs changed during the quarter the result ... |
| langgraph | True | 0.00619 (turn) | 11.548 | Denim gross profit for Q2 2026 (1 April to 30 June) was **£338,816.10**.  - Revenue: £638,896.78 (after discounts) - Cost of units sold: £300,080.68 (6,997 units, each at its catalogue unit cost) - Gross profit: £638,896.78 − £300,080.68 = £338,816.10  The sales lines don't carry a cost, so I used each SKU's current unit cost from the catalogue. If unit costs changed during the quarter, the true h... |
| openai | True | 0.01717 (turn) | 16.973 | Denim gross profit for Q2 2026 (1 April to 30 June) was **£338,816.10**.  - Revenue: £638,896.78 (after discounts), across 6,997 units in 237 SKUs - Cost: £300,080.68 (units × unit cost) - Gross profit: £638,896.78 − £300,080.68 = £338,816.10  The cost side uses each SKU's unit cost from the current catalogue, because the tools don't provide historical unit costs. If costs changed during the quart... |
| react | True | 0.00547 (turn) | 11.367 | Denim gross profit for Q2 2026 (1 April to 30 June) was **£338,816.10**.  - Revenue: £638,896.78 (6,997 units across 237 denim SKUs) - Cost of units sold: £300,080.68 (units × unit cost, summed by SKU) - Gross margin: 53.0%  One caveat: the catalogue gives only each SKU's current unit cost, and I found no source for historical costs. If unit costs changed during the quarter, the cost figure and th... |
| react-deep | True | 0.00890 (turn) | 9.735 | The gross profit for denim in Q2 2026 (1 April to 30 June) was **£338,816.10**.  - **Revenue:** £638,896.78 - **Cost (units × unit cost):** £300,080.68 - **Gross profit:** £338,816.10 (about 53% of revenue)  This covers all 1,974 denim sales lines in the period, 6,997 units in total. Every SKU on those lines matched the denim catalogue, so none were left out.  The unit costs are the current catalo... |

## aggregate-04 turn 0

**Input:** Which 3 SKUs made the most gross profit (revenue minus units x unit cost) over all of 2026's sales lines so far?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00331 (turn) | 13.079 | The top 3 SKUs by gross profit for 1 January to 30 September 2026 are:  1. **SKU-00938**: £470,327.11 gross profit (3,708 units, £748,204.63 revenue, unit cost £74.94) 2. **SKU-00108**: £233,103.02 gross profit (1,818 units, £388,978.34 revenue, unit cost £85.74) 3. **SKU-01984**: £212,330.39 gross profit (1,609 units, £342,562.85 revenue, unit cost £80.94)  Gross profit is revenue minus units × u... |
| deepagents | True | 0.02027 (turn) | 33.416 | The top 3 SKUs by 2026 gross profit are:  1. **SKU-00938, Trail Sandal Forest:** £470,327.11 gross profit (revenue £748,204.63, 3,708 units at £74.94 unit cost) 2. **SKU-00108, Cotton Crew Sweater Forest:** £233,103.02 gross profit (revenue £388,978.34, 1,818 units at £85.74) 3. **SKU-01984, Breathable Running Shorts Cream:** £212,330.39 gross profit (revenue £342,562.85, 1,609 units at £80.94)  T... |
| graph | True | 0.02673 (turn) | 9.412 | The top 3 SKUs by gross profit for 1 Jan to 30 Sep 2026 are:  1. **SKU-00938, Trail Sandal Forest**: £470,327.11 gross profit (revenue £748,204.63, 3,708 units at £74.94 unit cost) 2. **SKU-00108, Cotton Crew Sweater Forest**: £233,103.02 (revenue £388,978.34, 1,818 units at £85.74) 3. **SKU-01984, Breathable Running Shorts Cream**: £212,330.39 (revenue £342,562.85, 1,609 units at £80.94)  Gross p... |
| kimi | True | 0.00345 (turn) | 9.996 | The top 3 SKUs by gross profit for 1 January to 30 September 2026 are:  \| Rank \| SKU \| Name \| Revenue (£) \| Units \| Unit cost (£) \| Gross profit (£) \| \|---\|---\|---\|---\|---\|---\|---\| \| 1 \| SKU-00938 \| Trail Sandal Forest \| 748,204.63 \| 3,708 \| 74.94 \| 470,327.11 \| \| 2 \| SKU-00108 \| Cotton Crew Sweater Forest \| 388,978.34 \| 1,818 \| 85.74 \| 233,103.02 \| \| 3 \| SKU-0198... |
| langgraph | True | 0.01541 (turn) | 13.63 | The top 3 SKUs by 2026 gross profit (January 1 to September 30) are:  \| Rank \| SKU \| Product \| Revenue \| Units \| Unit cost \| Gross profit \| \|---\|---\|---\|---\|---\|---\|---\| \| 1 \| SKU-00938 \| Trail Sandal Forest \| £748,204.63 \| 3,708 \| £74.94 \| £470,327.11 \| \| 2 \| SKU-00108 \| Cotton Crew Sweater Forest \| £388,978.34 \| 1,818 \| £85.74 \| £233,103.02 \| \| 3 \| SKU-01984 \| ... |
| openai | True | 0.03571 (turn) | 23.179 | The top 3 SKUs by gross profit for 2026 (1 Jan to 30 Sep) are:  1. **SKU-00938, Trail Sandal Forest**: gross profit £470,327.11 (revenue £748,204.63, 3,708 units, unit cost £74.94) 2. **SKU-00108, Cotton Crew Sweater Forest**: gross profit £233,103.02 (revenue £388,978.34, 1,818 units, unit cost £85.74) 3. **SKU-01984, Breathable Running Shorts Cream**: gross profit £212,330.39 (revenue £342,562.8... |
| react | True | 0.01244 (turn) | 13.077 | The top 3 SKUs by gross profit for 1 January to 30 September 2026 are:  1. **SKU-00938, Trail Sandal Forest**: gross profit £470,327.11 (revenue £748,204.63, 3,708 units, unit cost £74.94) 2. **SKU-00108, Cotton Crew Sweater Forest**: gross profit £233,103.02 (revenue £388,978.34, 1,818 units, unit cost £85.74) 3. **SKU-01984, Breathable Running Shorts Cream**: gross profit £212,330.39 (revenue £3... |
| react-deep | True | 0.01697 (turn) | 17.727 | The three SKUs with the highest gross profit in 2026 (1 Jan to 30 Sep) are:  1. **SKU-00938, Trail Sandal Forest (footwear):** gross profit £470,327.11 (revenue £748,204.63 on 3,708 units) 2. **SKU-00108, Cotton Crew Sweater Forest (knitwear):** gross profit £233,103.02 (revenue £388,978.34 on 1,818 units) 3. **SKU-01984, Breathable Running Shorts Cream (activewear):** gross profit £212,330.39 (re... |

## aggregate-05 turn 0

**Input:** Which supplier's products brought in the most revenue in 2026 so far, and how much?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00172 (turn) | 5.1 | Supplier **SUP-24 (Hanoi Mills)** brought in the most revenue in 2026 so far: **£1,285,983.79** after discounts, from 1 January to 30 September 2026.  The runner-up was SUP-17 at £1,219,483.75, about £66,500 behind.  The sales data only runs to 30 September 2026, so this covers nine months. If you want October to December included, that data isn't available to me yet. |
| deepagents | True | 0.00064 (turn) | 2.81 | The supplier with the most revenue in 2026 so far is **Hanoi Mills (SUP-24)**, with **£1,285,983.79** in revenue.  This covers 1 January to 30 September 2026, the full period the sales data holds. Revenue is after discounts. The next two are SUP-17 at £1,219,483.75 and SUP-09 at £1,127,697.20. |
| graph | True | 0.00248 (turn) | 3.432 | Supplier **SUP-24 (Hanoi Mills)** brought in the most revenue in 2026 so far: **£1,285,983.79** from 1 January to 30 September 2026, the latest date in the sales data.  The next three were SUP-17 at £1,219,483.75, SUP-09 at £1,127,697.20 and SUP-12 at £969,467.13. |
| kimi | True | 0.00115 (turn) | 8.076 | Supplier **SUP-24, Hanoi Mills**, brought in the most revenue in 2026: **£1,285,983.79** from 1 January to 30 September 2026 (the latest date in the sales data).  It was ahead of the next two suppliers, SUP-17 (£1,219,483.75) and SUP-09 (£1,127,697.20). |
| langgraph | True | 0.00053 (turn) | 2.88 | Supplier **SUP-24 (Hanoi Mills)** brought in the most revenue in 2026 so far: **£1,285,983.79** (1 January to 30 September 2026, after discounts).  The next four were: - SUP-17: £1,219,483.75 - SUP-09: £1,127,697.20 - SUP-12: £969,467.13 - SUP-13: £829,553.87 |
| openai | True | 0.00224 (turn) | 3.321 | The supplier with the most revenue in 2026 so far (1 January to 30 September) is **SUP-24 (Hanoi Mills)**, with **£1,285,983.79** in sales after discounts.  For comparison, the next two were SUP-17 at £1,219,483.75 and SUP-09 at £1,127,697.20. |
| react | True | 0.00044 (turn) | 2.615 | Supplier **SUP-24 (Hanoi Mills)** had the highest revenue in 2026, at **£1,285,983.79** (after discounts).  This covers 1 January to 30 September 2026, the latest period in the sales data. Sales data is not available for October to December, so this is not a full-year figure. |
| react-deep | True | 0.00053 (turn) | 2.945 | **SUP-24** brought in the most revenue: **£1,285,983.79** in 2026 so far.  This covers 1 January to 30 September 2026, the full range of the sales data, so it is not a full calendar year. The runners-up were SUP-17 (£1,219,483.75) and SUP-09 (£1,127,697.20). Revenue is after discounts. |

## aggregate-06 turn 0

**Input:** How many distinct SKUs sold at least one unit in the west in September 2026?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00376 (turn) | 6.759 | **740 distinct SKUs** sold at least one unit in the west region in September 2026.  I took "the west" as the west region, which covers 10 stores (Bristol, Cardiff, Gloucester, Hereford, Swansea, Worcester, Taunton, Cheltenham, Newport, Shrewsbury). The count is over 1–30 September 2026, and every SKU in the result has a positive unit total. |
| deepagents | True | 0.00258 (turn) | 4.584 | **740 distinct SKUs** sold at least one unit in the West region in September 2026 (1–30 Sept, inclusive). Every one of the 740 SKUs had a positive unit count. |
| graph | True | 0.00523 (turn) | 4.037 | **740 distinct SKUs** sold at least one unit in the West region in September 2026 (1–30 September, West-region stores). |
| kimi | True | 0.00311 (turn) | 12.499 | **740 distinct SKUs** sold at least one unit in the West region in September 2026 (1–30 Sep 2026).  I counted the SKUs with positive unit totals for that region and date range from the sales summary, and all 740 have at least one unit sold. |
| langgraph | True | 0.00247 (turn) | 5.116 | **740 distinct SKUs** sold at least one unit in the West region in September 2026 (1 to 30 September). Together they sold 5,295 units. |
| openai | True | 0.00511 (turn) | 4.852 | **740 distinct SKUs** sold at least one unit in the west region in September 2026 (1 to 30 September). The sales summary returned 740 SKU groups, each with a positive unit count and no duplicates. |
| react | True | 0.00247 (turn) | 5.284 | The answer is **740 distinct SKUs** sold at least one unit in the West region in September 2026 (1–30 September).  I counted the SKUs in the region-filtered September sales summary and checked that all 740 are distinct and that each has at least 1 unit sold. |
| react-deep | True | 0.00253 (turn) | 4.234 | 740 distinct SKUs sold at least one unit in the West region in September 2026 (1–30 Sept, all West stores). Every one of the 740 rows has positive units, so none drop out. |

## aggregate-07 turn 0

**Input:** Which south store has the highest average units per sales line in 2026 so far, and what is it?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00202 (turn) | 7.978 | **Brighton (S02)** has the highest average units per sales line in the south region for 2026: **3.59 units per line** (3,954 units across 1,100 lines).  The next closest are Southampton (S06) at 3.58 and Exeter (S10) at 3.56. Bath (S22) sells the most units in the south, 15,290, but averages only 3.52 per line because it also has the most lines, 4,343.  The data covers 1 January to 30 September 20... |
| deepagents | True | 0.00169 (turn) | 8.341 | **Brighton (S02)** has the highest average units per sales line among south stores in 2026 so far (1 January to 30 September): **about 3.59 units per line**.  That is 3,954 units across 1,100 sales lines. The next highest are Southampton (S06) at 3.58 and Exeter (S10) at 3.56. Bath (S22) has the most volume, with 15,290 units, but averages 3.52 units per line. |
| graph | True | 0.00309 (turn) | 5.116 | The south store with the highest average units per sales line in 2026 so far (1 Jan to 30 Sep) is **S02, Brighton**, at about **3.59 units per line** (3,954 units across 1,100 sales lines).  The next highest are S06 Southampton at 3.58 and S10 Exeter at 3.56. S22 Bath sells the most in total, but its average is lower, at 3.52 units per line. |
| kimi | True | 0.00199 (turn) | 8.873 | The south store with the highest average units per sales line in 2026 so far (1 January to 30 September) is **S02, Brighton**, at **about 3.59 units per line** (3,954 units across 1,100 sales lines).  It is narrowly ahead of S06 Southampton (3.58). S22 Bath sells the most units overall (15,290), but its average is lower, at about 3.52 per line. |
| langgraph | True | 0.00137 (turn) | 5.9 | **S02 (Brighton)** has the highest average units per sales line among south stores in 2026 so far: **3.595 units per line** (3,954 units across 1,100 lines, 1 January to 30 September 2026).  The next highest are S06 Southampton at 3.579 and S10 Exeter at 3.557. Bath (S22) sells the most overall, with 15,290 units, but its average is 3.521 units per line, which puts it fifth. |
| openai | True | 0.00475 (turn) | 7.372 | The south store with the highest average units per sales line in 2026 so far (1 Jan to 30 Sep) is **S02**, at about **3.59 units per line** (3,954 units across 1,100 lines).  It is narrowly ahead of S06 (3.58) and S10 (3.56). S22 is the region's biggest store by volume, with 15,290 units, but its average is 3.52 units per line, which puts it fifth. |
| react | True | 0.00157 (turn) | 6.782 | The south store with the highest average units per sales line in 2026 so far (1 Jan to 30 Sep) is **S02, Brighton**, at about **3.59 units per line** (3,954 units across 1,100 lines).  Runner-up is S06 (Southampton) at 3.58. S22 (Bath) has the most sales overall, but its average is lower, at 3.52 units per line. |
| react-deep | True | 0.00189 (turn) | 10.181 | **S02 (Brighton)** has the highest average units per sales line among south stores in 2026 so far (1 Jan to 30 Sep): **3.59 units per line** (3,954 units across 1,100 lines).  The closest is S06 (Southampton) at 3.58 (4,005 units across 1,119 lines). S22 (Bath) sells the most units in the region, 15,290, but its average is lower, about 3.52, because it also has many more lines (4,343). |

## aggregate-08 turn 0

**Input:** What share of 2026's revenue so far came from the top 20 SKUs, in percent?

| adapter | passed | cost $ | latency s | output |
|---|---|---|---|---|
| claude | True | 0.00300 (turn) | 10.578 | The top 20 SKUs produced about **25.0%** of 2026 revenue so far (1 January to 30 September 2026).  - Top 20 SKUs: £4,270,983.40 - All 2026 revenue (sum of the monthly totals): £17,092,911.97 - Share: 4,270,983.40 ÷ 17,092,911.97 = 24.99%, which rounds to 25.0%  The SKU ranking (1,999 SKUs with sales) and the monthly totals reconcile to the same overall revenue figure. Revenue is after discounts, i... |
| deepagents | True | 0.00101 (turn) | 4.714 | The top 20 SKUs by revenue made up **24.99%** of 2026 revenue to date (1 January to 30 September 2026).  - Top 20 SKUs: £4,270,983.40 - All revenue: £17,092,911.97 (the sum of the nine monthly totals) |
| graph | True | 0.01019 (turn) | 5.612 | The top 20 SKUs account for **about 25.0%** of 2026 revenue so far (1 January to 30 September 2026).  - Top 20 SKUs: £4,270,983.40 - All SKUs: £17,092,911.97 (1,999 SKUs with sales in the period)  The 20 SKUs are ranked by revenue after discounts. |
| kimi | True | 0.00218 (turn) | 8.888 | About **25.0%** of 2026 revenue so far (1 January to 30 September) came from the top 20 SKUs by revenue.  - Top 20 SKUs: £4,270,983.40 - All SKUs: £17,092,911.97 (1,999 SKUs) - Share: 4,270,983.40 ÷ 17,092,911.97 = 24.99%  Revenue is after discounts, in GBP. |
| langgraph | True | 0.00665 (turn) | 6.35 | About **25.0%** of 2026 revenue so far (1 January to 30 September) came from the top 20 SKUs by revenue.  - Top 20 SKUs: £4,270,983.40 - All SKUs: £17,092,911.97 (1,999 SKUs with sales) - Share: 24.99%  Revenue is after discounts, in GBP. |
| openai | True | 0.01022 (turn) | 5.881 | The top 20 SKUs account for **about 25.0%** of 2026 revenue so far (1 January to 30 September 2026).  - Top 20 SKUs: £4,270,983.40 - All SKUs: £17,092,911.97 (1,999 SKUs with sales) - Share: 24.99% |
| react | True | 0.00119 (turn) | 5.896 | The top 20 SKUs account for **24.99%** of 2026 revenue so far (1 January to 30 September 2026).  - Top 20 SKUs: £4,270,983.40 - All revenue: £17,092,911.97  Both figures are revenue after discounts, in GBP. The total is the sum of the monthly totals, which covers every SKU. |
| react-deep | True | 0.00098 (turn) | 5.382 | The top 20 SKUs account for **25.0%** of 2026 revenue so far (1 January to 30 September 2026).  - Top 20 SKUs: £4,270,983.40 - Total revenue: £17,092,911.97 (sum of the monthly totals, all SKUs) - Share: 4,270,983.40 / 17,092,911.97 = 24.99%, shown as 25.0% |

