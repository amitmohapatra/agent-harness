"""Model-free: what a later turn of a sandboxed (remote) Kimi conversation is told of the earlier ones."""
from trellis.harness import conversation
from trellis.harness.history import Called, Said, Speaker
earlier = [
    Said(Speaker.USER, "Export a stock report for SKU-00010..SKU-00014 as a CSV file."),
    Said(Speaker.ASSISTANT, "", (Called("c1", "export_stock_report", {"skus": ["SKU-00010"]}),)),
    Said(Speaker.TOOL, '{"file": "stock-report-1.csv", "rows": 5, "as_of": "2026-10-30T09:00:00Z"}', tool_call_id="c1"),
    Said(Speaker.ASSISTANT, "I exported the stock report and saved it as `outputs/stock-report.csv`."),
]
text = conversation.rendered(earlier)
print(text)
print("tool result (file name) carried:", "stock-report-1.csv" in text, "| the call carried:", "export_stock_report" in text)
