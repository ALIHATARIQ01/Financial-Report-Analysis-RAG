import pytest

from src import financial_calculations as fc
from src.hybrid_retriever import reciprocal_rank_fusion
from src.query_analyzer import analyze
from src.table_extractor import canonical_metric, extract_tables_from_html, parse_number

META = {"company": "Apple", "fiscal_year": 2024, "source_url": "u", "filing_date": "2024-11-01", "accession": "a"}


def test_growth_and_margins():
    assert fc.percentage_growth(110, 100).value == pytest.approx(10.0)
    assert fc.percentage_growth(90, 100).value == pytest.approx(-10.0)
    assert fc.net_profit_margin(25, 100).value == pytest.approx(25.0)
    assert fc.operating_profit_margin(30, 120).value == pytest.approx(25.0)
    y = fc.yoy_comparison(391035, 383285)
    assert y.value == pytest.approx(2.0219, abs=1e-3) and y.extras["absolute_change"] == 7750


def test_safe_handling_of_missing_and_zero():
    assert not fc.percentage_growth(None, 100).ok
    r = fc.percentage_growth(10, 0)
    assert not r.ok and r.warnings
    assert not fc.net_profit_margin(5, 0).ok
    assert fc.percentage_growth(-5, -10).warnings  # negative base flagged


def test_rrf_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert list(fused)[0] == "a"
    order = [d for d, _ in reciprocal_rank_fusion([["a", "b"], ["b", "a"]])]
    assert set(order) == {"a", "b"}


def test_number_parsing():
    assert parse_number("391,035") == 391035
    assert parse_number("(1,234)") == -1234
    assert parse_number("(1,234") == -1234
    assert parse_number("5%") is None and parse_number("Net sales") is None


def test_canonical_metrics():
    assert canonical_metric("Total net sales") == "revenue"
    assert canonical_metric("Net income (loss)") == "net_income"
    assert canonical_metric("Net cash provided by (used in) operating activities") == "operating_cash_flow"
    assert canonical_metric("Cost of sales") == ""


def test_table_extraction_scale_years_and_negatives():
    html = """<p>(In millions)</p><table>
    <tr><td></td><td>September 28, 2024</td><td>September 30, 2023</td><td>Change</td></tr>
    <tr><td>Total net sales</td><td>$</td><td>391,035</td><td></td><td>$</td><td>383,285</td><td>2</td><td>%</td></tr>
    <tr><td>Other income</td><td>(269</td><td>)</td><td></td><td>—</td></tr></table>"""
    rows = extract_tables_from_html(html, META)
    rev = {r["report_year"]: r["value_usd"] for r in rows if r["metric"] == "revenue"}
    assert rev == {2024: 391035e6, 2023: 383285e6}
    other = [r for r in rows if r["row_label"] == "Other income"]
    assert other[0]["value_raw"] == -269 and len(other) == 1  # dash placeholder dropped, alignment preserved


def test_query_analyzer():
    p = analyze("Compare Apple's revenue in 2023 and 2024. What was the percentage growth?")
    assert p.companies == ["Apple"] and p.years == [2023, 2024] and "growth" in p.operations and p.mode == "numeric"
    p = analyze("Compare the net profit margins of Apple and Microsoft")
    assert p.companies == ["Apple", "Microsoft"] and "margin_net" in p.operations and p.needs_numbers
    p = analyze("What risks could affect Microsoft's future business performance?")
    assert p.mode == "text"
    p = analyze("Which company had the highest revenue growth?")
    assert "rank_high" in p.operations and "growth" in p.operations and p.metrics == ["revenue"]
