"""Evaluation: retrieval (BM25 vs Vector vs Hybrid-RRF), numerical accuracy, table extraction accuracy,
answer grounding. Run after the index is built:

    python -m evaluation.evaluation            # full evaluation -> evaluation/results/
    python -m evaluation.evaluation --examples # also writes docs/example_outputs.md (real outputs)
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from src.companyfacts_parser import TAG_MAP, _d, fiscal_year_of
from src.config import COMPANIES, FACTS_DIR, ROOT
from src.pipeline import FinancialRAG

RESULTS = ROOT / "evaluation" / "results"
K = 5


def raw_value(company, year, metric):
    """Independent ground truth straight from the raw Company Facts JSON (10-K, annual duration)."""
    data = json.loads((FACTS_DIR / f"CIK{COMPANIES[company]['cik']}.json").read_text())["facts"]["us-gaap"]
    tags, kind = TAG_MAP[metric]
    for tag in tags:
        cands = [e for e in data.get(tag, {}).get("units", {}).get("USD", [])
                 if str(e.get("form", "")).startswith("10-K") and fiscal_year_of(_d(e["end"])) == year
                 and (("start" in e and 340 <= (_d(e["end"]) - _d(e["start"])).days <= 380) if kind == "duration" else "start" not in e)]
        if cands:
            return float(max(cands, key=lambda e: e["filed"])["val"])
    return None


def build_questions(y1, y2):
    T = "table"
    return [
        dict(q=f"What was Apple's revenue in {y2}?", t="value", c=["Apple"], m="revenue", y=y2, gold=dict(company="Apple", doc_type=T, text=r"total net sales|net sales")),
        dict(q=f"Compare Apple's revenue in {y1} and {y2}. What was the percentage growth?", t="growth", c=["Apple"], m="revenue", y=(y1, y2), gold=dict(company="Apple", doc_type=T, text=r"total net sales|net sales")),
        dict(q=f"What was Microsoft's operating income in {y2}?", t="value", c=["Microsoft"], m="operating_income", y=y2, gold=dict(company="Microsoft", doc_type=T, text=r"operating income")),
        dict(q=f"Calculate Amazon's revenue growth between {y1} and {y2}.", t="growth", c=["Amazon"], m="revenue", y=(y1, y2), gold=dict(company="Amazon", doc_type=T, text=r"total net sales|net sales")),
        dict(q=f"Which company had the highest revenue in {y2}?", t="rank", c=list(COMPANIES), m="revenue", y=y2, gold=dict(doc_type=T, text=r"total net sales|net sales|total revenue")),
        dict(q=f"Compare the net profit margins of Apple and Microsoft in {y2}.", t="margin", c=["Apple", "Microsoft"], m="net_income", y=y2, gold=dict(doc_type=T, text=r"net income")),
        dict(q="What were the major risks identified by Apple?", t="text", c=["Apple"], gold=dict(company="Apple", section=r"Risk Factors")),
        dict(q="What were Microsoft's main business segments?", t="text", c=["Microsoft"], gold=dict(company="Microsoft", text=r"segment")),
        dict(q=f"How did Microsoft's operating income change between {y1} and {y2}?", t="growth", c=["Microsoft"], m="operating_income", y=(y1, y2), gold=dict(company="Microsoft", doc_type=T, text=r"operating income")),
        dict(q="What does Amazon's annual report say about its business risks?", t="text", c=["Amazon"], gold=dict(company="Amazon", section=r"Risk Factors")),
        dict(q=f"Which company had the highest revenue growth between {y1} and {y2}?", t="rank_growth", c=list(COMPANIES), m="revenue", y=(y1, y2), gold=dict(doc_type=T, text=r"total net sales|net sales|total revenue")),
        dict(q=f"What was Amazon's net income in {y2}?", t="value", c=["Amazon"], m="net_income", y=y2, gold=dict(company="Amazon", doc_type=T, text=r"net income")),
        dict(q=f"Compare the operating profit margin of Microsoft and Amazon in {y2}.", t="margin", c=["Microsoft", "Amazon"], m="operating_income", y=y2, gold=dict(doc_type=T, text=r"operating income")),
        dict(q="What risks could affect Microsoft's future business performance?", t="text", c=["Microsoft"], gold=dict(company="Microsoft", section=r"Risk Factors|Management")),
        dict(q=f"What were Apple's total assets in {y2}?", t="value", c=["Apple"], m="total_assets", y=y2, gold=dict(company="Apple", doc_type=T, text=r"total assets")),
        dict(q="What are Apple's main products and services?", t="text", c=["Apple"], gold=dict(company="Apple", section=r"Business")),
        dict(q=f"Compare Amazon's net income in {y1} and {y2}.", t="growth", c=["Amazon"], m="net_income", y=(y1, y2), gold=dict(company="Amazon", doc_type=T, text=r"net income")),
        dict(q="What does Amazon say about cybersecurity?", t="text", c=["Amazon"], gold=dict(company="Amazon", text=r"cyber")),
        dict(q=f"What was Apple's operating profit margin in {y2}?", t="margin", c=["Apple"], m="operating_income", y=y2, gold=dict(company="Apple", doc_type=T, text=r"operating income")),
    ]


def relevant(p, gold):
    m = p["metadata"]
    if gold.get("company") and m["company"] != gold["company"]:
        return False
    if gold.get("doc_type") and m["doc_type"] != gold["doc_type"]:
        return False
    if gold.get("section") and not re.search(gold["section"], m["section"], re.I):
        return False
    if gold.get("text") and not re.search(gold["text"], p["text"], re.I):
        return False
    return True


def eval_retrieval(rag, questions):
    from src.query_analyzer import analyze
    rows = []
    for qd in questions:
        plan = analyze(qd["q"], rag.facts.companies())
        comps = plan.companies or qd["c"]
        for method in ("bm25", "vector", "hybrid"):
            res = rag.retriever.search(qd["q"], method=method, k=K, companies=comps)
            flags = [relevant(p, qd["gold"]) for p in res]
            first = next((i + 1 for i, f in enumerate(flags) if f), None)
            rows.append(dict(question=qd["q"], method=method, hit=int(any(flags)), mrr=1 / first if first else 0.0,
                             precision=sum(flags) / K))
    df = pd.DataFrame(rows)
    summary = df.groupby("method")[["hit", "mrr", "precision"]].mean().reindex(["bm25", "vector", "hybrid"])
    summary.columns = [f"Hit@{K}", f"MRR@{K}", f"Precision@{K}"]
    return df, summary


def eval_numeric(rag, questions):
    rows = []
    for qd in questions:
        if qd["t"] == "text":
            continue
        res = rag.answer(qd["q"], use_llm=False)
        calcs, ok, expected = res["calculations"], False, None
        try:
            if qd["t"] == "value":
                expected = raw_value(qd["c"][0], qd["y"], qd["m"])
                ok = any(c["kind"] == "value" and c["company"] == qd["c"][0] and c["years"] == [qd["y"]] and abs(c["value"] - expected) < 1 for c in calcs)
            elif qd["t"] == "growth":
                a, b = raw_value(qd["c"][0], qd["y"][0], qd["m"]), raw_value(qd["c"][0], qd["y"][1], qd["m"])
                expected = (b - a) / a * 100
                ok = any(c["kind"] == "growth" and c["company"] == qd["c"][0] and abs(c["value"] - expected) < 0.01 for c in calcs)
            elif qd["t"] == "margin":
                exp = {c: raw_value(c, qd["y"], qd["m"]) / raw_value(c, qd["y"], "revenue") * 100 for c in qd["c"]}
                expected = exp
                got = {c["company"]: c["value"] for c in calcs if c["kind"] == "margin"}
                ok = all(c in got and abs(got[c] - v) < 0.01 for c, v in exp.items())
            elif qd["t"] == "rank":
                exp = {c: raw_value(c, qd["y"], qd["m"]) for c in qd["c"]}
                expected = max(exp, key=exp.get)
                ok = any(c["kind"] == "ranking" and c["extras"]["winner"] == expected for c in calcs)
            elif qd["t"] == "rank_growth":
                exp = {c: raw_value(c, qd["y"][1], qd["m"]) / raw_value(c, qd["y"][0], qd["m"]) for c in qd["c"]}
                expected = max(exp, key=exp.get)
                ok = any(c["kind"] == "ranking" and c["extras"]["winner"] == expected for c in calcs)
        except Exception as e:  # missing ground truth
            expected = f"error: {e}"
        grounded = bool(res["sources"]) and all(s["url"].startswith("https://www.sec.gov") for s in res["sources"])
        names = all(c in res["answer"] for c in (qd["c"] if len(qd["c"]) < 3 else []))
        rows.append(dict(question=qd["q"], type=qd["t"], correct=int(ok), grounded_sources=int(grounded), mentions_entities=int(names),
                         expected=str(expected)[:60]))
    return pd.DataFrame(rows)


def eval_table_extraction(rag):
    tb, cf = rag.facts.tb, rag.facts.cf
    if not len(tb):
        return pd.DataFrame(), 0.0
    m = tb.merge(cf, left_on=["company", "report_year", "metric"], right_on=["company", "fiscal_year", "metric"], suffixes=("_tbl", "_cf"))
    m["match"] = (m["value_usd_tbl"] - m["value_usd_cf"]).abs() / m["value_usd_cf"].abs().clip(lower=1) < 0.005
    return m[["company", "report_year", "metric", "value_usd_tbl", "value_usd_cf", "match"]], float(m["match"].mean()) if len(m) else 0.0


def write_examples(rag, y1, y2):
    qs = [f"Compare Apple's revenue in {y1} and {y2}. What was the percentage growth?", "Which company had the highest revenue?",
          "Compare the net profit margins of Apple and Microsoft.", "What risks could affect Microsoft's future business performance?",
          "Which company had the highest revenue growth among the selected companies?"]
    out = ["# Example questions and outputs\n", "_Generated by `python -m evaluation.evaluation --examples` from the real collected filings._\n"]
    for q in qs:
        r = rag.answer(q)
        out += [f"## {q}\n", f"*Query type: {r['plan'].mode}; answered by: {r['llm']['provider']}*\n", r["answer"] + "\n", "**Sources**\n"]
        out += [f"- [{s['id']}] {s['label']} - {s['url']}" for s in r["sources"]] + [""]
    (ROOT / "docs" / "example_outputs.md").write_text("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rag = FinancialRAG.from_disk()
    common = [y for y in rag.facts.years("Apple", "revenue") if all(y in rag.facts.years(c, "revenue") for c in COMPANIES)]
    if len(common) < 2:
        raise SystemExit("Need two common reporting years across companies - collect more data first.")
    y1, y2 = common[-2], common[-1]
    questions = build_questions(y1, y2)
    print(f"{len(questions)} questions; years {y1}/{y2}")

    per_q, summary = eval_retrieval(rag, questions)
    per_q.to_csv(RESULTS / "retrieval_per_question.csv", index=False)
    summary.round(3).to_csv(RESULTS / "retrieval_summary.csv")
    num = eval_numeric(rag, questions)
    num.to_csv(RESULTS / "numeric_accuracy.csv", index=False)
    tab, tab_acc = eval_table_extraction(rag)
    tab.to_csv(RESULTS / "table_extraction_check.csv", index=False)

    md = ["# Evaluation results\n", f"Questions: {len(questions)} | k = {K} | reporting years {y1}, {y2}\n",
          "## Retrieval comparison\n", summary.round(3).to_markdown(), "",
          "## Numerical reasoning accuracy\n",
          f"Correct: {int(num.correct.sum())}/{len(num)} ({num.correct.mean():.0%}); grounded in sec.gov sources: {num.grounded_sources.mean():.0%}\n",
          "## Table extraction vs SEC Company Facts\n",
          f"Matching values: {int(tab['match'].sum()) if len(tab) else 0}/{len(tab)} ({tab_acc:.1%})\n"]
    (RESULTS / "results.md").write_text("\n".join(md))
    print("\n".join(md))
    if args.examples:
        write_examples(rag, y1, y2)


if __name__ == "__main__":
    main()
