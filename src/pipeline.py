"""End-to-end Table-Aware Hybrid RAG + numerical reasoning pipeline."""
from src import financial_calculations as fc
from src.config import COMPANIES, METRIC_LABELS
from src.financial_data import FactStore
from src.generator import generate_answer
from src.query_analyzer import analyze
from src.utils import fmt_pct, fmt_usd


class FinancialRAG:
    def __init__(self, retriever, facts):
        self.retriever, self.facts = retriever, facts

    @classmethod
    def from_disk(cls):
        from src.chunking import load_chunks
        from src.hybrid_retriever import HybridRetriever
        vs = emb = None
        try:
            from src.embeddings import get_embedder
            from src.vector_store import VectorStore
            vs = VectorStore()
            if vs.count() > 0:
                emb = get_embedder()
        except Exception as e:  # pragma: no cover
            print("Vector store unavailable, BM25 only:", e)
        return cls(HybridRetriever(load_chunks(), vs, emb), FactStore())

    # ------------------------------------------------------------------ numeric reasoning
    def _fact_dict(self, role, f):
        d = f.to_dict()
        d["role"] = role
        d["source_label"] = (f"{f.company} Form {f.form} filed {f.filed} - SEC Company Facts ({f.detail})"
                             if f.source == "SEC Company Facts" else f"{f.company} Form 10-K - {f.detail}")
        return d

    def _record(self, kind, title, res, inputs, company=None, metric=None, years=None, display=None):
        if display is None:
            display = (fmt_pct(res.value, signed=(kind == "growth")) if res.unit == "%" else fmt_usd(res.value)) if res.ok else "n/a"
        return {"kind": kind, "title": title, "company": company, "metric": metric, "years": years or [],
                "value": res.value, "display": display, "formula": res.formula, "steps": res.steps,
                "warnings": res.warnings, "extras": res.extras, "inputs": [self._fact_dict(r, f) for r, f in inputs],
                "ranking": []}

    def _ranking(self, title, items, unit, low=False):
        items = sorted(items, key=lambda x: x[1], reverse=not low)
        fmt = (lambda v: fmt_pct(v)) if unit == "%" else fmt_usd
        winner = items[0]
        return {"kind": "ranking", "title": title, "company": winner[0], "metric": None, "years": [],
                "value": winner[1], "display": f"{winner[0]} ({fmt(winner[1])})", "formula": "Sort by value",
                "steps": [], "warnings": [], "extras": {"winner": winner[0], "low": low}, "inputs": [],
                "ranking": [{"company": c, "value": v, "display": fmt(v)} for c, v in items]}

    def _latest_common(self, companies, metrics):
        sets = [set(self.facts.years(c, m)) for c in companies for m in metrics]
        common = set.intersection(*sets) if sets else set()
        return max(common) if common else None

    def _years_pair(self, company, metric, plan_years):
        if len(plan_years) >= 2:
            return plan_years[0], plan_years[-1]
        if len(plan_years) == 1:
            return plan_years[0] - 1, plan_years[0]
        avail = self.facts.years(company, metric)
        return (avail[-2], avail[-1]) if len(avail) >= 2 else None

    def _numeric(self, plan, companies, years):
        calcs, warns = [], []
        metrics = plan.metrics or ["revenue"]
        ops = plan.operations
        low = "rank_low" in ops
        rank = "rank_high" in ops or low

        def need(c, y, m):
            f = self.facts.get(c, y, m)
            if f is None:
                warns.append(f"{METRIC_LABELS[m]} for {c} FY{y} is not available in the collected reports.")
            return f

        def years_for(ms):
            if years:
                return years
            y = self._latest_common(companies, ms)
            if y is None:
                warns.append("No common reporting year across the selected companies; check the collected data.")
            return [y] if y else []

        margin_ops = [o for o in ("margin_net", "margin_op") if o in ops]
        if margin_ops:
            for op in margin_ops:
                num_m, fn, label, nm = (("net_income", fc.net_profit_margin, "Net profit margin", "Net income") if op == "margin_net"
                                        else ("operating_income", fc.operating_profit_margin, "Operating profit margin", "Operating income"))
                for y in years_for([num_m, "revenue"]):
                    items = []
                    for c in companies:
                        n, r = need(c, y, num_m), need(c, y, "revenue")
                        if n and r:
                            res = fn(n.value, r.value)
                            calcs.append(self._record("margin", f"{c} {label}", res, [(nm, n), ("Revenue", r)], c, num_m, [y]))
                            if res.ok:
                                items.append((c, res.value))
                    if len(items) >= 2:
                        calcs.append(self._ranking(f"{'Lowest' if low else 'Highest'} {label.lower()}, FY{y}", items, "%", low))
        elif "growth" in ops or ("compare" in ops and len(years) >= 2):
            for m in metrics:
                items = []
                for c in companies:
                    pair = self._years_pair(c, m, years)
                    if not pair:
                        warns.append(f"Not enough reporting years for {c} {METRIC_LABELS[m]}.")
                        continue
                    old_y, new_y = pair
                    fo, fnw = need(c, old_y, m), need(c, new_y, m)
                    if fo and fnw:
                        res = fc.yoy_comparison(fnw.value, fo.value, METRIC_LABELS[m])
                        calcs.append(self._record("growth", f"{c} {res.name}", res, [(f"FY{old_y}", fo), (f"FY{new_y}", fnw)], c, m, [old_y, new_y]))
                        if res.ok:
                            items.append((c, res.value))
                if rank and len(items) >= 2:
                    calcs.append(self._ranking(f"{'Lowest' if low else 'Highest'} {METRIC_LABELS[m].lower()} growth", items, "%", low))
        else:
            for m in metrics:
                for y in years_for([m]):
                    got = []
                    for c in companies:
                        f = need(c, y, m)
                        if f:
                            res = fc.CalcResult(f"{METRIC_LABELS[m]}", f.value, "USD", "Reported value (no calculation needed)", {"value": f.value})
                            calcs.append(self._record("value", f"{c} {METRIC_LABELS[m]} (FY{y})", res, [("Reported", f)], c, m, [y]))
                            got.append((c, f.value))
                    if len(got) >= 2:
                        calcs.append(self._ranking(f"{'Lowest' if low else 'Highest'} {METRIC_LABELS[m].lower()}, FY{y}", got, "USD", low))
        return calcs, warns

    # ------------------------------------------------------------------ main entry
    def answer(self, question, companies=None, years=None, method="hybrid", k=5, use_llm=True):
        available = self.facts.companies() or list(COMPANIES)
        plan = analyze(question, available)
        target = plan.companies or [c for c in (companies or []) if c in available] or available
        eff_years = plan.years or sorted(int(y) for y in (years or []))
        calcs, warns = ([], [])
        if plan.needs_numbers:
            calcs, warns = self._numeric(plan, target, eff_years)
        passages = self.retriever.search(question, method=method, k=k, companies=target,
                                         years=sorted(int(y) for y in years) if years else None)
        sources, index = [], {}

        def add(label, url, kind):
            key = (label, url)
            if key not in index:
                index[key] = f"S{len(index) + 1}"
                sources.append({"id": index[key], "label": label, "url": url, "kind": kind})
            return index[key]

        for c in calcs:
            for inp in c["inputs"]:
                inp["source_id"] = add(inp["source_label"], inp["url"], "financial data")
        for p in passages:
            m = p["metadata"]
            p["source_id"] = add(f"{m['company']} Form 10-K FY{m['fiscal_year']} (filed {m['filing_date']}) - {m['section']}", m["source_url"], m["doc_type"])
        text, info = generate_answer(question, calcs, passages, sources, use_llm)
        return {"question": question, "plan": plan, "companies": target, "answer": text, "llm": info,
                "calculations": calcs, "warnings": warns, "passages": passages, "sources": sources}
