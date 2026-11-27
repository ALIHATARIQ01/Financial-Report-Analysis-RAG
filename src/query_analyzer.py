"""Rule-based query understanding: companies, years, metrics, operation and text/number need."""
import re
from dataclasses import dataclass, field

from src.config import COMPANIES

METRIC_SYNONYMS = {
    "revenue": r"\b(revenues?|net sales|sales|top[- ]line)\b",
    "net_income": r"\b(net income|net profit|net earnings|profit|earnings)\b",
    "operating_income": r"\b(operating income|operating profit|income from operations)\b",
    "total_assets": r"\btotal assets\b|\bassets\b",
    "total_liabilities": r"\btotal liabilities\b|\bliabilities\b",
    "operating_cash_flow": r"\b(operating cash flow|cash flows? from operations|cash flow)\b",
    "operating_expenses": r"\b(operating expenses|opex)\b",
    "gross_profit": r"\bgross (profit|margin)\b",
}
GROWTH = r"\b(growth|grew|growing|increase[ds]?|decrease[ds]?|decline[ds]?|change[ds]?|yoy|year[- ]over[- ]year)\b"
NET_MARGIN = r"net (profit |income )?margin|profit margin"
OP_MARGIN = r"operating (profit |income )?margin"
RANK_HIGH = r"\b(highest|largest|biggest|most|top|best)\b"
RANK_LOW = r"\b(lowest|smallest|least|worst)\b"
COMPARE = r"\b(compare|comparison|versus|vs\.?|difference|between)\b"
TEXT_TERMS = r"\b(risks?|segments?|strategy|competit\w+|cybersecurity|legal|describe|discuss|mention\w*|say|says|outlook|business (model|operations)|main business|major business|products)\b"


@dataclass
class QueryPlan:
    companies: list = field(default_factory=list)
    years: list = field(default_factory=list)
    metrics: list = field(default_factory=list)
    operations: list = field(default_factory=list)   # growth, margin_net, margin_op, rank_high, rank_low, compare
    needs_text: bool = False
    needs_numbers: bool = False

    @property
    def mode(self):
        return "both" if self.needs_text and self.needs_numbers else "numeric" if self.needs_numbers else "text"


def analyze(question, available_companies=None):
    q = question.lower()
    names = available_companies or list(COMPANIES)
    companies = [n for n in names if any(re.search(rf"\b{re.escape(a)}\b", q) for a in COMPANIES.get(n, {"aliases": [n.lower()]})["aliases"])]
    years = sorted({int(y) for y in re.findall(r"\b(20\d{2})\b", q)})
    ops = []
    if re.search(GROWTH, q):
        ops.append("growth")
    if re.search(NET_MARGIN, q):
        ops.append("margin_net")
    if re.search(OP_MARGIN, q):
        ops.append("margin_op")
    if re.search(RANK_HIGH, q):
        ops.append("rank_high")
    if re.search(RANK_LOW, q):
        ops.append("rank_low")
    if re.search(COMPARE, q):
        ops.append("compare")
    scrub = re.sub(f"{NET_MARGIN}|{OP_MARGIN}", " ", q)
    metrics = [m for m, pat in METRIC_SYNONYMS.items() if re.search(pat, scrub)]
    if "operating_income" in metrics and "net_income" in metrics:
        pass
    if "gross_profit" in metrics and "operating_expenses" in metrics:
        pass
    needs_text = bool(re.search(TEXT_TERMS, q))
    needs_numbers = bool(metrics or any(o.startswith("margin") for o in ops) or ("growth" in ops and not needs_text))
    if re.search(r"\brisks?\b|\bsegments?\b", q) and not (metrics or any(o.startswith("margin") for o in ops)):
        needs_numbers = False
    if "growth" in ops and needs_numbers and not metrics and not any(o.startswith("margin") for o in ops):
        metrics = ["revenue"]
    if not needs_numbers and not needs_text:
        needs_text = True
    return QueryPlan(companies, years, metrics, ops, needs_text, needs_numbers)
