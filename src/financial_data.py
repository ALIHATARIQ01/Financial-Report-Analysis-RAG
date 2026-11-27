"""Verified financial values: SEC Company Facts first, cross-checked against extracted 10-K tables."""
from dataclasses import asdict, dataclass
from typing import Optional

import pandas as pd

from src.config import STRUCT_FACTS_CSV, TABLES_CSV

STATEMENT_PRIORITY = {"income_statement": 0, "balance_sheet": 0, "cash_flow": 0, "other": 1}


@dataclass
class Fact:
    company: str
    year: int
    metric: str
    value: float                 # USD
    source: str                  # "SEC Company Facts" | "10-K table"
    verified: Optional[bool]     # True if Company Facts and table agree (<0.5%), None if only one source
    facts_value: Optional[float]
    table_value: Optional[float]
    url: str
    form: str = "10-K"
    filed: str = ""
    accession: str = ""
    detail: str = ""

    def to_dict(self):
        return asdict(self)


class FactStore:
    def __init__(self, facts_csv=STRUCT_FACTS_CSV, tables_csv=TABLES_CSV):
        self.cf = pd.read_csv(facts_csv) if facts_csv.exists() else pd.DataFrame(
            columns=["company", "fiscal_year", "metric", "value_usd", "tag", "form", "filed", "accession", "source_url"])
        tb = pd.read_csv(tables_csv) if tables_csv.exists() else pd.DataFrame()
        if len(tb):
            tb = tb[tb["metric"].fillna("") != ""].copy()
            tb["prio"] = tb["statement_type"].map(STATEMENT_PRIORITY).fillna(1)
            tb = tb.sort_values(["prio", "filing_fiscal_year"], ascending=[True, False])
            tb = tb.drop_duplicates(["company", "report_year", "metric"])
        self.tb = tb

    def companies(self):
        names = set(self.cf["company"]) if len(self.cf) else set()
        if len(self.tb):
            names |= set(self.tb["company"])
        return sorted(names)

    def years(self, company, metric=None):
        ys = set()
        c = self.cf[self.cf["company"] == company]
        if metric:
            c = c[c["metric"] == metric]
        ys |= set(c["fiscal_year"].astype(int))
        if len(self.tb):
            t = self.tb[self.tb["company"] == company]
            if metric:
                t = t[t["metric"] == metric]
            ys |= set(t["report_year"].astype(int))
        return sorted(ys)

    def get(self, company, year, metric) -> Optional[Fact]:
        c = self.cf[(self.cf["company"] == company) & (self.cf["fiscal_year"] == year) & (self.cf["metric"] == metric)]
        t = self.tb[(self.tb["company"] == company) & (self.tb["report_year"] == year) & (self.tb["metric"] == metric)] if len(self.tb) else []
        tv = float(t.iloc[0]["value_usd"]) if len(t) and pd.notna(t.iloc[0]["value_usd"]) else None
        if len(c):
            r = c.iloc[0]
            cv = float(r["value_usd"])
            verified = (abs(tv - cv) / abs(cv) < 0.005) if (tv is not None and cv) else None
            return Fact(company, int(year), metric, cv, "SEC Company Facts", verified, cv, tv, r["source_url"],
                        r["form"], str(r["filed"]), r["accession"], f"us-gaap:{r['tag']}")
        if tv is not None:
            r = t.iloc[0]
            return Fact(company, int(year), metric, tv, "10-K table", None, None, tv, r["source_url"], "10-K",
                        str(r["filing_date"]), r["accession"], f"table row '{r['row_label']}' ({r['statement_type']})")
        return None
