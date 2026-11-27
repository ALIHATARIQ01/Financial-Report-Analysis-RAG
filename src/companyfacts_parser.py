"""Flatten SEC Company Facts JSON into a tidy annual-facts table (USD)."""
import json
from datetime import date

import pandas as pd

from src.config import COMPANIES, FACTS_DIR, STRUCT_FACTS_CSV

# metric -> (us-gaap tags in priority order, kind). kind: duration (flow) or instant (balance sheet)
TAG_MAP = {
    "revenue": (["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"], "duration"),
    "net_income": (["NetIncomeLoss", "ProfitLoss"], "duration"),
    "operating_income": (["OperatingIncomeLoss"], "duration"),
    "gross_profit": (["GrossProfit"], "duration"),
    "operating_expenses": (["OperatingExpenses", "CostsAndExpenses"], "duration"),
    "operating_cash_flow": (["NetCashProvidedByUsedInOperatingActivities"], "duration"),
    "total_assets": (["Assets"], "instant"),
    "total_liabilities": (["Liabilities"], "instant"),
    "total_equity": (["StockholdersEquity"], "instant"),
}


def _d(s):
    y, m, d = map(int, s.split("-"))
    return date(y, m, d)


def fiscal_year_of(end):
    """Fiscal year = calendar year of period end (Jan period-ends belong to the prior year)."""
    return end.year - 1 if end.month == 1 else end.year


def parse_company_facts(company, cik, path):
    data = json.loads(open(path).read())
    gaap = data.get("facts", {}).get("us-gaap", {})
    rows = []
    for metric, (tags, kind) in TAG_MAP.items():
        filled = set()
        for tag in tags:
            entries = gaap.get(tag, {}).get("units", {}).get("USD", [])
            best = {}
            for e in entries:
                if not str(e.get("form", "")).startswith("10-K") or "end" not in e:
                    continue
                end = _d(e["end"])
                if kind == "duration":
                    if "start" not in e or not 340 <= (end - _d(e["start"])).days <= 380:
                        continue
                elif "start" in e:
                    continue
                fy = fiscal_year_of(end)
                if fy in filled:
                    continue
                if fy not in best or e["filed"] > best[fy]["filed"]:
                    best[fy] = e
            for fy, e in best.items():
                filled.add(fy)
                acc = e["accn"]
                rows.append({
                    "company": company, "cik": cik, "fiscal_year": fy, "metric": metric, "value_usd": float(e["val"]),
                    "tag": tag, "period_start": e.get("start", ""), "period_end": e["end"], "form": e["form"],
                    "filed": e["filed"], "accession": acc,
                    "source_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/",
                    "facts_api_url": f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json",
                })
    return rows


def process_all():
    rows = []
    for name, info in COMPANIES.items():
        p = FACTS_DIR / f"CIK{info['cik']}.json"
        if p.exists():
            rows += parse_company_facts(name, info["cik"], p)
    df = pd.DataFrame(rows)
    STRUCT_FACTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(STRUCT_FACTS_CSV, index=False)
    print(f"Saved {len(df)} structured facts -> {STRUCT_FACTS_CSV}")
    return df


if __name__ == "__main__":
    process_all()
