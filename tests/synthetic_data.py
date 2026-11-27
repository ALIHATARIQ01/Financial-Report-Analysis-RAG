"""Generates SYNTHETIC filings + Company Facts (fake numbers!) so the pipeline can be smoke-tested offline.
Never use this data for evaluation or reporting.   Usage: DATA_DIR=/tmp/syn python -m tests.synthetic_data
"""
import json

from src.config import COMPANIES, FACTS_DIR, METADATA_JSON, RAW_DIR

BASE = {"Apple": 400_000, "Microsoft": 220_000, "Amazon": 580_000}   # revenue, USD millions (fake)
GROWTH = {"Apple": 0.02, "Microsoft": 0.15, "Amazon": 0.11}
NI = {"Apple": 0.24, "Microsoft": 0.35, "Amazon": 0.06}
OI = {"Apple": 0.31, "Microsoft": 0.44, "Amazon": 0.10}
YEARS = [2022, 2023, 2024]
RISK = {"Apple": "Global economic conditions, supply chain disruptions and competition could adversely affect the Company's business and results.",
        "Microsoft": "Cybersecurity incidents, competition in cloud and AI, and regulatory scrutiny could adversely affect our future business performance.",
        "Amazon": "Our business is subject to intense competition, fluctuations in operating results, and risks from international operations."}
BIZ = {"Apple": "The Company designs, manufactures and markets smartphones, personal computers, tablets, wearables and accessories. iPhone is the largest product line.",
       "Microsoft": "We operate three segments: Productivity and Business Processes, Intelligent Cloud, and More Personal Computing.",
       "Amazon": "We serve consumers, sellers, developers and enterprises through online and physical stores, AWS and subscription services."}


def rev(c, y):
    return round(BASE[c] * (1 + GROWTH[c]) ** (y - 2022))


def fmt(v):
    return f"{v:,}"


def html(c, fy):
    ys = [fy, fy - 1, fy - 2]
    def row(label, f):
        return f"<tr><td>{label}</td><td>$</td><td>{fmt(f(ys[0]))}</td><td></td><td>$</td><td>{fmt(f(ys[1]))}</td><td></td><td>$</td><td>{fmt(f(ys[2]))}</td></tr>"
    hdr = "<tr><td></td><td>" + "</td><td></td><td></td><td>".join(str(y) for y in ys) + "</td></tr>"
    filler = " ".join([RISK[c]] * 6)
    return f"""<html><body>
<div>Table of Contents</div><div>Item 1. Business</div><div>Item 1A. Risk Factors</div><div>Item 7. Management's Discussion and Analysis</div>
<div>PART I</div><div>Item 1. Business</div><p>{BIZ[c]} {BIZ[c]} {BIZ[c]}</p>
<div>Item 1A. Risk Factors</div><p>{filler}</p><p>{filler}</p>
<div>Item 7. Management's Discussion and Analysis</div><p>Net sales discussion for fiscal {fy}. Total revenue changed versus the prior year.</p>
<p>(In millions)</p>
<table>{hdr}{row("Total net sales", lambda y: rev(c, y))}{row("Operating income", lambda y: round(rev(c, y) * OI[c]))}{row("Net income", lambda y: round(rev(c, y) * NI[c]))}</table>
<div>Item 8. Financial Statements and Supplementary Data</div>
<p>CONSOLIDATED STATEMENTS OF OPERATIONS (In millions, except per-share amounts)</p>
<table>{hdr}{row("Total net sales", lambda y: rev(c, y))}{row("Operating income", lambda y: round(rev(c, y) * OI[c]))}{row("Net income", lambda y: round(rev(c, y) * NI[c]))}
<tr><td>Earnings per share</td><td>$</td><td>6.11</td><td></td><td>$</td><td>6.13</td><td></td><td>$</td><td>5.67</td></tr></table>
<p>CONSOLIDATED BALANCE SHEETS (In millions)</p>
<table>{hdr}{row("Total assets", lambda y: round(rev(c, y) * 0.9))}{row("Total liabilities", lambda y: round(rev(c, y) * 0.7))}</table>
</body></html>"""


def facts(c):
    def entries(f):
        return [{"start": f"{y}-01-01", "end": f"{y}-12-31", "val": f(y) * 1_000_000, "accn": f"0000000000-{y + 1}-000001",
                 "fy": y, "fp": "FY", "form": "10-K", "filed": f"{y + 1}-02-01"} for y in YEARS]
    def inst(f):
        return [{"end": f"{y}-12-31", "val": f(y) * 1_000_000, "accn": f"0000000000-{y + 1}-000001", "fy": y, "fp": "FY",
                 "form": "10-K", "filed": f"{y + 1}-02-01"} for y in YEARS]
    g = {"RevenueFromContractWithCustomerExcludingAssessedTax": entries(lambda y: rev(c, y)),
         "OperatingIncomeLoss": entries(lambda y: round(rev(c, y) * OI[c])),
         "NetIncomeLoss": entries(lambda y: round(rev(c, y) * NI[c])),
         "Assets": inst(lambda y: round(rev(c, y) * 0.9)), "Liabilities": inst(lambda y: round(rev(c, y) * 0.7))}
    return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in g.items()}}}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    meta = []
    for c, info in COMPANIES.items():
        for fy in (2023, 2024):
            p = RAW_DIR / f"{c}_FY{fy}_10-K.html"
            p.write_text(html(c, fy))
            meta.append({"company": c, "cik": info["cik"], "fiscal_year": fy, "form": "10-K", "filing_date": f"{fy + 1}-02-01",
                         "report_date": f"{fy}-12-31", "accession": f"0000000000-{fy + 1}-000001",
                         "source_url": f"https://www.sec.gov/Archives/edgar/data/{int(info['cik'])}/SYNTHETIC/{c}_{fy}.htm",
                         "local_path": str(p)})
        (FACTS_DIR / f"CIK{info['cik']}.json").write_text(json.dumps(facts(c)))
    METADATA_JSON.write_text(json.dumps(meta, indent=2))
    print("synthetic data written")


if __name__ == "__main__":
    main()
