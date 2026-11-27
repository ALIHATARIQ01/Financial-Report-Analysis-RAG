"""Download Form 10-K filings (HTML) and Company Facts JSON from SEC EDGAR.

Usage:
    python -m src.download_sec_data                       # latest 2 10-Ks per company
    python -m src.download_sec_data --fiscal-years 2023 2024
    python -m src.download_sec_data --companies Apple Microsoft --latest 3

Requires SEC_USER_AGENT in .env ("Name email"). Complies with SEC fair access.
"""
import argparse
import json
import time

import requests

from src.config import (COMPANIES, DATA_DIR, FACTS_DIR, METADATA_JSON, RAW_DIR,
                        SEC_REQUEST_DELAY, SEC_USER_AGENT)


def make_session():
    if not SEC_USER_AGENT or "@" not in SEC_USER_AGENT:
        raise SystemExit('Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT="Jane Doe jane@example.com"')
    s = requests.Session()
    s.headers.update({"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return s


def get(session, url, retries=4):
    status = None
    for attempt in range(retries):
        time.sleep(SEC_REQUEST_DELAY)
        r = session.get(url, timeout=90)
        status = r.status_code
        if status == 200:
            return r
        if status in (403, 429, 503):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"Failed to fetch {url} (last status {status}). Check User-Agent / rate limits.")


def _rows(block):
    keys = ["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument"]
    return [dict(zip(keys, vals)) for vals in zip(*[block[k] for k in keys])]


def list_10k_filings(session, cik, need_older=False):
    subs = get(session, f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    rows = _rows(subs["filings"]["recent"])
    if need_older:
        for f in subs["filings"].get("files", []):
            rows += _rows(get(session, f"https://data.sec.gov/submissions/{f['name']}").json())
    rows = [r for r in rows if r["form"] == "10-K" and r["reportDate"]]
    rows.sort(key=lambda r: r["reportDate"], reverse=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--companies", nargs="*", default=list(COMPANIES))
    ap.add_argument("--latest", type=int, default=2, help="number of most recent 10-Ks per company")
    ap.add_argument("--fiscal-years", nargs="*", type=int, help="explicit fiscal years (period-end year)")
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FACTS_DIR.mkdir(parents=True, exist_ok=True)
    session = make_session()
    metadata = json.loads(METADATA_JSON.read_text()) if METADATA_JSON.exists() else []
    by_key = {(m["company"], m["fiscal_year"]): m for m in metadata}

    for name in args.companies:
        cik = COMPANIES[name]["cik"]
        print(f"== {name} (CIK {cik})")
        filings = list_10k_filings(session, cik, need_older=bool(args.fiscal_years))
        if args.fiscal_years:
            chosen = [f for f in filings if int(f["reportDate"][:4]) in args.fiscal_years]
        else:
            chosen = filings[: args.latest]
        for f in chosen:
            fy = int(f["reportDate"][:4])
            acc_nodash = f["accessionNumber"].replace("-", "")
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{f['primaryDocument']}"
            path = RAW_DIR / f"{name}_FY{fy}_10-K.html"
            if not path.exists():
                print(f"   downloading FY{fy}: {url}")
                path.write_bytes(get(session, url).content)
            by_key[(name, fy)] = {
                "company": name, "cik": cik, "fiscal_year": fy, "form": "10-K",
                "filing_date": f["filingDate"], "report_date": f["reportDate"],
                "accession": f["accessionNumber"], "source_url": url,
                "local_path": f"data/raw/sec_filings/{path.name}",
            }
        facts_path = FACTS_DIR / f"CIK{cik}.json"
        if not facts_path.exists():
            print("   downloading Company Facts")
            facts_path.write_bytes(get(session, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").content)

    METADATA_JSON.write_text(json.dumps(sorted(by_key.values(), key=lambda m: (m["company"], m["fiscal_year"])), indent=2))
    print(f"Saved metadata for {len(by_key)} filings -> {METADATA_JSON}")


if __name__ == "__main__":
    main()
