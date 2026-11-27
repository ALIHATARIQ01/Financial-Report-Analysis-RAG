"""Convert SEC 10-K HTML into clean, section-labelled text (data tables excluded)."""
import json
import re

from bs4 import BeautifulSoup

from src.config import METADATA_JSON, RAW_DIR, TEXT_DIR

NUM_CELL = re.compile(r"^\(?-?\$?\s?\d[\d,]*(\.\d+)?\)?%?$")
PAGE_NUM = re.compile(r"^(page\s*)?\d{1,3}$|^[-–]\s*\d{1,3}\s*[-–]$", re.I)
BLOCK_TAGS = ["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "td"]
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[A-C]?)\b\s*[\.\:\-–—]?\s*(.*)$", re.I)

SECTION_NAMES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market for Registrant's Common Equity", "6": "Reserved",
    "7": "Management's Discussion and Analysis", "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data", "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information", "10": "Directors and Corporate Governance",
    "11": "Executive Compensation", "12": "Security Ownership", "13": "Relationships and Related Transactions",
    "14": "Principal Accountant Fees", "15": "Exhibits and Financial Statement Schedules",
}


def _clean(t):
    return re.sub(r"\s+", " ", t.replace("\xa0", " ")).strip()


def _safe_remove(el):
    try:
        el.decompose()
    except Exception:
        pass


def html_to_blocks(html):
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        _safe_remove(t)
    for t in soup.find_all("ix:header"):
        _safe_remove(t)
    for t in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        _safe_remove(t)
    for tbl in soup.find_all("table"):  # data tables -> table_extractor; layout tables stay as text
        n = sum(1 for c in tbl.find_all("td") if NUM_CELL.match(_clean(c.get_text(" ", strip=True))))
        if n >= 4:
            _safe_remove(tbl)
    blocks = []
    for el in soup.find_all(BLOCK_TAGS):
        if el.find(BLOCK_TAGS):
            continue
        t = _clean(el.get_text(" ", strip=True))
        if not t or PAGE_NUM.match(t) or t.lower() == "table of contents":
            continue
        blocks.append(t)
    return blocks


def split_sections(blocks):
    segs, cur = [], {"item": "FRONT", "title": "Front Matter", "blocks": []}
    for b in blocks:
        m = ITEM_RE.match(b)
        if m and len(b) < 160 and not (len(b) > 100 and b.endswith(".")):
            segs.append(cur)
            key = m.group(1).upper()
            cur = {"item": key, "title": SECTION_NAMES.get(key, m.group(2).strip().title() or key), "blocks": []}
        else:
            cur["blocks"].append(b)
    segs.append(cur)
    best = {}
    for pos, s in enumerate(segs):  # table-of-contents entries are tiny; keep the largest segment per item
        text = "\n\n".join(s["blocks"])
        if s["item"] not in best or len(text) > len(best[s["item"]]["text"]):
            best[s["item"]] = {"item": s["item"], "title": s["title"], "text": text, "pos": pos}
    return sorted(best.values(), key=lambda s: s["pos"])


def process_all():
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(METADATA_JSON.read_text())
    for m in meta:
        path = RAW_DIR / f"{m['company']}_FY{m['fiscal_year']}_10-K.html"
        sections = split_sections(html_to_blocks(path.read_text(errors="ignore")))
        out = TEXT_DIR / f"{m['company']}_FY{m['fiscal_year']}.json"
        out.write_text(json.dumps({"meta": m, "sections": [{k: v for k, v in s.items() if k != "pos"} for s in sections]}, indent=1))
        print(f"{m['company']} FY{m['fiscal_year']}: {len(sections)} sections, {sum(len(s['text']) for s in sections):,} chars")


if __name__ == "__main__":
    process_all()
