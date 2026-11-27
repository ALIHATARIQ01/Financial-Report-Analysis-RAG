"""Build text chunks (with headings + metadata) and table records for indexing."""
import json

import pandas as pd

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNKS_JSONL, METADATA_JSON, TABLES_CSV, TEXT_DIR

MIN_CHARS = 80
TABLE_CHUNK_CHARS = 1500


def _splitter(size, overlap):
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        return RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              separators=["\n\n", "\n", ". ", "; ", " ", ""]).split_text
    except ImportError:  # simple fallback
        def split(text):
            out, i = [], 0
            while i < len(text):
                out.append(text[i:i + size])
                i += size - overlap
            return out
        return split


def _header(meta, section):
    return f"{meta['company']} | Form 10-K FY{meta['fiscal_year']} | {section}"


def text_chunks(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    split = _splitter(size, overlap)
    chunks = []
    for m in json.loads(METADATA_JSON.read_text()):
        p = TEXT_DIR / f"{m['company']}_FY{m['fiscal_year']}.json"
        if not p.exists():
            continue
        for sec in json.loads(p.read_text())["sections"]:
            if sec["item"] == "FRONT":
                continue
            section = f"Item {sec['item']}. {sec['title']}"
            for i, piece in enumerate(split(sec["text"])):
                piece = piece.strip()
                if len(piece) < MIN_CHARS:
                    continue
                chunks.append({
                    "id": f"{m['company']}-FY{m['fiscal_year']}-text-{sec['item']}-{i}",
                    "text": piece,
                    "embed_text": f"{_header(m, section)}\n{piece}",
                    "metadata": {"company": m["company"], "cik": m["cik"], "fiscal_year": int(m["fiscal_year"]),
                                 "filing_date": m["filing_date"], "section": section, "source_url": m["source_url"],
                                 "doc_type": "text", "accession": m["accession"], "chunk_index": i},
                })
    return chunks


def table_chunks():
    if not TABLES_CSV.exists():
        return []
    df = pd.read_csv(TABLES_CSV)
    if df.empty:
        return []
    meta = {(m["company"], m["fiscal_year"]): m for m in json.loads(METADATA_JSON.read_text())}
    chunks = []
    for (company, fy, tid), g in df.groupby(["company", "filing_fiscal_year", "table_id"], sort=False):
        m = meta.get((company, fy))
        if not m:
            continue
        stmt = g["statement_type"].iloc[0]
        scale = next((s for s in g["scale"].dropna() if s), "")
        label = stmt.replace("_", " ")
        section = f"Financial table - {label}"
        head = f"{_header(m, section)}\nCaption: {g['caption'].iloc[0]}\nUnits: USD {scale or 'as reported'}"
        lines = []
        for rl, gg in g.groupby("row_label", sort=False):
            vals = "; ".join(f"{int(r.report_year)} = {r.value_raw:,.2f}".replace(".00", "") for r in gg.itertuples())
            lines.append(f"{rl}: {vals}")
        buf, n = [], 0
        for ln in lines:
            if buf and sum(len(x) for x in buf) + len(ln) > TABLE_CHUNK_CHARS:
                chunks.append(_tchunk(m, section, head, buf, tid, n, stmt)); n += 1; buf = []
            buf.append(ln)
        if buf:
            chunks.append(_tchunk(m, section, head, buf, tid, n, stmt))
    return chunks


def _tchunk(m, section, head, lines, tid, n, stmt):
    body = "\n".join(lines)
    return {
        "id": f"{m['company']}-FY{m['fiscal_year']}-table-{tid}-{n}",
        "text": body, "embed_text": f"{head}\n{body}",
        "metadata": {"company": m["company"], "cik": m["cik"], "fiscal_year": int(m["fiscal_year"]),
                     "filing_date": m["filing_date"], "section": section, "source_url": m["source_url"],
                     "doc_type": "table", "accession": m["accession"], "chunk_index": n, "statement_type": stmt},
    }


def build_chunks(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = text_chunks(size, overlap) + table_chunks()
    CHUNKS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_JSONL, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    n_t = sum(c["metadata"]["doc_type"] == "table" for c in chunks)
    print(f"Saved {len(chunks)} chunks ({len(chunks) - n_t} text, {n_t} table) -> {CHUNKS_JSONL}")
    return chunks


def load_chunks():
    with open(CHUNKS_JSONL) as f:
        return [json.loads(l) for l in f]


if __name__ == "__main__":
    build_chunks()
