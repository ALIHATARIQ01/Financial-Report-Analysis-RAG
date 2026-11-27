# Financial Report Analysis Assistant - Table-Aware Hybrid RAG + Numerical Reasoning

A question-answering assistant for SEC Form 10-K annual reports. It extracts **text and financial tables**, retrieves with
**BM25 + vector search fused by Reciprocal Rank Fusion (RRF)**, performs **all arithmetic in Python**, and lets an LLM
explain the verified results with references to the original filings.

Default companies: **Apple, Microsoft, Amazon** (2 most recent 10-Ks each = 6 reports).

## Features
- SEC EDGAR downloader (10-K HTML + Submissions/Company Facts API, identifying User-Agent, rate limited)
- HTML to clean text with Item/section detection; financial tables to structured rows (company, year, metric, value, scale, source)
- Text chunking (900 chars, 120 overlap) with company / year / section / source metadata
- `all-MiniLM-L6-v2` (Sentence-Transformers) embeddings in ChromaDB; BM25 (`rank-bm25`) over text *and* table records
- Hybrid retrieval with RRF; evaluation of BM25 vs vector vs hybrid
- Python numerical reasoning: revenue growth, net / operating margin, YoY comparison, ranking across companies
- Company Facts values cross-checked against extracted table values (`verified` flag)
- LLM answers with source ids `[S1]` from a **free local Llama 3.2 via Ollama** (Gemini/OpenAI optional); template fallback if no LLM is running
- Streamlit UI: question, company/year filters, answer, figures + calculation steps, sources, retrieved passages

## Project structure
```
data/raw/sec_filings/        original 10-K HTML + metadata.json
data/structured/companyfacts SEC Company Facts JSON
data/processed/              text sections, tables_long.csv, structured_facts.csv, chunks.jsonl, chroma/
src/                         pipeline code (see docs/architecture.md)
evaluation/evaluation.py     retrieval / numeric / extraction evaluation
tests/                       unit tests + offline synthetic smoke test
docs/architecture.md         architecture diagram (Mermaid) + design choices
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then edit it
```
**Free local LLM (Ollama + Llama 3.2):** install Ollama from https://ollama.com, then run
```bash
ollama pull llama3.2
ollama serve        # skip if the Ollama app/service is already running
```
The first run also downloads `all-MiniLM-L6-v2` (~90 MB) automatically.
Edit `.env`:
- `SEC_USER_AGENT="Your Name your.email@example.com"` (**required** by SEC fair-access policy)
- `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=llama3.2` (defaults). Paid `GEMINI_API_KEY` / `OPENAI_API_KEY` are optional; never commit `.env`

## Run
```bash
python -m src.download_sec_data          # 2 latest 10-Ks per company + Company Facts
#   python -m src.download_sec_data --fiscal-years 2023 2024     # or choose years explicitly
python -m src.build_index                # text, tables, facts, chunks, embeddings, vector DB
streamlit run src/app.py                 # web app
python -m evaluation.evaluation --examples   # evaluation tables + docs/example_outputs.md
python -m pytest                         # tests
```
**Choosing years:** the downloader takes the latest filings by default. The assignment example uses 2023 vs 2024, so run
with `--fiscal-years 2023 2024` if you want exactly those years (a 10-K also contains prior-year columns, which the table
extractor captures).

## Technology stack (all free)
| Component | Tool |
|---|---|
| Embeddings | `all-MiniLM-L6-v2` |
| Keyword retrieval | BM25 (`rank-bm25`) |
| Vector database | ChromaDB |
| Numerical calculations | Python + Pandas |
| LLM | Ollama + Llama 3.2 (local) |

## Dataset sources
| Item | Source |
|---|---|
| Annual reports (Form 10-K, HTML) | SEC EDGAR - https://www.sec.gov/edgar/search/ |
| Filing lists | `https://data.sec.gov/submissions/CIK##########.json` |
| Structured financials | `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json` |

CIKs: Apple 0000320193, Microsoft 0000789019, Amazon 0001018724. Each filing's company, CIK, fiscal year, filing date,
accession number and source URL are recorded in `data/raw/sec_filings/metadata.json`.

## Retrieval and calculation design
- **Hybrid retrieval:** BM25 finds exact financial terms and names; vectors find paraphrases. RRF scores a chunk by
  `sum 1/(k + rank)` over both lists (k = 60), so chunks ranked well by *both* methods rise to the top without score normalisation.
- **Table awareness:** each table row becomes a structured record (label, year, scale, canonical metric) and is also indexed as
  a searchable "table chunk", so numeric questions can retrieve the right table.
- **Numerical reasoning:** `src/financial_calculations.py` returns the value, formula, steps and warnings; missing values, zero
  denominators and negative bases are handled explicitly. The LLM prompt forbids recomputation.
- **Chunk size:** 900 / 120 characters (tune with `CHUNK_SIZE`, `CHUNK_OVERLAP`); re-run `python -m src.build_index` and the
  evaluation to compare settings and document your choice.

## Evaluation
`python -m evaluation.evaluation` runs 19 questions and writes `evaluation/results/`:
retrieval table (Hit@5, MRR@5, Precision@5 for BM25 / Vector / Hybrid), numerical accuracy against ground truth read directly from the
raw Company Facts JSON, table-extraction agreement with Company Facts, and source-grounding checks.
Paste the generated table into this README after running on your real data:

| Method | Hit@5 | MRR@5 | Precision@5 |
|---|---|---|---|
| BM25 only | _run evaluation_ | | |
| Vector only | | | |
| Hybrid (RRF) | | | |

## Testing without internet
`tests/synthetic_data.py` creates **fake** filings so the whole pipeline can be smoke-tested offline
(`pytest` does this automatically). Never report results from synthetic data.

## Notes on the small local LLM
Llama 3.2 (3B) is small: the prompt therefore contains already-computed results and trimmed passages, and Python does all
arithmetic. If answers are slow, lower "Passages to retrieve" in the sidebar; for better wording try `OLLAMA_MODEL=llama3.1:8b`.

## Limitations
- Row-label patterns cover the standard statements of the default companies; add patterns in `table_extractor.METRIC_PATTERNS` for other issuers.
- Fiscal year = calendar year of the period end. Query analysis is rule-based (companies, years, metrics, growth/margin/ranking).
- Answers are only as good as the collected filings; the app states when data is unavailable.

## Submission checklist
GitHub repo link - app screenshots (`docs/screenshots/`) - evaluation table - `docs/example_outputs.md` - 6 downloaded reports - demo video.
