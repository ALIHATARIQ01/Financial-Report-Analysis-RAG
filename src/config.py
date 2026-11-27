"""Central configuration: paths, companies and tunable parameters."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]
if load_dotenv:
    load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw" / "sec_filings"
FACTS_DIR = DATA_DIR / "structured" / "companyfacts"
PROCESSED_DIR = DATA_DIR / "processed"
TEXT_DIR = PROCESSED_DIR / "text"
TABLE_DIR = PROCESSED_DIR / "tables"
METADATA_JSON = RAW_DIR / "metadata.json"
STRUCT_FACTS_CSV = PROCESSED_DIR / "structured_facts.csv"
TABLES_CSV = TABLE_DIR / "tables_long.csv"
CHUNKS_JSONL = PROCESSED_DIR / "chunks.jsonl"
CHROMA_DIR = PROCESSED_DIR / "chroma"

COMPANIES = {
    "Apple": {"cik": "0000320193", "ticker": "AAPL", "aliases": ["apple", "aapl"]},
    "Microsoft": {"cik": "0000789019", "ticker": "MSFT", "aliases": ["microsoft", "msft"]},
    "Amazon": {"cik": "0001018724", "ticker": "AMZN", "aliases": ["amazon", "amzn"]},
}

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip().strip('"')
SEC_REQUEST_DELAY = 0.25  # seconds; SEC fair access allows <= 10 req/s

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 900))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 120))
RRF_K = int(os.getenv("RRF_K", 60))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

METRIC_LABELS = {
    "revenue": "Revenue (net sales)",
    "net_income": "Net income",
    "operating_income": "Operating income",
    "gross_profit": "Gross profit",
    "operating_expenses": "Operating expenses",
    "total_assets": "Total assets",
    "total_liabilities": "Total liabilities",
    "total_equity": "Total shareholders' equity",
    "operating_cash_flow": "Cash flow from operations",
}
