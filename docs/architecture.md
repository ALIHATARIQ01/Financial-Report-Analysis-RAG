# System architecture

```mermaid
flowchart TD
    subgraph Offline["Offline pipeline  (python -m src.build_index)"]
        A[SEC EDGAR<br/>10-K HTML + Company Facts JSON] --> B[download_sec_data.py<br/>metadata: company, CIK, FY, filing date, URL]
        B --> C[html_processor.py<br/>BeautifulSoup/lxml text + Item sections]
        B --> D[table_extractor.py<br/>financial tables -> long format<br/>year, scale, canonical metric]
        B --> E[companyfacts_parser.py<br/>verified annual XBRL facts]
        C --> F[chunking.py<br/>900 chars / 120 overlap + metadata]
        D --> F
        F --> G[embeddings.py<br/>Sentence Transformers]
        G --> H[(ChromaDB<br/>vector index)]
        F --> I[(BM25 index<br/>text + table records)]
    end

    subgraph Online["Online query path"]
        Q[User question] --> R[query_analyzer.py<br/>companies, years, metrics, text/number need]
        R --> S1[bm25_retriever.py]
        R --> S2[vector_store.py]
        H --> S2
        I --> S1
        S1 --> T[hybrid_retriever.py<br/>Reciprocal Rank Fusion]
        S2 --> T
        R --> N[financial_data.py<br/>Company Facts + table cross-check]
        E --> N
        D --> N
        N --> P[financial_calculations.py<br/>Python: growth, margins, YoY]
        T --> L[generator.py<br/>LLM explains retrieved text + Python results]
        P --> L
        L --> U[Streamlit app.py<br/>answer, figures, calculations, sources]
    end
```

## Design choices

| Decision | Rationale |
|---|---|
| Tables are parsed separately from prose | Prose chunking destroys row/column structure; numbers need year, scale and row label. |
| Company Facts is the primary numeric source, tables are a cross-check | Company Facts are SEC-validated XBRL; agreement with the extracted table is recorded as `verified`. |
| BM25 + vectors + RRF (k = 60) | BM25 matches exact terms (`Total net sales`, company names); vectors match paraphrases ("risks to future performance"). RRF fuses ranks, so no score normalisation is needed. |
| Query-side synonym expansion for BM25 | Filings say *net sales* (Apple) vs *total revenue* (Microsoft). |
| Python does all arithmetic | LLMs make arithmetic errors; the prompt contains finished results and forbids recomputation. |
| Chunks carry `company | FY | section` header | Keeps financial context attached to every chunk and improves embeddings. |
