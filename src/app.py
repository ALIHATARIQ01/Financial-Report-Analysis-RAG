"""Streamlit UI.   Run:  streamlit run src/app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.config import CHUNKS_JSONL, METRIC_LABELS
from src.utils import fmt_usd

st.set_page_config(page_title="Financial Report Analysis Assistant", page_icon="📊", layout="wide")
st.title("📊 Financial Report Analysis Assistant")
st.caption("Table-Aware Hybrid RAG (BM25 + vectors + RRF) with Python numerical reasoning over SEC 10-K filings")

if not CHUNKS_JSONL.exists():
    st.error("No index found. Run `python -m src.download_sec_data` then `python -m src.build_index` first.")
    st.stop()


@st.cache_resource(show_spinner="Loading indexes...")
def load():
    from src.pipeline import FinancialRAG
    return FinancialRAG.from_disk()


rag = load()
companies_all = rag.facts.companies()
years_all = sorted({c["metadata"]["fiscal_year"] for c in rag.retriever.chunks.values()})

EXAMPLES = [
    "Compare Apple's revenue in 2023 and 2024. What was the percentage growth?",
    "Which company had the highest revenue?",
    "Compare the net profit margins of Apple and Microsoft.",
    "What risks could affect Microsoft's future business performance?",
    "How did operating income change between two reporting years?",
    "Which company had the highest revenue growth among the selected companies?",
    "What are the major business risks mentioned in Amazon's annual report?",
]

with st.sidebar:
    st.header("Filters")
    sel_c = st.multiselect("Companies", companies_all, default=companies_all,
                           help="Used when the question does not name a company.")
    sel_y = st.multiselect("Filing fiscal years (optional)", years_all, help="Restricts retrieved passages to these filings.")
    method = st.radio("Retrieval method", ["hybrid", "bm25", "vector"], help="hybrid = BM25 + vector fused with RRF")
    k = st.slider("Passages to retrieve", 3, 10, 5)
    use_llm = st.toggle("Use LLM for explanation", value=True, help="Uses local Ollama (Llama 3.2) by default; if unavailable a template answer is shown.")
    show_pass = st.toggle("Show retrieved passages", value=True)

ex = st.selectbox("Example questions", ["(type your own)"] + EXAMPLES)
question = st.text_input("Your question", value="" if ex.startswith("(") else ex)

if st.button("Submit", type="primary") and question.strip():
    with st.spinner("Retrieving, calculating, explaining..."):
        res = rag.answer(question, companies=sel_c, years=sel_y, method=method, k=k, use_llm=use_llm)
    st.subheader("Answer")
    st.markdown(res["answer"])
    st.caption(f"Query type: **{res['plan'].mode}** · companies: {', '.join(res['companies'])} · answer by: {res['llm']['provider']}")
    if res["llm"]["error"]:
        st.warning(res["llm"]["error"])
    for w in res["warnings"]:
        st.warning(w)

    if res["calculations"]:
        st.subheader("Financial figures and calculations (computed in Python)")
        for c in res["calculations"]:
            with st.expander(f"{c['title']} → {c['display']}", expanded=True):
                if c["formula"]:
                    st.write(f"**Formula:** `{c['formula']}`")
                for s in c["steps"]:
                    st.code(s)
                if c["inputs"]:
                    st.dataframe(pd.DataFrame([{
                        "Input": i["role"], "Company": i["company"], "Metric": METRIC_LABELS.get(i["metric"], i["metric"]),
                        "FY": i["year"], "Value (USD)": f"{i['value']:,.0f}", "Readable": fmt_usd(i["value"]),
                        "Source": i["source"], "Matches 10-K table": i["verified"], "Ref": i.get("source_id")} for i in c["inputs"]]),
                        hide_index=True, width="stretch")
                if c["ranking"]:
                    st.dataframe(pd.DataFrame(c["ranking"])[["company", "display"]], hide_index=True)

    st.subheader("Sources")
    for s in res["sources"]:
        st.markdown(f"**[{s['id']}]** {s['label']} — [{s['url']}]({s['url']})")

    if show_pass and res["passages"]:
        with st.expander("Retrieved passages and tables"):
            for p in res["passages"]:
                m = p["metadata"]
                st.markdown(f"**[{p['source_id']}] {m['company']} FY{m['fiscal_year']} · {m['section']}** "
                            f"(type: {m['doc_type']}, BM25 rank: {p['bm25_rank']}, vector rank: {p['vector_rank']}, score: {p['score']:.4f})")
                st.text(p["text"][:900])
