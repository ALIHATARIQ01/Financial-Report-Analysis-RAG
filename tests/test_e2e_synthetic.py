"""Offline end-to-end smoke test on SYNTHETIC data (no network, no LLM, hashing embedder)."""
import os
import subprocess
import sys


def test_pipeline_on_synthetic_data(tmp_path):
    env = {**os.environ, "DATA_DIR": str(tmp_path), "EMBEDDING_BACKEND": "hashing", "LLM_PROVIDER": "none"}
    run = lambda *a: subprocess.run([sys.executable, *a], env=env, capture_output=True, text=True, check=True)
    run("-m", "tests.synthetic_data")
    run("-m", "src.build_index")
    code = ("from src.pipeline import FinancialRAG;r=FinancialRAG.from_disk()"
            ".answer(\"Compare Apple's revenue in 2023 and 2024. What was the percentage growth?\",use_llm=False);"
            "c=[x for x in r['calculations'] if x['kind']=='growth'][0];print(round(c['value'],2))")
    assert run("-c", code).stdout.strip() == "2.0"
