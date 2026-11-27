"""LLM answer generation (Gemini / OpenAI) with a deterministic template fallback.

The LLM only *explains* values and Python-computed results that are placed in the prompt.
"""
import os

import requests

from src.config import OLLAMA_MODEL, OLLAMA_URL
from src.utils import fmt_pct, fmt_usd

SYSTEM_RULES = """You are a careful financial analysis assistant for SEC Form 10-K reports.
Rules:
1. Use ONLY the VERIFIED CALCULATIONS and RETRIEVED PASSAGES below. Never use outside knowledge for numbers.
2. NEVER do arithmetic yourself. Quote the calculation results exactly as given (they were computed in Python).
3. Always mention company names and fiscal years. State the units (USD).
4. Cite sources inline with their ids, e.g. [S1], [S2].
5. If the needed information is not in the context, say clearly that it is unavailable. Do not guess.
6. Be concise: first the direct answer, then a short explanation of what it means."""


def build_prompt(question, calcs, passages, sources):
    parts = [f"QUESTION: {question}\n"]
    if calcs:
        parts.append("VERIFIED CALCULATIONS (computed by Python):")
        for i, c in enumerate(calcs, 1):
            line = f"[CALC {i}] {c['title']}: {c['display']}"
            if c.get("formula"):
                line += f" | formula: {c['formula']}"
            parts.append(line)
            for s in c.get("steps", []):
                parts.append(f"    step: {s}")
            for inp in c.get("inputs", []):
                parts.append(f"    input: {inp['company']} {inp['metric']} FY{inp['year']} = {fmt_usd(inp['value'])} [{inp.get('source_id', '?')}]"
                             f" (verified against 10-K table: {inp['verified']})")
            for it in c.get("ranking", []):
                parts.append(f"    rank item: {it['company']} = {it['display']}")
            for w in c.get("warnings", []):
                parts.append(f"    warning: {w}")
        parts.append("")
    if passages:
        parts.append("RETRIEVED PASSAGES:")
        for p in passages:
            parts.append(f"[{p['source_id']}] ({p['metadata']['company']} FY{p['metadata']['fiscal_year']}, {p['metadata']['section']})\n{p['text'][:800]}\n")
    parts.append("SOURCES:")
    parts += [f"[{s['id']}] {s['label']} - {s['url']}" for s in sources]
    return "\n".join(parts)


def _provider():
    p = os.getenv("LLM_PROVIDER", "ollama").lower()   # default: free local Ollama + Llama 3.2
    if p == "auto":
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        return "ollama"
    return p


def _call_ollama(prompt):
    r = requests.post(f"{OLLAMA_URL}/api/chat", timeout=600, json={
        "model": OLLAMA_MODEL, "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 8192},
        "messages": [{"role": "system", "content": SYSTEM_RULES}, {"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["message"]["content"]


def _call_gemini(prompt):
    from google import genai
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    r = client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                                       contents=SYSTEM_RULES + "\n\n" + prompt)
    return r.text


def _call_openai(prompt):
    from openai import OpenAI
    r = OpenAI().chat.completions.create(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.1,
                                         messages=[{"role": "system", "content": SYSTEM_RULES},
                                                   {"role": "user", "content": prompt}])
    return r.choices[0].message.content


def template_answer(question, calcs, passages):
    lines = []
    calcs = sorted(calcs, key=lambda c: c["kind"] != "ranking")  # headline (ranking) first
    has_rank = any(c["kind"] == "ranking" for c in calcs)
    for c in calcs:
        ref = " ".join(f"[{s}]" for s in dict.fromkeys(i.get("source_id", "") for i in c["inputs"]) if s)
        k, ex, yrs = c["kind"], c.get("extras", {}), c.get("years", [])
        short = c["title"].replace(f"{c['company']} ", "", 1).split(" year-over-year")[0] if c.get("company") else c["title"]
        if k == "growth" and c["value"] is not None:
            lines.append(f"**{c['company']} - {short}:** {fmt_usd(ex['previous'])} in FY{yrs[0]} -> "
                         f"{fmt_usd(ex['current'])} in FY{yrs[1]}, an {ex['direction']} of {fmt_usd(abs(ex['absolute_change']))} "
                         f"({fmt_pct(c['value'], signed=True)}). {ref}")
        elif k == "margin" and c["value"] is not None:
            lines.append(f"**{c['company']} - {short} (FY{yrs[0]}):** {fmt_pct(c['value'])}. {ref}")
        elif k == "value":
            lines.append(f"**{c['title']}:** {fmt_usd(c['value'])}. {ref}")
        elif k == "ranking":
            order = ", ".join(f"{i['company']} ({i['display']})" for i in c["ranking"])
            lines.append(f"**{c['title']}:** {c['display']}. Full order: {order}.")
        for w in c.get("warnings", []):
            lines.append(f"_Note: {w}_")
    if not calcs and passages:
        lines.append("Most relevant passages from the filings:")
        for p in passages[:3]:
            m = p["metadata"]
            lines.append(f"- ({m['company']} FY{m['fiscal_year']}, {m['section']}) {p['text'][:350].strip()}... [{p['source_id']}]")
    if not lines:
        lines.append("The requested information is not available in the collected reports.")
    return "\n\n".join(lines)


def generate_answer(question, calcs, passages, sources, use_llm=True):
    """Returns (answer_text, info) where info = {'provider':..., 'error':...}."""
    provider = _provider() if use_llm else "none"
    if provider in ("ollama", "gemini", "openai"):
        try:
            prompt = build_prompt(question, calcs, passages, sources)
            text = {"ollama": _call_ollama, "gemini": _call_gemini, "openai": _call_openai}[provider](prompt)
            return text, {"provider": provider, "error": None}
        except Exception as e:  # network / key / quota problems -> graceful fallback
            hint = f" Is Ollama running and the model pulled (`ollama pull {OLLAMA_MODEL}`)?" if provider == "ollama" else ""
            return template_answer(question, calcs, passages), {"provider": "template", "error": f"{provider} failed: {e}.{hint} Showing template answer instead."}
    return template_answer(question, calcs, passages), {"provider": "template", "error": None}
